"""QLoRA supervised fine-tuning for SchemaLM."""

import argparse
import gc
import json
import math
import random

from pathlib import Path
from typing import Any

from src.config import ProjectConfig, load_config
from src.model import load_base_model, attach_lora, load_adapter
from src.preprocess import load_jsonl


def tokenize_record(
    record: dict[str, Any],
    tokenizer: Any,
    max_length: int,
) -> dict[str, list[int]]:
    """Tokenize an SFT example with completion-only loss."""

    prompt = tokenizer.apply_chat_template(
        record["prompt"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    completion = record["completion"][0]["content"]

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]

    completion_ids = tokenizer(
        completion,
        add_special_tokens=False,
    )["input_ids"]

    if not completion_ids:
        raise ValueError("Empty completion.")

    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token.")

    # Teach the model when to stop generating.
    completion_ids = completion_ids + [
        tokenizer.eos_token_id
    ]

    input_ids = prompt_ids + completion_ids

    if len(input_ids) > max_length:
        raise ValueError(
            f"Sequence length {len(input_ids)} "
            f"exceeds max_length={max_length}."
        )

    labels = (
        [-100] * len(prompt_ids)
        + completion_ids
    )

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }

def prepare_dataset(
    path: Path,
    tokenizer: Any,
    max_length: int,
) -> list[dict[str, list[int]]]:
    """Load and tokenize an entire SFT dataset."""

    records = load_jsonl(path)

    dataset = []

    for index, record in enumerate(records):
        try:
            example = tokenize_record(
                record,
                tokenizer,
                max_length,
            )
        except ValueError as exc:
            raise ValueError(
                f"{path}: record {index + 1}: {exc}"
            ) from exc

        dataset.append(example)

    lengths = [
        len(example["input_ids"])
        for example in dataset
    ]

    print(f"\nDataset: {path}")
    print(f"Examples: {len(dataset)}")
    print(f"Minimum length: {min(lengths)}")
    print(f"Maximum length: {max(lengths)}")
    print(f"Average length: {sum(lengths) / len(lengths):.2f}")

    sorted_lengths = sorted(lengths)
    p95_index = math.ceil(0.95 * len(lengths)) - 1

    print(f"95th percentile: {sorted_lengths[p95_index]}")

    return dataset

class CompletionCollator:
    """Dynamically pad inputs while preserving loss masks."""

    def __init__(self, tokenizer: Any):
        self.pad_token_id = tokenizer.pad_token_id

        if self.pad_token_id is None:
            raise ValueError("Tokenizer has no padding token.")

    def __call__(
        self,
        features: list[dict[str, list[int]]],
    ) -> dict[str, Any]:

        import torch

        max_length = max(
            len(item["input_ids"])
            for item in features
        )

        input_ids = []
        attention_masks = []
        labels = []

        for item in features:

            pad_length = (
                max_length - len(item["input_ids"])
            )

            input_ids.append(
                item["input_ids"]
                + [self.pad_token_id] * pad_length
            )

            attention_masks.append(
                item["attention_mask"]
                + [0] * pad_length
            )

            labels.append(
                item["labels"]
                + [-100] * pad_length
            )

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
        }

def inspect_batch(
    dataset: list[dict[str, list[int]]],
    tokenizer: Any,
    collator: CompletionCollator,
) -> None:
    """Verify completion and padding masks."""

    features = dataset[:2]
    batch = collator(features)

    for index, example in enumerate(features):

        supervised_ids = [
            token
            for token in example["labels"]
            if token != -100
        ]

        assert supervised_ids, "All labels are masked."

        assert (
            supervised_ids[-1] == tokenizer.eos_token_id
        ), "Missing EOS token."

        prompt_length = (
            len(example["input_ids"])
            - len(supervised_ids)
        )

        assert all(
            label == -100
            for label in example["labels"][:prompt_length]
        )

        assert (
            example["labels"][prompt_length:]
            == example["input_ids"][prompt_length:]
        )

        assert (
            batch["labels"][index][
                batch["attention_mask"][index] == 0
            ] == -100
        ).all().item()

        print(f"\nExample {index + 1}")
        print(f"Prompt tokens: {prompt_length}")
        print(f"Supervised tokens: {len(supervised_ids)}")

        print("Rendered prompt:")
        print(tokenizer.decode(
            example["input_ids"][:prompt_length],
            skip_special_tokens=False,
        ))

        print("Supervised completion:")
        print(tokenizer.decode(
            supervised_ids,
            skip_special_tokens=False,
        ))

    print("\nBatch shape:", batch["input_ids"].shape)
    print("Completion and padding mask checks passed.")

def train(
    config: ProjectConfig,
    smoke: bool = False,
) -> None:

    import torch

    from transformers import (
        Trainer,
        TrainingArguments,
        TrainerCallback,
        set_seed,
    )

    set_seed(config.seed)

    if not config.training.completion_only_loss:
        raise ValueError("Completion-only loss must be enabled.")

    if config.training.packing or config.model.enable_thinking:
        raise ValueError(
            "This pipeline requires packing and thinking disabled."
        )

    if smoke:
        output_dir = config.paths.output_dir / "smoke"

        adapter_dir = config.paths.adapter_dir.with_name(
            config.paths.adapter_dir.name + "-smoke"
        )
    else:
        output_dir = config.paths.output_dir
        adapter_dir = config.paths.adapter_dir

    print("=" * 60)
    print("SchemaLM QLoRA Training")
    print("=" * 60)

    print("Model:", config.model.id)
    print("Smoke mode:", smoke)

    # 1. Load the base model.
    model, tokenizer = load_base_model(
        config,
        for_training=True,
    )

    # 2. Prepare train and validation datasets.
    train_dataset = prepare_dataset(
        config.paths.train,
        tokenizer,
        config.training.max_length,
    )

    eval_dataset = prepare_dataset(
        config.paths.validation,
        tokenizer,
        config.training.max_length,
    )

    # 3. Use a small reproducible subset in smoke mode.
    if smoke:

        rng = random.Random(config.seed)

        train_dataset = rng.sample(
            train_dataset,
            min(96, len(train_dataset)),
        )

        eval_dataset = rng.sample(
            eval_dataset,
            min(16, len(eval_dataset)),
        )

    print("\nTraining examples:", len(train_dataset))
    print("Validation examples:", len(eval_dataset))

    # 4. Verify completion masking.
    collator = CompletionCollator(tokenizer)

    inspect_batch(
        train_dataset,
        tokenizer,
        collator,
    )

    # 5. Attach trainable LoRA adapters.
    model = attach_lora(model, config)

    trainable_parameters = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    assert trainable_parameters, "No trainable parameters."

    assert all(
        "lora_" in name
        for name in trainable_parameters
    ), "Unexpected trainable base parameters."

    t = config.training

    effective_batch_size = (
        t.per_device_train_batch_size
        * t.gradient_accumulation_steps
    )

    total_steps = (
        5 if smoke else
        math.ceil(
            len(train_dataset) / effective_batch_size
        ) * t.epochs
    )

    warmup_steps = math.ceil(
        total_steps * t.warmup_ratio
    )

    print("Total training steps:", total_steps)
    print("Warmup steps:", warmup_steps)

    # Stop immediately if non-finite values are logged.
    class FiniteLossCallback(TrainerCallback):

        def on_log(
            self,
            args,
            state,
            control,
            logs=None,
            **kwargs,
        ):
            for key in ("loss", "eval_loss", "grad_norm"):
                if key in (logs or {}):
                    if not math.isfinite(float(logs[key])):
                        raise RuntimeError(
                            f"Non-finite {key}: {logs[key]}"
                        )

    # 6. Configure the trainer.
    training_args = TrainingArguments(
        output_dir=str(output_dir),

        num_train_epochs=t.epochs,
        max_steps=5 if smoke else -1,

        per_device_train_batch_size=(
            t.per_device_train_batch_size
        ),
        per_device_eval_batch_size=(
            t.per_device_eval_batch_size
        ),

        gradient_accumulation_steps=(
            t.gradient_accumulation_steps
        ),
        gradient_checkpointing=t.gradient_checkpointing,

        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler_type,
        warmup_steps=warmup_steps,

        fp16=t.fp16,
        bf16=t.bf16,
        optim=t.optim,

        logging_steps=1 if smoke else t.logging_steps,
        logging_nan_inf_filter=False,

        eval_strategy="steps",
        eval_steps=5 if smoke else t.eval_steps,

        save_strategy="steps",
        save_steps=5 if smoke else t.save_steps,
        save_total_limit=t.save_total_limit,

        prediction_loss_only=True,

        seed=config.seed,
        data_seed=config.seed,

        report_to="none",
        remove_unused_columns=False,
    )

    # 7. Create the Trainer.
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[FiniteLossCallback()],
    )

    # Preserve an example for the adapter reload test.
    example = train_dataset[0]

    torch.cuda.reset_peak_memory_stats()

    # 8. Start training.
    print("\nStarting training...")

    train_result = trainer.train()

    eval_results = trainer.evaluate()

    peak_memory_gb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    print("\nPeak GPU memory:", round(peak_memory_gb, 2), "GB")

    # 9. Save the trained adapter and tokenizer.
    adapter_dir.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(adapter_dir))

    tokenizer.save_pretrained(str(adapter_dir))

    trainer.save_state()

    metrics = {
        "smoke": smoke,
        "base_model": config.model.id,
        "seed": config.seed,
        "train": train_result.metrics,
        "evaluation": eval_results,
        "peak_gpu_memory_gb": peak_memory_gb,
        "log_history": trainer.state.log_history,
    }

    with (adapter_dir / "training_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2, allow_nan=False)

    print("\nAdapter saved to:", adapter_dir)

    # 10. Free the training model from GPU memory.
    del trainer
    del model
    del tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    # 11. Verify the saved adapter can be loaded.
    verify_adapter(config, adapter_dir, example)

def verify_adapter(
    config: ProjectConfig,
    adapter_dir: Path,
    example: dict[str, list[int]],
) -> None:
    """Reload the saved adapter and check inference."""

    import torch

    print("\nReloading saved adapter...")

    model, tokenizer = load_adapter(
        config,
        adapter_dir,
    )

    prompt_ids = [
        token
        for token, label in zip(
            example["input_ids"],
            example["labels"],
        )
        if label == -100
    ]

    device = next(model.parameters()).device

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():

        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config.inference.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = output[0][input_ids.shape[1]:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    if not response:
        raise RuntimeError("Adapter generated an empty response.")

    print("\nGenerated response:")
    print(response)

    try:
        parsed = json.loads(response)
        print("JSON object:", isinstance(parsed, dict))

    except json.JSONDecodeError:
        print("Response is not valid JSON.")

    print("\nAdapter reload and generation succeeded.")

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Train SchemaLM using QLoRA"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training.yaml"),
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    train(
        config=config,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
