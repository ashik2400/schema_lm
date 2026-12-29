"""Model loading and QLoRA utilities for SchemaLM."""

from pathlib import Path
from typing import Any

from src.config import ProjectConfig


def get_compute_dtype(dtype_name: str) -> Any:
    """Convert a configuration string into a PyTorch dtype."""

    import torch

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    if dtype_name not in dtype_map:
        raise ValueError(
            f"Unsupported compute dtype: {dtype_name}"
        )

    return dtype_map[dtype_name]


def load_base_model(
    config: ProjectConfig,
    for_training: bool = False,
) -> tuple[Any, Any]:
    """Load the pretrained model and tokenizer."""

    import torch

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. "
            "Run model loading in a GPU-enabled Kaggle notebook."
        )

    compute_dtype = get_compute_dtype(
        config.model.compute_dtype
    )

    if (
        compute_dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "The selected GPU does not support BF16."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.id
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    model_kwargs = {
        "device_map": {"": 0},
        "torch_dtype": compute_dtype,
    }

    if config.model.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.model.quant_type,
            bnb_4bit_use_double_quant=config.model.double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )

        model_kwargs["quantization_config"] = (
            quantization_config
        )

    model = AutoModelForCausalLM.from_pretrained(
        config.model.id,
        **model_kwargs,
    )

    model.config.use_cache = not for_training

    if for_training:
        model.train()
    else:
        model.eval()

    return model, tokenizer


def attach_lora(
    model: Any,
    config: ProjectConfig,
) -> Any:
    """Prepare the base model and attach trainable LoRA layers."""

    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )

    model.config.use_cache = False

    if config.model.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=(
                config.training.gradient_checkpointing
            ),
        )

    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias=config.lora.bias,
        task_type=config.lora.task_type,
        target_modules=config.lora.target_modules,
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()

    return model


def load_adapter(
    config: ProjectConfig,
    adapter_path: str | Path,
) -> tuple[Any, Any]:
    """Load the base model with a saved LoRA adapter."""

    from peft import PeftModel

    adapter_path = Path(adapter_path)

    if not adapter_path.is_dir():
        raise FileNotFoundError(
            f"Adapter directory not found: {adapter_path}"
        )

    model, tokenizer = load_base_model(
        config,
        for_training=False,
    )

    model = PeftModel.from_pretrained(
        model,
        str(adapter_path),
        is_trainable=False,
    )

    model.eval()
    model.config.use_cache = True

    return model, tokenizer