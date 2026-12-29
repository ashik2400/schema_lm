"""Structured information extraction using SchemaLM."""

import argparse
import json
import time

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from jsonschema.exceptions import ValidationError, SchemaError

from src.config import load_config
from src.prompts import render_prompt
from src.schemas import validate_schema, validate_target
from src.metrics import strict_json_loads
from src.model import load_base_model, load_adapter


MAX_TEXT_LENGTH = 10000


@dataclass
class ExtractionResult:
    """Result of a structured extraction request."""

    raw_output: str = ""
    data: Any = None
    json_valid: bool = False
    schema_valid: bool = False
    error: str | None = None
    latency_ms: float | None = None
    model_variant: str = "baseline"
    length_exhausted: bool = False


def generate_raw(
    text: str,
    schema: dict[str, Any],
    model: Any,
    tokenizer: Any,
    max_new_tokens: int = 512,
    do_sample: bool = False,
) -> tuple[str, bool]:
    """Generate and decode only newly generated tokens."""

    import torch

    prompt = render_prompt(
        text=text,
        schema=schema,
        tokenizer=tokenizer,
    )

    encoded = tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)

    input_length = encoded["input_ids"].shape[-1]

    context_limit = getattr(
        model.config,
        "max_position_embeddings",
        None,
    )

    if (
        context_limit is not None
        and input_length + max_new_tokens > context_limit
    ):
        raise ValueError(
            "Input and generation budget exceed model context."
        )

    model.eval()

    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_tokens = output[0, input_length:]

    raw_output = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    eos_ids = model.generation_config.eos_token_id

    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    ended_with_eos = (
        len(generated_tokens) > 0
        and generated_tokens[-1].item() in (eos_ids or [])
    )

    length_exhausted = (
        len(generated_tokens) >= max_new_tokens
        and not ended_with_eos
    )

    return raw_output, length_exhausted


def extract(
    text: str,
    schema: dict[str, Any],
    model: Any,
    tokenizer: Any,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    model_variant: str = "baseline",
) -> ExtractionResult:
    """Extract information and validate the model response."""

    result = ExtractionResult(
        model_variant=model_variant,
    )

    # 1. Validate input

    try:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError("Input text is too long.")

        validate_schema(schema)

    except (ValueError, TypeError, SchemaError) as exc:
        result.error = f"Input error: {exc}"
        return result

    # 2. Generate model response

    start_time = time.perf_counter()

    try:
        import torch

        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)

        start_time = time.perf_counter()

        (
            result.raw_output,
            result.length_exhausted,
        ) = generate_raw(
            text=text,
            schema=schema,
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
        )

        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)

    except Exception as exc:
        result.error = (
            f"Generation error: "
            f"{type(exc).__name__}: {exc}"
        )
        return result

    finally:
        result.latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2,
        )

    # 3. Strict JSON parsing

    try:
        result.data = strict_json_loads(
            result.raw_output
        )
        result.json_valid = True

    except (ValueError, TypeError) as exc:
        result.error = f"Invalid JSON: {exc}"

        if result.length_exhausted:
            result.error += " (Generation token limit reached)"

        return result

    # 4. Validate root type

    if not isinstance(result.data, dict):
        result.error = "JSON root must be an object."
        return result

    # 5. Validate against the requested schema

    try:
        validate_target(
            result.data,
            schema,
        )
        result.schema_valid = True

    except (ValidationError, ValueError, TypeError) as exc:
        result.error = f"Schema validation error: {exc}"

    return result


def main() -> None:
    """Run structured extraction from the command line."""

    parser = argparse.ArgumentParser(
        description="SchemaLM structured extraction"
    )

    parser.add_argument(
        "--config",
        default="configs/training.yaml",
    )

    parser.add_argument(
        "--variant",
        choices=["baseline", "finetuned"],
        default="baseline",
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--text",
        required=True,
    )

    parser.add_argument(
        "--schema",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    config = load_config(args.config)

    with args.schema.open(
        "r",
        encoding="utf-8",
    ) as file:
        schema = strict_json_loads(file.read())

    validate_schema(schema)

    if args.variant == "finetuned":
        adapter_path = (
            args.adapter or config.paths.adapter_dir
        )

        model, tokenizer = load_adapter(
            config,
            adapter_path,
        )

    else:
        model, tokenizer = load_base_model(config)

    result = extract(
        text=args.text,
        schema=schema,
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=config.inference.max_new_tokens,
        do_sample=config.inference.do_sample,
        model_variant=args.variant,
    )

    print(
        json.dumps(
            asdict(result),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()