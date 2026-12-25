
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(StrictConfig):
    id: str
    load_in_4bit: bool
    quant_type: Literal["nf4", "fp4"]
    double_quant: bool
    compute_dtype: Literal["float16", "bfloat16", "float32"]
    enable_thinking: bool


class LoRAConfig(StrictConfig):
    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    bias: Literal["none", "all", "lora_only"]
    task_type: Literal["CAUSAL_LM"]
    target_modules: list[str] = Field(min_length=1)


class TrainingConfig(StrictConfig):
    epochs: int = Field(gt=0)
    max_length: int = Field(gt=0)

    per_device_train_batch_size: int = Field(gt=0)
    per_device_eval_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    gradient_checkpointing: bool

    learning_rate: float = Field(gt=0)
    lr_scheduler_type: str
    warmup_ratio: float = Field(ge=0, le=1)

    fp16: bool
    bf16: bool
    completion_only_loss: bool
    optim: str

    logging_steps: int = Field(gt=0)
    eval_steps: int = Field(gt=0)
    save_steps: int = Field(gt=0)
    save_total_limit: int = Field(gt=0)
    packing: bool

    @model_validator(mode="after")
    def validate_precision(self):
        if self.fp16 and self.bf16:
            raise ValueError(
                "fp16 and bf16 cannot both be enabled."
            )
        return self

    @property
    def effective_batch_size(self) -> int:
        """Effective batch size for single-GPU training."""
        return (
            self.per_device_train_batch_size
            * self.gradient_accumulation_steps
        )


class InferenceConfig(StrictConfig):
    do_sample: bool
    max_new_tokens: int = Field(gt=0)


class PathsConfig(StrictConfig):
    train: Path
    validation: Path
    test: Path
    ood_test: Path
    output_dir: Path
    adapter_dir: Path
    results_dir: Path


class ProjectConfig(StrictConfig):
    seed: int = Field(ge=0)
    model: ModelConfig
    lora: LoRAConfig
    training: TrainingConfig
    inference: InferenceConfig
    paths: PathsConfig


def load_config(
    path: str | Path = "configs/training.yaml",
) -> ProjectConfig:
    """Load and validate the project configuration."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    return ProjectConfig.model_validate(raw_config)


if __name__ == "__main__":
    config = load_config()

    print("Configuration loaded successfully!")
    print("Model:", config.model.id)
    print("LoRA rank:", config.lora.r)
    print("Learning rate:", config.training.learning_rate)
    print("Epochs:", config.training.epochs)
    print(
        "Effective batch size:",
        config.training.effective_batch_size,
    )
