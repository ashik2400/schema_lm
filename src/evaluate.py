
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import load_config
from src.metrics import score_prediction, aggregate_metrics


def load_records(path: str | Path) -> list[dict]:
    """Load canonical evaluation records."""
    with Path(path).open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_json(path: Path, data: dict) -> None:
    """Save a formatted JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    temporary.replace(path)


def file_hash(path: str | Path) -> str:
    """Calculate a SHA-256 file checksum."""
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def grouped_metrics(
    predictions: list[dict],
    group_key: str,
) -> dict:
    """Calculate metrics separately for each group."""
    groups = defaultdict(list)

    for prediction in predictions:
        groups[prediction[group_key]].append(prediction)

    return {
        name: {
            **aggregate_metrics(rows),
            "n": len(rows),
        }
        for name, rows in sorted(groups.items())
    }


def evaluate_record(
    record: dict,
    split: str,
    model: Any,
    tokenizer: Any,
    config: Any,
    variant: str,
) -> dict:
    """Generate and score a single prediction."""
    from src.inference import extract

    result = extract(
        text=record["text"],
        schema=record["schema"],
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=config.inference.max_new_tokens,
        do_sample=config.inference.do_sample,
        model_variant=variant,
    )

    scores = score_prediction(
        raw_output=result.raw_output,
        target=record["target"],
        schema=record["schema"],
    )

    return {
        **scores,
        "id": record["id"],
        "split": split,
        "domain": record["domain"],
        "difficulty": record["difficulty"],
        "schema_family": record["schema_family"],
        "template_family": record["template_family"],
        "model_variant": variant,
        "target": record["target"],
        "raw_output": result.raw_output,
        "prediction": result.data,
        "error": result.error,
        "latency_ms": result.latency_ms,
    }


def evaluate_split(
    records: list[dict],
    split: str,
    model: Any,
    tokenizer: Any,
    config: Any,
    variant: str,
    predictions_path: Path,
    existing_predictions: dict,
) -> dict:
    """Evaluate one dataset split and save predictions."""

    predictions = []
    total = len(records)

    print(f"\nEvaluating {split}: {total} records")

    with predictions_path.open(
        "a", encoding="utf-8"
    ) as file:

        for index, record in enumerate(records, start=1):

            key = (split, record["id"])

            if key in existing_predictions:
                prediction = existing_predictions[key]

            else:
                prediction = evaluate_record(
                    record=record,
                    split=split,
                    model=model,
                    tokenizer=tokenizer,
                    config=config,
                    variant=variant,
                )

                file.write(
                    json.dumps(
                        prediction,
                        ensure_ascii=False,
                        allow_nan=False,
                    ) + "\n"
                )

                file.flush()

            predictions.append(prediction)

            if index % 10 == 0 or index == total:
                print(f"  Progress: {index}/{total}")

    return {
        **aggregate_metrics(predictions),
        "n": len(predictions),
        "by_domain": grouped_metrics(
            predictions, "domain"
        ),
        "by_difficulty": grouped_metrics(
            predictions, "difficulty"
        ),
        "by_schema_family": grouped_metrics(
            predictions, "schema_family"
        ),
        "by_template_family": grouped_metrics(
            predictions, "template_family"
        ),
    }


def run_evaluation(
    config_path: str,
    variant: str,
    split: str,
    adapter_path: str | None = None,
    limit: int | None = None,
    resume: bool = False,
) -> dict:
    """Run a reproducible model evaluation."""
    from src.model import load_base_model, load_adapter

    config = load_config(config_path)

    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive.")

    if variant == "finetuned" and not adapter_path:
        raise ValueError(
            "Fine-tuned evaluation requires --adapter."
        )

    results_dir = Path(config.paths.results_dir)

    # Keep smoke evaluation separate from final results.
    if limit is not None:
        results_dir = results_dir / f"limited_{limit}"

    results_dir.mkdir(parents=True, exist_ok=True)

    suffix = variant if split == "all" else f"{variant}_{split}"

    predictions_path = (
        results_dir / f"{suffix}_predictions.jsonl"
    )

    results_path = (
        results_dir / f"{suffix}_results.json"
    )

    metadata_path = (
        results_dir / f"{suffix}_run_metadata.json"
    )

    split_paths = {
        "test": config.paths.test,
        "ood_test": config.paths.ood_test,
    }

    selected_splits = (
        ["test", "ood_test"]
        if split == "all"
        else [split]
    )

    metadata = {
        "model_variant": variant,
        "model_id": config.model.id,
        "config_hash": file_hash(config_path),
        "adapter_path": adapter_path,
        "limit": limit,
        "dataset_hashes": {
            name: file_hash(split_paths[name])
            for name in selected_splits
        },
    }

    existing_predictions = {}

    if resume and predictions_path.exists():

        if not metadata_path.exists():
            raise ValueError(
                "Cannot resume without run metadata."
            )

        previous_metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if previous_metadata != metadata:
            raise ValueError(
                "Evaluation settings changed. "
                "Start a new evaluation without --resume."
            )

        for row in load_records(predictions_path):
            key = (row["split"], row["id"])

            if key in existing_predictions:
                raise ValueError(
                    f"Duplicate prediction: {key}"
                )

            existing_predictions[key] = row

        print(
            f"Resuming from "
            f"{len(existing_predictions)} predictions."
        )

    else:
        predictions_path.write_text(
            "", encoding="utf-8"
        )

    save_json(metadata_path, metadata)

    print("=" * 60)
    print("SchemaLM Evaluation")
    print("=" * 60)
    print(f"Model: {config.model.id}")
    print(f"Variant: {variant}")
    print(f"Splits: {selected_splits}")

    if variant == "baseline":
        model, tokenizer = load_base_model(
            config, for_training=False
        )
    else:
        model, tokenizer = load_adapter(
            config, adapter_path
        )

    report = {
        **metadata,
        "splits": {},
    }

    for split_name in selected_splits:

        records = load_records(
            split_paths[split_name]
        )

        if limit is not None:
            records = records[:limit]

        if not records:
            raise ValueError(
                f"Empty evaluation split: {split_name}"
            )

        split_results = evaluate_split(
            records=records,
            split=split_name,
            model=model,
            tokenizer=tokenizer,
            config=config,
            variant=variant,
            predictions_path=predictions_path,
            existing_predictions=existing_predictions,
        )

        report["splits"][split_name] = split_results

        save_json(results_path, report)

        print(f"\nResults for {split_name}:")

        for name in [
            "json_validity",
            "schema_compliance",
            "field_accuracy",
            "exact_match",
            "missing_value_accuracy",
            "unsupported_fill_rate",
        ]:
            value = split_results.get(name)

            if isinstance(value, (int, float)):
                print(f"  {name}: {value:.2%}")
            else:
                print(f"  {name}: N/A")

    print("\nEvaluation completed.")
    print(f"Predictions: {predictions_path}")
    print(f"Results: {results_path}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SchemaLM models."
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
        "--split",
        choices=["test", "ood_test", "all"],
        default="all",
    )

    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    run_evaluation(
        config_path=args.config,
        variant=args.variant,
        split=args.split,
        adapter_path=args.adapter,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
