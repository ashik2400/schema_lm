
"""Validate and preprocess SchemaLM datasets."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import load_config
from src.schemas import validate_schema, validate_target
from src.prompts import make_sft_record


SPLITS = ("train", "validation", "test", "ood_test")

REQUIRED_FIELDS = {
    "id",
    "domain",
    "difficulty",
    "template_family",
    "schema_family",
    "source_group_id",
    "text",
    "schema",
    "target",
}


# --------------------------------------------------
# 1. JSONL utilities
# --------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected an object in {path}, line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"Empty dataset: {path}")

    return records


def save_jsonl(
    records: list[dict[str, Any]],
    path: Path,
) -> None:
    """Save records as JSONL."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )


# --------------------------------------------------
# 2. Hashing utilities
# --------------------------------------------------

def record_hash(record: dict[str, Any]) -> str:
    """Hash normalized text and schema for duplicate detection."""

    normalized_text = " ".join(
        record["text"].split()
    ).casefold()

    content = {
        "text": normalized_text,
        "schema": record["schema"],
    }

    serialized = json.dumps(
        content,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


# --------------------------------------------------
# 3. Record validation
# --------------------------------------------------

def validate_record(record: dict[str, Any]) -> None:
    """Validate a canonical dataset record."""

    missing = REQUIRED_FIELDS - record.keys()

    if missing:
        raise ValueError(
            f"Missing record fields: {sorted(missing)}"
        )

    metadata_fields = REQUIRED_FIELDS - {"schema", "target"}

    for field in metadata_fields:
        if (
            not isinstance(record[field], str)
            or not record[field].strip()
        ):
            raise ValueError(
                f"Invalid or empty field: {field}"
            )

    validate_schema(record["schema"])

    validate_target(
        record["target"],
        record["schema"],
    )


# --------------------------------------------------
# 4. Dataset validation and leakage checks
# --------------------------------------------------

def validate_datasets(
    datasets: dict[str, list[dict[str, Any]]],
) -> None:
    """Validate records and prevent cross-split leakage."""

    seen_ids = set()
    seen_hashes = {}

    group_owners = {}
    template_owners = {}

    for split, records in datasets.items():
        print(f"Validating {split}: {len(records)} records")

        for record in records:
            try:
                validate_record(record)
            except Exception as exc:
                raise ValueError(
                    f"Invalid record in {split}: "
                    f"{record.get('id', 'unknown')}"
                ) from exc

            record_id = record["id"]

            # Unique record IDs
            if record_id in seen_ids:
                raise ValueError(
                    f"Duplicate record ID: {record_id}"
                )

            seen_ids.add(record_id)

            # Duplicate text-schema combinations
            fingerprint = record_hash(record)

            if fingerprint in seen_hashes:
                previous_split, previous_id = seen_hashes[fingerprint]

                raise ValueError(
                    f"Duplicate record: {record_id} ({split}) "
                    f"matches {previous_id} ({previous_split})"
                )

            seen_hashes[fingerprint] = (split, record_id)

            # Source-group leakage
            group_id = record["source_group_id"]

            previous_split = group_owners.get(group_id)

            if previous_split is not None and previous_split != split:
                raise ValueError(
                    f"Source-group leakage: {group_id} "
                    f"appears in {previous_split} and {split}"
                )

            group_owners[group_id] = split

            # Template-family leakage
            template_key = (
                record["domain"],
                record["template_family"],
            )

            previous_split = template_owners.get(template_key)

            if previous_split is not None and previous_split != split:
                raise ValueError(
                    f"Template leakage: {template_key} "
                    f"appears in {previous_split} and {split}"
                )

            template_owners[template_key] = split

    # Ensure the OOD domain is genuinely unseen
    known_domains = {
        record["domain"]
        for split in ("train", "validation", "test")
        for record in datasets[split]
    }

    ood_domains = {
        record["domain"]
        for record in datasets["ood_test"]
    }

    overlap = known_domains & ood_domains

    if overlap:
        raise ValueError(
            f"OOD domain leakage: {sorted(overlap)}"
        )

    if ood_domains != {"event_registration"}:
        raise ValueError(
            f"Unexpected OOD domains: {sorted(ood_domains)}"
        )

    # Ensure in-domain evaluation uses known domains
    train_domains = {
        record["domain"]
        for record in datasets["train"]
    }

    for split in ("validation", "test"):
        split_domains = {
            record["domain"]
            for record in datasets[split]
        }

        unseen = split_domains - train_domains

        if unseen:
            raise ValueError(
                f"Unexpected unseen domains in {split}: {unseen}"
            )

    print("All dataset validation checks passed.")


# --------------------------------------------------
# 5. Dataset statistics
# --------------------------------------------------

def get_split_statistics(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate statistics for a dataset split."""

    return {
        "total_records": len(records),

        "domains": dict(
            Counter(r["domain"] for r in records)
        ),

        "difficulties": dict(
            Counter(r["difficulty"] for r in records)
        ),

        "template_families": dict(
            Counter(r["template_family"] for r in records)
        ),

        "schema_families": dict(
            Counter(r["schema_family"] for r in records)
        ),

        "unique_source_groups": len({
            r["source_group_id"] for r in records
        }),
    }


# --------------------------------------------------
# 6. Manifest generation
# --------------------------------------------------

def create_manifest(
    datasets: dict[str, list[dict[str, Any]]],
    raw_dir: Path,
    processed_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Create dataset provenance and reproducibility metadata."""

    train_schema_families = {
        (r["domain"], r["schema_family"])
        for r in datasets["train"]
    }

    test_schema_families = {
        (r["domain"], r["schema_family"])
        for r in datasets["test"]
    }

    held_out_schemas = sorted(
        test_schema_families - train_schema_families
    )

    manifest = {
        "project": "SchemaLM",
        "seed": seed,

        "generator_versions": sorted({
            r.get("generator_version", "unknown")
            for records in datasets.values()
            for r in records
        }),

        "total_records": sum(
            len(records)
            for records in datasets.values()
        ),

        "splits": {},

        "held_out_test_schema_families": held_out_schemas,

        "ood_domains": sorted({
            r["domain"]
            for r in datasets["ood_test"]
        }),

        "sft_format": "conversational_prompt_completion",

        "token_length_validation": "pending",

        "limitations": [
            "Dataset is synthetically generated.",
            "Template-based text may differ from real-world text.",
            "Schema validity does not guarantee factual correctness.",
        ],

        "sft_files": {},
    }

    for split, records in datasets.items():
        statistics = get_split_statistics(records)

        statistics["raw_sha256"] = file_hash(
            raw_dir / f"{split}.jsonl"
        )

        statistics["processed_sha256"] = file_hash(
            processed_dir / f"{split}.jsonl"
        )

        manifest["splits"][split] = statistics

    for split in ("train", "validation"):
        filename = f"{split}_sft.jsonl"

        manifest["sft_files"][filename] = {
            "total_records": len(datasets[split]),
            "sha256": file_hash(processed_dir / filename),
        }

    return manifest


# --------------------------------------------------
# 7. Main preprocessing pipeline
# --------------------------------------------------

def preprocess(
    raw_dir: Path,
    processed_dir: Path,
    seed: int,
) -> None:
    """Run the complete preprocessing pipeline."""

    if raw_dir.resolve() == processed_dir.resolve():
        raise ValueError(
            "Raw and processed directories must be different."
        )

    print("=" * 60)
    print("SchemaLM Data Preprocessing")
    print("=" * 60)

    print(f"Raw directory: {raw_dir}")
    print(f"Processed directory: {processed_dir}")

    # Load all datasets
    datasets = {
        split: load_jsonl(raw_dir / f"{split}.jsonl")
        for split in SPLITS
    }

    # Validate before writing any output
    validate_datasets(datasets)

    processed_dir.mkdir(parents=True, exist_ok=True)

    # Preserve canonical datasets
    for split, records in datasets.items():
        output_path = processed_dir / f"{split}.jsonl"

        save_jsonl(records, output_path)

        print(f"Saved {len(records)} records to {output_path}")

    # Convert train and validation into SFT format
    for split in ("train", "validation"):
        sft_records = [
            make_sft_record(record)
            for record in datasets[split]
        ]

        output_path = processed_dir / f"{split}_sft.jsonl"

        save_jsonl(sft_records, output_path)

        print(
            f"Saved {len(sft_records)} SFT records "
            f"to {output_path}"
        )

    # Generate dataset manifest
    manifest = create_manifest(
        datasets=datasets,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        seed=seed,
    )

    manifest_path = processed_dir / "manifest.json"

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print(f"Manifest saved to {manifest_path}")

    print("\nDataset summary:")

    for split, records in datasets.items():
        print(f"  {split}: {len(records)} records")

    print(f"  Total: {manifest['total_records']} records")

    print("\nPreprocessing completed successfully.")


# --------------------------------------------------
# 8. Command-line interface
# --------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess SchemaLM datasets"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training.yaml"),
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    raw_dir = args.raw_dir or Path("data/raw")

    processed_dir = (
        args.processed_dir
        or Path(config.paths.train).parent
    )

    if args.smoke:
        if args.raw_dir is None:
            raw_dir = raw_dir / "smoke"

        if args.processed_dir is None:
            processed_dir = processed_dir / "smoke"

    preprocess(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        seed=config.seed,
    )


if __name__ == "__main__":
    main()
