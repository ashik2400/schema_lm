import pytest

from collections import Counter

from src.generate_data import (
    SyntheticDataGenerator,
    SPLIT_COUNTS,
    SMOKE_SPLIT_COUNTS,
    build_split_plan,
    generate_datasets,
    validate_datasets,
    write_jsonl,
    read_jsonl,
    text_fingerprint,
)

from src.schemas import (
    TRAIN_DOMAINS,
    OOD_DOMAINS,
    validate_target,
)

@pytest.fixture(scope="module")
def smoke_datasets():

    return generate_datasets(
        seed=42,
        smoke=True,
    )

def test_smoke_counts(smoke_datasets):

    for split, count in SMOKE_SPLIT_COUNTS.items():

        assert len(
            smoke_datasets[split]
        ) == count


def test_all_targets_valid(smoke_datasets):

    for records in smoke_datasets.values():

        for record in records:

            validate_target(
                record["target"],
                record["schema"],
            )

def test_target_keys(smoke_datasets):

    for records in smoke_datasets.values():

        for record in records:

            assert set(
                record["target"]
            ) == set(
                record["schema"]["properties"]
            )

def test_unique_ids(smoke_datasets):

    ids = [
        record["id"]
        for records in smoke_datasets.values()
        for record in records
    ]

    assert len(ids) == len(set(ids))


def test_unique_texts(smoke_datasets):

    hashes = [
        text_fingerprint(record["text"])
        for records in smoke_datasets.values()
        for record in records
    ]

    assert len(hashes) == len(set(hashes))

def test_source_group_separation(smoke_datasets):

    groups = {}

    for split, records in smoke_datasets.items():

        for record in records:

            group = record["source_group_id"]

            if group in groups:
                assert groups[group] == split

            groups[group] = split

def test_template_separation(smoke_datasets):

    templates = {
        split: {
            record["template_family"]
            for record in records
        }
        for split, records
        in smoke_datasets.items()
    }

    splits = list(templates)

    for index, split_a in enumerate(splits):

        for split_b in splits[index + 1:]:

            assert templates[split_a].isdisjoint(
                templates[split_b]
            )

def test_ood_separation(smoke_datasets):

    for split in (
        "train",
        "validation",
        "test",
    ):

        assert all(
            record["domain"] in TRAIN_DOMAINS
            for record in smoke_datasets[split]
        )

    assert all(
        record["domain"] in OOD_DOMAINS
        for record in smoke_datasets["ood_test"]
    )

def test_heldout_schema_separation(
    smoke_datasets,
):

    assert all(
        "_heldout_" not in record["schema_family"]
        for record in smoke_datasets["train"]
    )

def test_reproducibility(smoke_datasets):

    second_run = generate_datasets(
        seed=42,
        smoke=True,
    )

    assert smoke_datasets == second_run

def test_missing_fields(smoke_datasets):

    records = [
        record
        for split_records in smoke_datasets.values()
        for record in split_records
        if record["difficulty"] == "missing_fields"
    ]

    assert records

    for record in records:

        assert any(
            value is None
            for value in record["target"].values()
        )

def test_nested_purchase_order():

    generator = SyntheticDataGenerator(42)

    record = generator.generate(
        "purchase_order",
        "nested",
    )

    items = record["target"]["items"]

    assert 2 <= len(items) <= 4

    for item in items:

        assert set(item) == {
            "product",
            "quantity",
            "unit_price",
        }

def test_jsonl_roundtrip(
    smoke_datasets,
    tmp_path,
):

    path = tmp_path / "train.jsonl"

    original = smoke_datasets["train"]

    write_jsonl(
        original,
        path,
    )

    loaded = read_jsonl(path)

    assert original == loaded

def test_invalid_ood_generation():

    generator = SyntheticDataGenerator(42)

    with pytest.raises(ValueError):

        generator.generate_for_split(
            domain="event_registration",
            difficulty="simple",
            split="train",
        )

def test_invalid_heldout_training():

    generator = SyntheticDataGenerator(42)

    with pytest.raises(ValueError):

        generator.generate_for_split(
            domain="purchase_order",
            difficulty="simple",
            split="train",
            schema_variant="heldout",
        )

def test_full_training_plan():

    plan = build_split_plan(
        split="train",
        smoke=False,
    )

    assert len(plan) == SPLIT_COUNTS["train"]

    domain_counts = Counter(
        domain
        for domain, difficulty in plan
    )

    assert domain_counts == {
        domain: 800
        for domain in TRAIN_DOMAINS
    }

    difficulty_counts = Counter(
        difficulty
        for domain, difficulty in plan
    )

    assert difficulty_counts == {
        "simple": 1400,
        "missing_fields": 1000,
        "distractors": 800,
        "nested": 400,
        "multiple_entities": 400,
    }

def test_complete_validation(smoke_datasets):

    validate_datasets(
        datasets=smoke_datasets,
        smoke=True,
    )
@pytest.mark.parametrize("domain", TRAIN_DOMAINS)
def test_multiple_entity_template_separation(domain):

    generator = SyntheticDataGenerator(seed=42)

    records = [
        generator.generate_for_split(
            domain=domain,
            difficulty="multiple_entities",
            split=split,
        )
        for split in ("train", "validation", "test")
    ]

    templates = {
        record["template_family"]
        for record in records
    }

    assert len(templates) == 3