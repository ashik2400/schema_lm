
"""Unit tests for SchemaLM prompt construction."""

import json
from unittest.mock import Mock

import pytest

from src.prompts import (
    SYSTEM_PROMPT,
    serialize_json,
    build_messages,
    make_sft_record,
    render_prompt,
)


# --------------------------------------------------
# 1. Sample dataset record
# --------------------------------------------------

@pytest.fixture
def sample_record():
    return {
        "id": "po-test-001",
        "domain": "purchase_order",
        "difficulty": "missing_fields",
        "template_family": "test_template",
        "schema_family": "po_basic",
        "source_group_id": "group-test-001",
        "text": "Please order three laptops.",
        "schema": {
            "type": "object",
            "properties": {
                "product": {
                    "type": ["string", "null"]
                },
                "quantity": {
                    "type": ["integer", "null"]
                },
                "unit_price": {
                    "type": ["number", "null"]
                },
            },
            "required": [
                "product",
                "quantity",
                "unit_price",
            ],
            "additionalProperties": False,
        },
        "target": {
            "product": "laptops",
            "quantity": 3,
            "unit_price": None,
        },
    }


# --------------------------------------------------
# 2. JSON serialization tests
# --------------------------------------------------

def test_serialize_json():
    data = {
        "quantity": 3,
        "available": True,
        "price": None,
    }

    result = serialize_json(data)

    assert isinstance(result, str)
    assert json.loads(result) == data


def test_serialize_compact_json():
    result = serialize_json({"quantity": 3})

    assert result == '{"quantity":3}'


def test_serialize_unicode():
    data = {"price": "₹12000"}

    result = serialize_json(data)

    assert "₹" in result
    assert json.loads(result) == data


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_serialize_rejects_invalid_numbers(value):
    with pytest.raises(ValueError):
        serialize_json({"price": value})


# --------------------------------------------------
# 3. Message construction tests
# --------------------------------------------------

def test_build_messages_structure(sample_record):
    messages = build_messages(
        sample_record["text"],
        sample_record["schema"],
    )

    assert len(messages) == 2

    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    assert messages[0]["content"] == SYSTEM_PROMPT


def test_build_messages_contains_text(sample_record):
    messages = build_messages(
        sample_record["text"],
        sample_record["schema"],
    )

    assert sample_record["text"] in messages[1]["content"]


def test_build_messages_preserves_schema(sample_record):
    messages = build_messages(
        sample_record["text"],
        sample_record["schema"],
    )

    user_content = messages[1]["content"]

    schema_string = (
        user_content
        .split("JSON Schema:\n", 1)[1]
        .split("\nText:\n", 1)[0]
    )

    recovered_schema = json.loads(schema_string)

    assert recovered_schema == sample_record["schema"]


# --------------------------------------------------
# 4. SFT conversion tests
# --------------------------------------------------

def test_sft_record_structure(sample_record):
    result = make_sft_record(sample_record)

    assert set(result.keys()) == {
        "prompt",
        "completion",
    }

    assert len(result["prompt"]) == 2
    assert len(result["completion"]) == 1

    assert result["completion"][0]["role"] == "assistant"


def test_sft_completion_matches_target(sample_record):
    result = make_sft_record(sample_record)

    completion = result["completion"][0]["content"]

    assert json.loads(completion) == sample_record["target"]


def test_sft_preserves_null(sample_record):
    result = make_sft_record(sample_record)

    completion = json.loads(
        result["completion"][0]["content"]
    )

    assert "unit_price" in completion
    assert completion["unit_price"] is None


def test_target_not_in_prompt(sample_record):
    original = make_sft_record(sample_record)

    modified_record = {
        **sample_record,
        "target": {
            "product": "monitors",
            "quantity": 99,
            "unit_price": 1000,
        },
    }

    modified = make_sft_record(modified_record)

    assert original["prompt"] == modified["prompt"]

    assert (
        original["completion"]
        != modified["completion"]
    )


def test_metadata_not_in_prompt(sample_record):
    result = make_sft_record(sample_record)

    prompt_text = json.dumps(result["prompt"])

    assert sample_record["id"] not in prompt_text
    assert sample_record["source_group_id"] not in prompt_text


def test_sft_preserves_nested_objects():
    record = {
        "text": "Order two keyboards and one mouse.",
        "schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "product": {"type": "string"},
                            "quantity": {"type": "integer"},
                        },
                        "required": ["product", "quantity"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        },
        "target": {
            "items": [
                {"product": "keyboards", "quantity": 2},
                {"product": "mouse", "quantity": 1},
            ]
        },
    }

    result = make_sft_record(record)

    recovered_target = json.loads(
        result["completion"][0]["content"]
    )

    assert recovered_target == record["target"]


# --------------------------------------------------
# 5. Training and inference consistency
# --------------------------------------------------

def test_training_inference_prompt_consistency(sample_record):
    sft_record = make_sft_record(sample_record)

    inference_messages = build_messages(
        sample_record["text"],
        sample_record["schema"],
    )

    assert sft_record["prompt"] == inference_messages


# --------------------------------------------------
# 6. Chat template tests
# --------------------------------------------------

def test_render_prompt(sample_record):
    tokenizer = Mock()

    tokenizer.apply_chat_template.return_value = (
        "rendered prompt"
    )

    result = render_prompt(
        sample_record["text"],
        sample_record["schema"],
        tokenizer,
    )

    expected_messages = build_messages(
        sample_record["text"],
        sample_record["schema"],
    )

    tokenizer.apply_chat_template.assert_called_once_with(
        expected_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    assert result == "rendered prompt"
