
"""Unit tests for SchemaLM evaluation metrics."""

import pytest

from src.metrics import (
    MISSING,
    strict_json_loads,
    values_equal,
    iter_leaves,
    get_value,
    score_prediction,
    aggregate_metrics,
)


# --------------------------------------------------
# 1. Shared test data
# --------------------------------------------------

@pytest.fixture
def schema():
    return {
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
    }


@pytest.fixture
def target():
    return {
        "product": "Laptop",
        "quantity": 5,
        "unit_price": None,
    }


# --------------------------------------------------
# 2. Strict JSON parsing
# --------------------------------------------------

def test_valid_json():
    result = strict_json_loads('{"quantity": 5}')

    assert result == {"quantity": 5}


@pytest.mark.parametrize(
    "raw_output",
    [
        '{"quantity": 5',
        '{"quantity": 5,}',
        "{'quantity': 5}",
        '{"quantity": NaN}',
        '{"quantity": Infinity}',
        '{"quantity": -Infinity}',
        '{"quantity": 1e999}',
        '{"quantity": 3, "quantity": 5}',
        '```json\n{"quantity": 5}\n```',
        '{"quantity": 5} Here is your result.',
        'Here is your result: {"quantity": 5}',
        '',
    ],
)
def test_invalid_json(raw_output):
    with pytest.raises(ValueError):
        strict_json_loads(raw_output)


def test_valid_json_array():
    assert strict_json_loads("[1, 2, 3]") == [1, 2, 3]


def test_nested_duplicate_keys():
    with pytest.raises(ValueError):
        strict_json_loads(
            '{"item": {"quantity": 2, "quantity": 3}}'
        )


# --------------------------------------------------
# 3. Type-aware equality
# --------------------------------------------------

@pytest.mark.parametrize(
    "expected, predicted, correct",
    [
        (5, 5, True),
        (5, 5.0, True),
        (5, "5", False),
        (True, 1, False),
        (False, 0, False),
        (True, True, True),
        (None, None, True),
        (None, MISSING, False),
        ("Laptop", "laptop", False),
        ("Laptop", "Laptop ", False),
        ([1, 2], [2, 1], False),
        ([1, 2], [1, 2], True),
        ([1, 2], [1, 2, 3], False),
        ({}, {}, True),
        ([], [], True),
        ([], {}, False),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, True),
        ({"a": True}, {"a": 1}, False),
        ({"a": 1}, {"a": 1, "b": 2}, False),
    ],
)
def test_values_equal(expected, predicted, correct):
    assert values_equal(expected, predicted) is correct


# --------------------------------------------------
# 4. Nested field traversal
# --------------------------------------------------

def test_iter_leaves():
    data = {
        "customer": "John",
        "items": [
            {
                "product": "Laptop",
                "quantity": 2,
            },
            {
                "product": "Mouse",
                "quantity": 5,
            },
        ],
    }

    leaves = dict(iter_leaves(data))

    assert len(leaves) == 5

    assert leaves[("customer",)] == "John"
    assert leaves[("items", 0, "product")] == "Laptop"
    assert leaves[("items", 0, "quantity")] == 2
    assert leaves[("items", 1, "product")] == "Mouse"
    assert leaves[("items", 1, "quantity")] == 5


def test_empty_containers_are_leaves():
    data = {
        "items": [],
        "metadata": {},
        "price": None,
    }

    leaves = dict(iter_leaves(data))

    assert len(leaves) == 3
    assert leaves[("items",)] == []
    assert leaves[("metadata",)] == {}
    assert leaves[("price",)] is None


def test_get_nested_value():
    data = {
        "items": [
            {"quantity": 5}
        ]
    }

    assert get_value(
        data, ("items", 0, "quantity")
    ) == 5


def test_missing_path():
    assert get_value({}, ("quantity",)) is MISSING


def test_explicit_null():
    assert get_value(
        {"quantity": None},
        ("quantity",),
    ) is None


def test_wrong_container_type():
    data = {"items": "Laptop"}

    assert get_value(
        data, ("items", 0, "quantity")
    ) is MISSING


def test_array_index_out_of_range():
    assert get_value(
        {"items": []},
        ("items", 0),
    ) is MISSING


# --------------------------------------------------
# 5. Individual prediction scoring
# --------------------------------------------------

def test_perfect_prediction(schema, target):
    raw = (
        '{"product": "Laptop", '
        '"quantity": 5, "unit_price": null}'
    )

    result = score_prediction(raw, target, schema)

    assert result["json_valid"] is True
    assert result["object_valid"] is True
    assert result["schema_valid"] is True
    assert result["exact_match"] is True

    assert result["correct_fields"] == 3
    assert result["total_fields"] == 3
    assert result["expected_null_fields"] == 1
    assert result["correct_null_fields"] == 1
    assert result["unsupported_fills"] == 0
    assert result["extra_leaves"] == 0
    assert result["error"] is None


def test_partial_prediction(schema, target):
    raw = (
        '{"product": "Laptop", '
        '"quantity": 3, "unit_price": null}'
    )

    result = score_prediction(raw, target, schema)

    assert result["json_valid"] is True
    assert result["schema_valid"] is True
    assert result["exact_match"] is False
    assert result["correct_fields"] == 2
    assert result["total_fields"] == 3


def test_invalid_json_prediction(schema, target):
    result = score_prediction(
        "This is not JSON",
        target,
        schema,
    )

    assert result["json_valid"] is False
    assert result["schema_valid"] is False
    assert result["exact_match"] is False
    assert result["correct_fields"] == 0

    # Invalid predictions must remain in the denominator.
    assert result["total_fields"] == 3
    assert result["expected_null_fields"] == 1
    assert result["error"] is not None


def test_wrong_root_type(schema, target):
    result = score_prediction(
        '[1, 2, 3]',
        target,
        schema,
    )

    assert result["json_valid"] is True
    assert result["object_valid"] is False
    assert result["schema_valid"] is False
    assert result["correct_fields"] == 0


def test_wrong_field_type(schema, target):
    raw = (
        '{"product": "Laptop", '
        '"quantity": "5", "unit_price": null}'
    )

    result = score_prediction(raw, target, schema)

    assert result["json_valid"] is True
    assert result["schema_valid"] is False
    assert result["exact_match"] is False
    assert result["correct_fields"] == 2


def test_missing_required_field(schema, target):
    raw = '{"product": "Laptop", "quantity": 5}'

    result = score_prediction(raw, target, schema)

    assert result["schema_valid"] is False
    assert result["correct_fields"] == 2
    assert result["correct_null_fields"] == 0
    assert result["missing_fields"] == 1
    assert result["missing_null_fields"] == 1
    assert result["unsupported_fills"] == 0


def test_unsupported_fill(schema, target):
    raw = (
        '{"product": "Laptop", '
        '"quantity": 5, "unit_price": 45000}'
    )

    result = score_prediction(raw, target, schema)

    assert result["schema_valid"] is True
    assert result["exact_match"] is False
    assert result["correct_fields"] == 2
    assert result["correct_null_fields"] == 0
    assert result["unsupported_fills"] == 1


def test_extra_field(schema, target):
    raw = (
        '{"product": "Laptop", '
        '"quantity": 5, "unit_price": null, '
        '"currency": "INR"}'
    )

    result = score_prediction(raw, target, schema)

    assert result["schema_valid"] is False
    assert result["exact_match"] is False
    assert result["correct_fields"] == 3
    assert result["extra_leaves"] == 1


def test_object_key_order(schema, target):
    raw = (
        '{"unit_price": null, '
        '"quantity": 5, "product": "Laptop"}'
    )

    result = score_prediction(raw, target, schema)

    assert result["exact_match"] is True


# --------------------------------------------------
# 6. Nested prediction scoring
# --------------------------------------------------

def test_nested_prediction():
    nested_schema = {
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
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }

    target = {
        "items": [
            {"product": "Laptop", "quantity": 2},
            {"product": "Mouse", "quantity": 5},
        ]
    }

    raw = (
        '{"items": ['
        '{"product": "Laptop", "quantity": 2},'
        '{"product": "Mouse", "quantity": 3}'
        ']}'
    )

    result = score_prediction(
        raw, target, nested_schema
    )

    assert result["schema_valid"] is True
    assert result["exact_match"] is False
    assert result["correct_fields"] == 3
    assert result["total_fields"] == 4


# --------------------------------------------------
# 7. Aggregate metrics
# --------------------------------------------------

def test_aggregate_metrics(schema, target):
    predictions = [
        '{"product": "Laptop", '
        '"quantity": 5, "unit_price": null}',

        '{"product": "Laptop", '
        '"quantity": 3, "unit_price": 45000}',

        "Invalid JSON",
    ]

    results = [
        score_prediction(raw, target, schema)
        for raw in predictions
    ]

    metrics = aggregate_metrics(results)

    assert metrics["n"] == 3

    assert metrics["json_validity"] == pytest.approx(2 / 3)
    assert metrics["schema_compliance"] == pytest.approx(2 / 3)
    assert metrics["exact_match"] == pytest.approx(1 / 3)

    assert metrics["field_accuracy"] == pytest.approx(4 / 9)

    assert metrics["missing_value_accuracy"] == pytest.approx(
        1 / 3
    )

    assert metrics["unsupported_fill_rate"] == pytest.approx(
        1 / 3
    )

    assert metrics["counts"]["invalid_json_outputs"] == 1
    assert metrics["counts"]["total_fields"] == 9
    assert metrics["counts"]["correct_fields"] == 4
    assert metrics["counts"]["invalid_output_null_fields"] == 1


def test_micro_average():
    schema = {"type": "object"}

    first = score_prediction(
        '{"a": 1}',
        {"a": 1},
        schema,
    )

    second = score_prediction(
        '{"a": 1, "b": 0, "c": 0}',
        {"a": 1, "b": 2, "c": 3},
        schema,
    )

    metrics = aggregate_metrics([first, second])

    assert metrics["field_accuracy"] == pytest.approx(2 / 4)


def test_empty_results():
    metrics = aggregate_metrics([])

    assert metrics["n"] == 0
    assert metrics["json_validity"] is None
    assert metrics["schema_compliance"] is None
    assert metrics["field_accuracy"] is None
    assert metrics["exact_match"] is None


def test_no_expected_null_fields():
    result = score_prediction(
        '{"quantity": 5}',
        {"quantity": 5},
        {"type": "object"},
    )

    metrics = aggregate_metrics([result])

    assert metrics["missing_value_accuracy"] is None
    assert metrics["unsupported_fill_rate"] is None
