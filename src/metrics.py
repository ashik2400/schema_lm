
"""Strict JSON parsing and evaluation metrics for SchemaLM."""

import json
import math
from typing import Any, Iterator

from jsonschema import Draft202012Validator


MISSING = object()

Path = tuple[str | int, ...]


# --------------------------------------------------
# 1. Strict JSON parsing
# --------------------------------------------------

def reject_constant(value: str) -> None:
    """Reject non-standard JSON constants."""
    raise ValueError(f"Invalid JSON constant: {value}")


def reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Reject duplicate keys inside JSON objects."""
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def parse_finite_float(value: str) -> float:
    """Reject numbers that overflow into infinity."""
    number = float(value)

    if not math.isfinite(number):
        raise ValueError(f"Non-finite JSON number: {value}")

    return number


def strict_json_loads(raw_output: str) -> Any:
    """Parse JSON without repairing malformed model output."""
    return json.loads(
        raw_output,
        parse_constant=reject_constant,
        object_pairs_hook=reject_duplicate_keys,
        parse_float=parse_finite_float,
    )


# --------------------------------------------------
# 2. Type-aware equality
# --------------------------------------------------

def values_equal(expected: Any, predicted: Any) -> bool:
    """Compare JSON values while respecting their types."""

    if predicted is MISSING:
        return False

    if expected is None or predicted is None:
        return expected is predicted

    # Python considers True == 1, which is undesirable here.
    if isinstance(expected, bool) or isinstance(predicted, bool):
        return (
            type(expected) is type(predicted)
            and expected == predicted
        )

    # Numerically equivalent JSON numbers are accepted.
    if isinstance(expected, (int, float)):
        return (
            isinstance(predicted, (int, float))
            and expected == predicted
        )

    if type(expected) is not type(predicted):
        return False

    if isinstance(expected, dict):
        return (
            expected.keys() == predicted.keys()
            and all(
                values_equal(value, predicted[key])
                for key, value in expected.items()
            )
        )

    if isinstance(expected, list):
        return (
            len(expected) == len(predicted)
            and all(
                values_equal(a, b)
                for a, b in zip(expected, predicted)
            )
        )

    return expected == predicted


# --------------------------------------------------
# 3. Nested field traversal
# --------------------------------------------------

def iter_leaves(
    value: Any,
    path: Path = (),
) -> Iterator[tuple[Path, Any]]:
    """Recursively yield terminal JSON paths and values."""

    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from iter_leaves(child, path + (key,))

    elif isinstance(value, list) and value:
        for index, child in enumerate(value):
            yield from iter_leaves(child, path + (index,))

    else:
        # Includes scalars, null, empty arrays and empty objects.
        yield path, value


def get_value(data: Any, path: Path) -> Any:
    """Retrieve a nested value or return the MISSING sentinel."""

    current = data

    for part in path:
        if isinstance(part, str):
            if not isinstance(current, dict):
                return MISSING

            if part not in current:
                return MISSING

            current = current[part]

        elif isinstance(part, int):
            if not isinstance(current, list):
                return MISSING

            if not 0 <= part < len(current):
                return MISSING

            current = current[part]

    return current


# --------------------------------------------------
# 4. Evaluate one prediction
# --------------------------------------------------

def score_prediction(
    raw_output: str,
    target: dict[str, Any],
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one raw model response against its gold target."""

    gold_leaves = list(iter_leaves(target))

    result = {
        "raw_output": raw_output,
        "prediction": None,
        "json_valid": False,
        "object_valid": False,
        "schema_valid": False,
        "exact_match": False,
        "correct_fields": 0,
        "total_fields": len(gold_leaves),
        "expected_null_fields": sum(
            value is None for _, value in gold_leaves
        ),
        "correct_null_fields": 0,
        "unsupported_fills": 0,
        "missing_fields": 0,
        "missing_null_fields": 0,
        "extra_leaves": 0,
        "error": None,
    }

    # Strict JSON parsing
    try:
        prediction = strict_json_loads(raw_output)

    except (ValueError, TypeError) as exc:
        result["error"] = f"Invalid JSON: {exc}"
        return result

    result["json_valid"] = True
    result["prediction"] = prediction

    # Root must be a JSON object.
    if not isinstance(prediction, dict):
        result["error"] = "JSON root must be an object"
        return result

    result["object_valid"] = True

    # JSON Schema validation
    validator = Draft202012Validator(schema)

    validation_error = next(
        validator.iter_errors(prediction),
        None,
    )

    if validation_error is None:
        result["schema_valid"] = True
    else:
        result["error"] = (
            f"Schema validation failed: "
            f"{validation_error.message}"
        )

    # Exact object match
    result["exact_match"] = values_equal(
        target,
        prediction,
    )

    # Field-level comparison
    for path, expected in gold_leaves:
        predicted = get_value(prediction, path)

        if values_equal(expected, predicted):
            result["correct_fields"] += 1

        if predicted is MISSING:
            result["missing_fields"] += 1

        if expected is None:
            if predicted is MISSING:
                result["missing_null_fields"] += 1

            elif predicted is None:
                result["correct_null_fields"] += 1

            else:
                result["unsupported_fills"] += 1

    # Count unexpected leaf paths.
    gold_paths = {path for path, _ in gold_leaves}

    predicted_paths = {
        path for path, _ in iter_leaves(prediction)
    }

    result["extra_leaves"] = len(
        predicted_paths - gold_paths
    )

    return result


# --------------------------------------------------
# 5. Aggregate evaluation metrics
# --------------------------------------------------

def safe_divide(
    numerator: int,
    denominator: int,
) -> float | None:
    """Return None when a metric is undefined."""

    if denominator == 0:
        return None

    return numerator / denominator


def aggregate_metrics(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate dataset-level micro-averaged metrics."""

    n = len(results)

    json_valid = sum(r["json_valid"] for r in results)
    object_valid = sum(r["object_valid"] for r in results)
    schema_valid = sum(r["schema_valid"] for r in results)
    exact_matches = sum(r["exact_match"] for r in results)

    correct_fields = sum(
        r["correct_fields"] for r in results
    )

    total_fields = sum(
        r["total_fields"] for r in results
    )

    expected_nulls = sum(
        r["expected_null_fields"] for r in results
    )

    correct_nulls = sum(
        r["correct_null_fields"] for r in results
    )

    unsupported_fills = sum(
        r["unsupported_fills"] for r in results
    )

    missing_fields = sum(
        r["missing_fields"] for r in results
    )

    missing_nulls = sum(
        r["missing_null_fields"] for r in results
    )

    extra_leaves = sum(
        r["extra_leaves"] for r in results
    )

    invalid_output_nulls = sum(
        r["expected_null_fields"]
        for r in results
        if not r["object_valid"]
    )

    return {
        "n": n,
        "json_validity": safe_divide(json_valid, n),
        "object_validity": safe_divide(object_valid, n),
        "schema_compliance": safe_divide(schema_valid, n),
        "exact_match": safe_divide(exact_matches, n),
        "field_accuracy": safe_divide(
            correct_fields, total_fields
        ),
        "missing_value_accuracy": safe_divide(
            correct_nulls, expected_nulls
        ),
        "unsupported_fill_rate": safe_divide(
            unsupported_fills, expected_nulls
        ),
        "counts": {
            "json_valid": json_valid,
            "object_valid": object_valid,
            "schema_valid": schema_valid,
            "exact_matches": exact_matches,
            "correct_fields": correct_fields,
            "total_fields": total_fields,
            "expected_null_fields": expected_nulls,
            "correct_null_fields": correct_nulls,
            "unsupported_fills": unsupported_fills,
            "missing_fields": missing_fields,
            "missing_null_fields": missing_nulls,
            "invalid_output_null_fields": invalid_output_nulls,
            "extra_leaves": extra_leaves,
            "invalid_json_outputs": n - json_valid,
            "invalid_object_outputs": n - object_valid,
        },
    }
