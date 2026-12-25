import pytest

from jsonschema.exceptions import (
    ValidationError,
    SchemaError,
)

from src.schemas import (
    get_schema,
    validate_schema,
    validate_target,
    TRAIN_DOMAINS,
    OOD_DOMAINS,
)

def test_valid_schema():
    schema = get_schema(
        "purchase_order",
        ["product", "quantity"]
    )

    validate_schema(schema)


@pytest.mark.parametrize(
    "domain",
    TRAIN_DOMAINS + OOD_DOMAINS
)
def test_all_domain_schemas(domain):
    schema = get_schema(domain)

    validate_schema(schema)

def test_valid_target():
    schema = get_schema(
        "purchase_order",
        ["product", "quantity"]
    )

    target = {
        "product": "Laptop",
        "quantity": 3
    }

    validate_target(target, schema)

def test_null_values():
    schema = get_schema(
        "purchase_order",
        ["product", "unit_price"]
    )

    target = {
        "product": "Laptop",
        "unit_price": None
    }

    validate_target(target, schema)

def test_wrong_type():
    schema = get_schema(
        "purchase_order",
        ["quantity"]
    )

    target = {
        "quantity": "three"
    }

    with pytest.raises(ValidationError):
        validate_target(target, schema)


def test_missing_required_field():
    schema = get_schema(
        "purchase_order",
        ["product", "quantity"]
    )

    target = {
        "product": "Laptop"
    }

    with pytest.raises(ValidationError):
        validate_target(target, schema)

def test_extra_field():
    schema = get_schema(
        "purchase_order",
        ["product"]
    )

    target = {
        "product": "Laptop",
        "quantity": 3
    }

    with pytest.raises(ValidationError):
        validate_target(target, schema)

def test_valid_nested_target():
    schema = get_schema(
        "purchase_order",
        ["customer", "items"]
    )

    target = {
        "customer": "John",
        "items": [
            {
                "product": "Laptop",
                "quantity": 3,
                "unit_price": 500
            },
            {
                "product": "Mouse",
                "quantity": 2,
                "unit_price": 20
            }
        ]
    }

    validate_target(target, schema)

def test_invalid_nested_target():
    schema = get_schema(
        "purchase_order",
        ["items"]
    )

    target = {
        "items": [
            {
                "product": "Laptop",
                "quantity": "three",
                "unit_price": 500
            }
        ]
    }

    with pytest.raises(ValidationError):
        validate_target(target, schema)

def test_dynamic_schema():
    schema = get_schema(
        "purchase_order",
        ["quantity", "product"]
    )

    assert list(schema["properties"]) == [
        "quantity",
        "product"
    ]

    assert schema["required"] == [
        "quantity",
        "product"
    ]

    assert schema["additionalProperties"] is False

def test_unknown_domain():
    with pytest.raises(ValueError):
        get_schema("unknown_domain")

def test_unknown_field():
    with pytest.raises(ValueError):
        get_schema(
            "purchase_order",
            ["age"]
        )

def test_duplicate_fields():
    with pytest.raises(ValueError):
        get_schema(
            "purchase_order",
            ["product", "product"]
        )

def test_empty_fields():
    with pytest.raises(ValueError):
        get_schema("purchase_order", [])

def test_schema_independence():
    schema1 = get_schema(
        "purchase_order", ["product"]
    )

    schema1["properties"]["product"]["type"] = "integer"

    schema2 = get_schema(
        "purchase_order", ["product"]
    )

    assert schema2["properties"]["product"]["type"] == [
        "string", "null"
    ]

def test_unsupported_keyword():
    schema = get_schema(
        "purchase_order",
        ["product"]
    )

    schema["properties"]["product"]["pattern"] = "[A-Z]+"

    with pytest.raises(ValueError):
        validate_schema(schema)

def test_invalid_schema_type():
    schema = get_schema(
        "purchase_order",
        ["product"]
    )

    schema["properties"]["product"]["type"] = "invalid_type"

    with pytest.raises(SchemaError):
        validate_schema(schema)

def test_optional_properties_rejected():
    schema = get_schema(
        "purchase_order",
        ["product", "quantity"]
    )

    schema["required"] = ["product"]

    with pytest.raises(ValueError):
        validate_schema(schema)

def test_additional_properties_rejected():
    schema = get_schema(
        "purchase_order",
        ["product"]
    )

    schema["additionalProperties"] = True

    with pytest.raises(ValueError):
        validate_schema(schema)


  