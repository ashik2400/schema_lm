from copy import deepcopy
from typing import Any
import json
from jsonschema import Draft202012Validator

def make_object_schema(
    properties: dict[str, Any]
) -> dict[str, Any]:
    """Build a strict JSON object schema."""

    return {
        "type": "object",
        "properties": deepcopy(properties),
        "required": list(properties.keys()),
        "additionalProperties": False,
    }

def nullable_field(
    field_type: str,
    description: str
) -> dict[str, Any]:
    """Create a field that accepts a value or null."""

    return {
        "type": [field_type, "null"],
        "description": description,
    }


PURCHASE_ORDER_FIELDS = {
    "customer": nullable_field("string", "Person requesting the order"),
    "supplier": nullable_field("string", "Supplier name"),
    "product": nullable_field("string", "Product name in the final order"),
    "quantity": nullable_field("integer", "Final approved number of units"),
    "unit_price": nullable_field("number", "Price per unit, not total price"),
    "currency": nullable_field("string", "Currency code such as INR or USD"),
    "department": nullable_field("string", "Department requesting the order"),
    "delivery_date": nullable_field("string", "Delivery date as stated"),
    "shipping_city": nullable_field("string", "Destination city"),
}


CUSTOMER_SUPPORT_FIELDS = {
    "customer_id": nullable_field("string", "Customer identifier, preserve leading zeros"),
    "issue": nullable_field("string", "Reported problem"),
    "duration": nullable_field("string", "Duration of the problem as stated"),
    "product": nullable_field("string", "Affected product or service"),

    "troubleshooting": {
        "type": ["array", "null"],
        "items": {"type": "string"},
        "description": "Troubleshooting steps already performed",
    },

    "resolution_status": {
        "type": ["string", "null"],
        "enum": ["resolved", "unresolved", "pending", None],
        "description": "Resolution status explicitly stated in the text",
    },
}

JOB_POSTING_FIELDS = {
    "role": nullable_field("string", "Job title"),
    "company": nullable_field("string", "Hiring company"),
    "location": nullable_field("string", "Job location"),
    "experience_years": nullable_field("number", "Minimum required years of experience"),
    "salary_min": nullable_field("number", "Minimum stated salary"),
    "salary_max": nullable_field("number", "Maximum stated salary"),
    "currency": nullable_field("string", "Salary currency code"),
    "remote": nullable_field("boolean", "Whether remote work is explicitly allowed"),

    "skills": {
        "type": ["array", "null"],
        "items": {"type": "string"},
        "description": "Required technical skills in text order",
    },
}

TRAVEL_BOOKING_FIELDS = {
    "traveler": nullable_field("string", "Traveler name"),
    "destination": nullable_field("string", "Travel destination"),
    "departure_date": nullable_field("string", "Departure date as stated"),
    "return_date": nullable_field("string", "Return date as stated"),
    "passenger_count": nullable_field("integer", "Number of passengers"),
    "class": nullable_field("string", "Travel class"),
    "budget": nullable_field("number", "Maximum stated travel budget"),
    "currency": nullable_field("string", "Budget currency code"),
}

BUSINESS_MEETING_FIELDS = {
    "date": nullable_field("string", "Meeting date as stated"),
    "topic": nullable_field("string", "Main meeting topic"),
    "assignee": nullable_field("string", "Person assigned the stated task"),
    "deadline": nullable_field("string", "Task deadline as stated"),

    "participants": {
        "type": ["array", "null"],
        "items": {"type": "string"},
        "description": "Meeting participants in text order",
    },

    "decisions": {
        "type": ["array", "null"],
        "items": {"type": "string"},
        "description": "Decisions explicitly made during the meeting",
    },
}

EVENT_REGISTRATION_FIELDS = {
    "event_name": nullable_field("string", "Name of the event"),
    "attendee": nullable_field("string", "Attendee name"),
    "ticket_type": nullable_field("string", "Type of ticket requested"),
    "seats": nullable_field("integer", "Number of seats requested"),
    "dietary_requirement": nullable_field("string", "Stated dietary requirement"),
    "payment_status": nullable_field("string", "Explicitly stated payment status"),
    "venue": nullable_field("string", "Event venue"),
}

PURCHASE_ORDER_FIELDS["items"] = {
    "type": ["array", "null"],
    "description": "Ordered items in the order they appear in the text",
    "items": make_object_schema({
        "product": nullable_field("string", "Product name"),
        "quantity": nullable_field("integer", "Number of units"),
        "unit_price": nullable_field("number", "Price per unit"),
    }),
}

BUSINESS_MEETING_FIELDS["action_items"] = {
    "type": ["array", "null"],
    "description": "Assigned tasks in the order they appear in the text",
    "items": make_object_schema({
        "task": nullable_field("string", "Task to be completed"),
        "assignee": nullable_field("string", "Person responsible for the task"),
        "deadline": nullable_field("string", "Deadline as stated"),
    }),
}

DOMAIN_FIELDS = {
    "purchase_order": PURCHASE_ORDER_FIELDS,
    "customer_support": CUSTOMER_SUPPORT_FIELDS,
    "job_posting": JOB_POSTING_FIELDS,
    "travel_booking": TRAVEL_BOOKING_FIELDS,
    "business_meeting": BUSINESS_MEETING_FIELDS,
    "event_registration": EVENT_REGISTRATION_FIELDS,
}

TRAIN_DOMAINS = (
    "purchase_order",
    "customer_support",
    "job_posting",
    "travel_booking",
    "business_meeting",
)

OOD_DOMAINS = ("event_registration",)

def get_schema(
    domain: str,
    fields: list[str] | None = None,
) -> dict[str, Any]:
    """Return a schema for a domain and selected fields."""

    if domain not in DOMAIN_FIELDS:
        raise ValueError(f"Unknown domain: {domain}")

    available_fields = DOMAIN_FIELDS[domain]

    if fields is None:
        fields = list(available_fields.keys())

    if not fields:
        raise ValueError("At least one field is required")

    if len(fields) != len(set(fields)):
        raise ValueError("Duplicate fields are not allowed")

    unknown_fields = set(fields) - set(available_fields)

    if unknown_fields:
        raise ValueError(
            f"Unknown fields: {sorted(unknown_fields)}"
        )

    selected_properties = {
        field: available_fields[field]
        for field in fields
    }

    return make_object_schema(selected_properties)

SUPPORTED_KEYWORDS = {
    "$schema",
    "type",
    "properties",
    "required",
    "additionalProperties",
    "description",
    "items",
    "enum",
}

SUPPORTED_TYPES = {
    "object",
    "array",
    "string",
    "integer",
    "number",
    "boolean",
    "null",
}

MAX_SCHEMA_DEPTH = 5
MAX_OBJECT_FIELDS = 20
MAX_SCHEMA_SIZE = 12000

def _check_supported_subset(
    schema: dict[str, Any],
    depth: int = 0,
) -> None:
    """Recursively check supported JSON Schema features."""

    if not isinstance(schema, dict):
        raise ValueError("Schema nodes must be objects")

    if depth > MAX_SCHEMA_DEPTH:
        raise ValueError("Schema nesting is too deep")

    unsupported = set(schema) - SUPPORTED_KEYWORDS

    if unsupported:
        raise ValueError(
            f"Unsupported keywords: {sorted(unsupported)}"
        )

    schema_type = schema.get("type")

    types = (
        [schema_type]
        if isinstance(schema_type, str)
        else schema_type
    )

    if not types or not set(types).issubset(SUPPORTED_TYPES):
        raise ValueError("Missing or unsupported schema type")

    non_null_types = set(types) - {"null"}

    if len(non_null_types) > 1:
        raise ValueError("Only one non-null type is supported")

    if "object" in types:
        properties = schema.get("properties")

        if not isinstance(properties, dict) or not properties:
            raise ValueError("Object must define properties")

        if len(properties) > MAX_OBJECT_FIELDS:
            raise ValueError("Too many object properties")

        required = schema.get("required", [])

        if set(required) != set(properties):
            raise ValueError("All properties must be required")

        if schema.get("additionalProperties") is not False:
            raise ValueError("additionalProperties must be false")

        for child_schema in properties.values():
            _check_supported_subset(
                child_schema, depth + 1
            )

    elif any(
        key in schema
        for key in (
            "properties",
            "required",
            "additionalProperties"
        )
    ):
        raise ValueError("Object keywords require an object type")

    if "array" in types:
        if "items" not in schema:
            raise ValueError("Array must define items")

        _check_supported_subset(
            schema["items"], depth + 1
        )

    elif "items" in schema:
        raise ValueError("items requires an array type")

def validate_schema(
    schema: dict[str, Any]
) -> None:
    """Validate JSON Schema syntax and supported features."""

    if not isinstance(schema, dict):
        raise ValueError("Schema must be a dictionary")

    if len(json.dumps(schema, allow_nan=False)) > MAX_SCHEMA_SIZE:
        raise ValueError("Schema is too large")

    if schema.get("type") != "object":
        raise ValueError("Root schema must be an object")

    dialect = schema.get("$schema")

    if dialect not in (
        None,
        "https://json-schema.org/draft/2020-12/schema",
    ):
        raise ValueError("Only Draft 2020-12 is supported")

    Draft202012Validator.check_schema(schema)

    _check_supported_subset(schema)


def validate_target(
    target: dict[str, Any],
    schema: dict[str, Any],
) -> None:
    """Validate an extraction target against its schema."""

    validate_schema(schema)

    if not isinstance(target, dict):
        raise ValueError("Target must be a JSON object")

    json.dumps(target, allow_nan=False)

    validator = Draft202012Validator(schema)

    validator.validate(target)