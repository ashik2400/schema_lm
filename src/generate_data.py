import argparse
import json
import random
import hashlib

from collections import Counter

from datetime import date, timedelta
from pathlib import Path
from typing import Any

from faker import Faker

from src.config import ProjectConfig, load_config
from src.schemas import (
    DOMAIN_FIELDS,
    TRAIN_DOMAINS,
    OOD_DOMAINS,
    get_schema,
    validate_target,
)


GENERATOR_VERSION = "1.0.0"

DEFAULT_SEED = 42

SPLIT_COUNTS = {
    "train": 4000,
    "validation": 200,
    "test": 200,
    "ood_test": 100,
}

SMOKE_SPLIT_COUNTS = {
    "train": 50,
    "validation": 10,
    "test": 10,
    "ood_test": 10,
}

DIFFICULTY_WEIGHTS = {
    "simple": 0.35,
    "missing_fields": 0.25,
    "distractors": 0.20,
    "nested": 0.10,
    "multiple_entities": 0.10,
}

SCHEMA_VARIANTS = {
    "purchase_order": {
        "identity": [
            "customer",
            "supplier",
            "product",
        ],
        "financial": [
            "product",
            "quantity",
            "unit_price",
            "currency",
        ],
        "logistics": [
            "department",
            "delivery_date",
            "shipping_city",
        ],
        "heldout": [
            "supplier",
            "quantity",
            "shipping_city",
        ],
    },

    "customer_support": {
        "identity": [
            "customer_id",
            "product",
        ],
        "problem": [
            "issue",
            "duration",
            "product",
        ],
        "resolution": [
            "troubleshooting",
            "resolution_status",
        ],
        "heldout": [
            "customer_id",
            "duration",
            "resolution_status",
        ],
    },

    "job_posting": {
        "identity": [
            "role",
            "company",
            "location",
        ],
        "compensation": [
            "salary_min",
            "salary_max",
            "currency",
        ],
        "requirements": [
            "role",
            "experience_years",
            "skills",
            "remote",
        ],
        "heldout": [
            "company",
            "salary_max",
            "remote",
        ],
    },

    "travel_booking": {
        "identity": [
            "traveler",
            "destination",
        ],
        "schedule": [
            "destination",
            "departure_date",
            "return_date",
        ],
        "financial": [
            "passenger_count",
            "class",
            "budget",
            "currency",
        ],
        "heldout": [
            "traveler",
            "return_date",
            "budget",
        ],
    },

    "business_meeting": {
        "identity": [
            "date",
            "topic",
        ],
        "discussion": [
            "participants",
            "decisions",
        ],
        "tasks": [
            "topic",
            "action_items",
        ],
        "heldout": [
            "date",
            "participants",
            "action_items",
        ],
    },

    "event_registration": {
        "identity": [
            "event_name",
            "attendee",
        ],
        "booking": [
            "ticket_type",
            "seats",
            "payment_status",
        ],
        "logistics": [
            "event_name",
            "venue",
            "dietary_requirement",
        ],
        "heldout": [
            "attendee",
            "seats",
            "venue",
        ],
    },
}

SPLIT_TEMPLATE_FAMILIES = {
    "train": (
        "narrative_v1",
        "narrative_v2",
    ),
    "validation": (
        "structured_note_v1",
    ),
    "test": (
        "email_v1",
    ),
    "ood_test": (
        "registration_form_v1",
    ),
}


DOMAIN_DIFFICULTIES = {
    "purchase_order": (
        "simple",
        "missing_fields",
        "distractors",
        "nested",
        "multiple_entities",
    ),
    "customer_support": (
        "simple",
        "missing_fields",
        "distractors",
        "multiple_entities",
    ),
    "job_posting": (
        "simple",
        "missing_fields",
        "distractors",
        "multiple_entities",
    ),
    "travel_booking": (
        "simple",
        "missing_fields",
        "distractors",
        "multiple_entities",
    ),
    "business_meeting": (
        "simple",
        "missing_fields",
        "distractors",
        "nested",
        "multiple_entities",
    ),
    "event_registration": (
        "simple",
        "missing_fields",
        "distractors",
        "multiple_entities",
    ),
}

TRAIN_DIFFICULTY_COUNTS = {
    "purchase_order": {
        "simple": 210,
        "missing_fields": 160,
        "distractors": 150,
        "nested": 200,
        "multiple_entities": 80,
    },
    "customer_support": {
        "simple": 320,
        "missing_fields": 220,
        "distractors": 180,
        "multiple_entities": 80,
    },
    "job_posting": {
        "simple": 330,
        "missing_fields": 220,
        "distractors": 170,
        "multiple_entities": 80,
    },
    "travel_booking": {
        "simple": 330,
        "missing_fields": 220,
        "distractors": 170,
        "multiple_entities": 80,
    },
    "business_meeting": {
        "simple": 210,
        "missing_fields": 180,
        "distractors": 130,
        "nested": 200,
        "multiple_entities": 80,
    },
}


class SyntheticDataGenerator:
    """Generate reproducible schema-guided extraction data."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = seed
        self._active_template = None
        self.rng = random.Random(seed)

        self.fake = Faker("en_US")
        self.fake.seed_instance(seed)

        self.record_count = 0 

       
    def _random_date(self) -> str:
        """Generate a date within a fixed range."""

        generated_date = self.fake.date_between(
            start_date=date(2025, 1, 1),
            end_date=date(2027, 12, 31),
        )

        return generated_date.isoformat()  

    def _generate_id(self, domain: str) -> str:
        """Generate a unique record ID within this generator."""

        self.record_count += 1

        return f"{domain}-{self.record_count:06d}"    


    def _purchase_order_values(self) -> dict[str, Any]:
        """Generate structured purchase order facts."""

        product = self.rng.choice([
            "laptops",
            "monitors",
            "keyboards",
            "printers",
            "office chairs",
            "routers",
            "external hard drives",
            "webcams",
        ])

        return {
            "customer": self.fake.name(),
            "supplier": self.fake.company(),
            "product": product,
            "quantity": self.rng.randint(1, 50),
            "unit_price": self.rng.randint(500, 50000),
            "currency": "INR",
            "department": self.rng.choice([
                "IT",
                "Finance",
                "HR",
                "Marketing",
                "Operations",
            ]),
            "delivery_date": self._random_date(),
            "shipping_city": self.fake.city(),
            "items": None,
        }

    def _render_purchase_order(
        self,
        values: dict[str, Any],
    ) -> str:
        """Render purchase order facts, omitting missing values."""

        sentences = [
            f"{values['customer']} requested an order of "
            f"{values['quantity']} {values['product']} "
            f"from {values['supplier']}."
        ]

        if (
            values["unit_price"] is not None
            and values["currency"] is not None
        ):
            sentences.append(
                f"The price per unit is "
                f"{values['currency']} "
                f"{values['unit_price']}."
            )

        if values["department"] is not None:
            sentences.append(
                f"The order is for the "
                f"{values['department']} department."
            )

        if values["delivery_date"] is not None:
            sentences.append(
                f"Delivery is requested by "
                f"{values['delivery_date']}."
            )

        if values["shipping_city"] is not None:
            sentences.append(
                f"The shipping destination is "
                f"{values['shipping_city']}."
            )

        return " ".join(sentences)

    
    def generate_purchase_order(
        self,
        difficulty: str = "simple",
    ) -> dict[str, Any]:
        """Generate a purchase order record."""
        if difficulty == "nested":
            return self._generate_nested_purchase_order()
        values = self._purchase_order_values()

        if difficulty == "missing_fields":

            values = self._apply_missing_fields(
                values=values,
                removable_groups=[
                    ("unit_price", "currency"),
                    ("department",),
                    ("delivery_date",),
                    ("shipping_city",),
                ],
            )

        elif difficulty not in (
            "simple", "distractors"
        ):
            raise ValueError(
                f"Unsupported difficulty: {difficulty}"
            )

        text = self._render_purchase_order(values)

        fields = [
            "customer",
            "supplier",
            "product",
            "quantity",
            "unit_price",
            "currency",
            "department",
            "delivery_date",
            "shipping_city",
        ]

        return self._build_record(
            domain="purchase_order",
            values=values,
            text=text,
            fields=fields,
            difficulty=difficulty,
            template_family="purchase_order_request_v1",
            schema_family="purchase_order_flat_v1",
        )

    def _customer_support_values(self) -> dict[str, Any]:
        """Generate structured customer support facts."""

        scenarios = [
            {
                "product": "Broadband connection",
                "issue": "Internet connection down",
                "troubleshooting": [
                    "restarted the router",
                    "checked the network cables",
                    "reset network settings",
                ],
            },
            {
                "product": "Laptop",
                "issue": "Laptop overheating",
                "troubleshooting": [
                    "cleaned the air vents",
                    "closed background applications",
                    "restarted the laptop",
                ],
            },
            {
                "product": "Mobile application",
                "issue": "Application keeps crashing",
                "troubleshooting": [
                    "cleared the application cache",
                    "reinstalled the application",
                    "updated the application",
                ],
            },
            {
                "product": "Printer",
                "issue": "Printer not responding",
                "troubleshooting": [
                    "restarted the printer",
                    "checked the USB connection",
                    "reinstalled the printer driver",
                ],
            },
            {
                "product": "Email service",
                "issue": "Unable to send emails",
                "troubleshooting": [
                    "checked internet connectivity",
                    "verified account settings",
                    "signed out and signed back in",
                ],
            },
        ]

        scenario = self.rng.choice(scenarios)

        steps = self.rng.sample(
            scenario["troubleshooting"],
            k=self.rng.randint(
                1, len(scenario["troubleshooting"])
            ),
        )

        return {
            "customer_id": f"{self.rng.randint(0, 999999):06d}",
            "issue": scenario["issue"],
            "duration": self.rng.choice([
                "2 hours",
                "5 hours",
                "1 day",
                "2 days",
                "3 days",
                "1 week",
            ]),
            "product": scenario["product"],
            "troubleshooting": steps,
            "resolution_status": self.rng.choice([
                "resolved",
                "unresolved",
                "pending",
            ]),
        }

    def _render_customer_support(
        self,
        values: dict[str, Any],
    ) -> str:
        """Render support ticket facts, omitting missing values."""

        sentences = [
            f"Customer ID: {values['customer_id']}. "
            f"I am experiencing an issue with my "
            f"{values['product']}. "
            f"The reported problem is: {values['issue']}."
        ]

        if values["duration"] is not None:
            sentences.append(
                f"This issue has been present for "
                f"{values['duration']}."
            )

        if values["troubleshooting"] is not None:
            troubleshooting = "; ".join(
                values["troubleshooting"]
            )

            sentences.append(
                f"I have already performed the following "
                f"steps: {troubleshooting}."
            )

        if values["resolution_status"] is not None:
            sentences.append(
                f"The current resolution status is "
                f"{values['resolution_status']}."
            )

        return " ".join(sentences)
    def _build_record(
        self,
        domain: str,
        values: dict[str, Any],
        text: str,
        fields: list[str],
        difficulty: str,
        template_family: str,
        schema_family: str,
    ) -> dict[str, Any]:

        schema = get_schema(domain, fields)

        target = {
            field: values[field]
            for field in fields
        }

        if self._active_template is not None:

            text = self._render_template(
                domain=domain,
                values=target,
                template_family=self._active_template,
                original_text=text,
            )

            template_family = (
                f"{domain}_{self._active_template}"
            )

        if difficulty == "distractors":

            text = self._add_distractors(
                domain=domain,
                values=values,
                text=text,
            )

        validate_target(target, schema)

        record_id = self._generate_id(domain)

        return {
            "id": record_id,
            "domain": domain,
            "difficulty": difficulty,
            "template_family": template_family,
            "schema_family": schema_family,
            "source_group_id": record_id,
            "text": text,
            "schema": schema,
            "target": target,
            "seed": self.seed,
            "generator_version": GENERATOR_VERSION,
        }
    def generate_customer_support(
        self,
        difficulty: str = "simple",
    ) -> dict[str, Any]:
        """Generate a customer support record."""

        values = self._customer_support_values()

        if difficulty == "missing_fields":
            values = self._apply_missing_fields(
                values=values,
                removable_groups=[
                    ("duration",),
                    ("troubleshooting",),
                    ("resolution_status",),
                ],
            )

        elif difficulty not in (
            "simple", "distractors"
        ):
            raise ValueError(
                f"Unsupported difficulty: {difficulty}"
            )

        text = self._render_customer_support(values)

        fields = list(
            DOMAIN_FIELDS["customer_support"].keys()
        )

        return self._build_record(
            domain="customer_support",
            values=values,
            text=text,
            fields=fields,
            difficulty=difficulty,
            template_family="customer_support_ticket_v1",
            schema_family="customer_support_full_v1",
        )

    def _job_posting_values(self) -> dict[str, Any]:
        """Generate structured job posting facts."""

        roles = {
            "AI Engineer": [
                "Python", "PyTorch", "Hugging Face",
                "Machine Learning", "LangChain",
            ],
            "Data Scientist": [
                "Python", "Pandas", "NumPy",
                "Statistics", "Scikit-learn",
            ],
            "Backend Developer": [
                "Python", "FastAPI", "PostgreSQL",
                "Docker", "Redis",
            ],
            "Data Engineer": [
                "Python", "SQL", "Apache Spark",
                "Kafka", "Airflow",
            ],
            "Frontend Developer": [
                "JavaScript", "React", "HTML",
                "CSS", "TypeScript",
            ],
            "DevOps Engineer": [
                "Docker", "Kubernetes", "Linux",
                "Terraform", "Jenkins",
            ],
        }

        role = self.rng.choice(list(roles.keys()))

        skills = self.rng.sample(
            roles[role],
            k=self.rng.randint(2, len(roles[role])),
        )

        experience = self.rng.choice([
            0, 0.5, 1, 2, 3, 4, 5,
        ])

        salary_min = self.rng.randint(4, 15) * 100000

        salary_max = salary_min + (
            self.rng.randint(2, 8) * 100000
        )

        return {
            "role": role,
            "company": self.fake.company(),
            "location": self.rng.choice([
                "Bangalore",
                "Kochi",
                "Chennai",
                "Hyderabad",
                "Mumbai",
                "Pune",
            ]),
            "experience_years": experience,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "currency": "INR",
            "remote": self.rng.choice([True, False]),
            "skills": skills,
        }

    def _render_job_posting(
        self,
        values: dict[str, Any],
    ) -> str:
        """Render job posting facts, omitting missing values."""

        sentences = [
            f"{values['company']} is hiring for the role of "
            f"{values['role']} based in "
            f"{values['location']}."
        ]

        if values["experience_years"] is not None:
            sentences.append(
                f"Candidates must have at least "
                f"{values['experience_years']} "
                f"years of experience."
            )

        if values["skills"] is not None:
            skills = ", ".join(values["skills"])

            sentences.append(
                f"Required technical skills include {skills}."
            )

        if (
            values["salary_min"] is not None
            and values["salary_max"] is not None
            and values["currency"] is not None
        ):
            sentences.append(
                f"The annual salary ranges from "
                f"{values['currency']} {values['salary_min']} "
                f"to {values['currency']} {values['salary_max']}."
            )

        if values["remote"] is not None:

            remote_text = (
                "Remote work is allowed."
                if values["remote"]
                else "Remote work is not allowed."
            )

            sentences.append(remote_text)

        return " ".join(sentences)

    
    def _travel_booking_values(self) -> dict[str, Any]:
        """Generate structured travel booking facts."""

        departure = date.fromisoformat(
            self._random_date()
        )

        trip_duration = self.rng.randint(2, 21)

        return_date = departure + timedelta(
            days=trip_duration
        )

        passenger_count = self.rng.randint(1, 5)

        travel_class = self.rng.choice([
            "Economy",
            "Premium Economy",
            "Business",
            "First Class",
        ])

        budget_ranges = {
            "Economy": (20000, 50000),
            "Premium Economy": (40000, 80000),
            "Business": (80000, 150000),
            "First Class": (150000, 300000),
        }

        min_budget, max_budget = budget_ranges[
            travel_class
        ]

        budget_per_passenger = self.rng.randint(
            min_budget, max_budget
        )

        total_budget = (
            budget_per_passenger * passenger_count
        )

        return {
            "traveler": self.fake.name(),
            "destination": self.rng.choice([
                "Dubai",
                "Singapore",
                "London",
                "Paris",
                "Tokyo",
                "Bangkok",
                "Sydney",
                "Rome",
            ]),
            "departure_date": departure.isoformat(),
            "return_date": return_date.isoformat(),
            "passenger_count": passenger_count,
            "class": travel_class,
            "budget": total_budget,
            "currency": "INR",
        }
    def _render_travel_booking(
        self,
        values: dict[str, Any],
    ) -> str:
        """Render travel facts, omitting missing values."""

        sentences = [
            f"{values['traveler']} would like to book "
            f"a trip to {values['destination']}."
        ]

        if values["departure_date"] is not None:
            sentences.append(
                f"The departure date is "
                f"{values['departure_date']}."
            )

        if values["return_date"] is not None:
            sentences.append(
                f"The return date is "
                f"{values['return_date']}."
            )

        if values["passenger_count"] is not None:
            sentences.append(
                f"The booking is for "
                f"{values['passenger_count']} passenger(s)."
            )

        if values["class"] is not None:
            sentences.append(
                f"The requested travel class is "
                f"{values['class']}."
            )

        if (
            values["budget"] is not None
            and values["currency"] is not None
        ):
            sentences.append(
                f"The maximum total travel budget is "
                f"{values['currency']} {values['budget']}."
            )

        return " ".join(sentences)

    def generate_travel_booking(
        self,
        difficulty: str = "simple",
    ) -> dict[str, Any]:
        """Generate a travel booking record."""

        values = self._travel_booking_values()

        if difficulty == "missing_fields":
            values = self._apply_missing_fields(
                values=values,
                removable_groups=[
                    ("departure_date",),
                    ("return_date",),
                    ("passenger_count",),
                    ("class",),
                    ("budget", "currency"),
                ],
            )

        elif difficulty not in (
            "simple", "distractors"
        ):
            raise ValueError(
                f"Unsupported difficulty: {difficulty}"
            )

        text = self._render_travel_booking(values)

        fields = list(
            DOMAIN_FIELDS["travel_booking"].keys()
        )

        return self._build_record(
            domain="travel_booking",
            values=values,
            text=text,
            fields=fields,
            difficulty=difficulty,
            template_family="travel_booking_request_v1",
            schema_family="travel_booking_full_v1",
        )
    def generate_job_posting(
        self,
        difficulty: str = "simple",
    ) -> dict[str, Any]:
        """Generate a job posting record."""

        values = self._job_posting_values()

        if difficulty == "missing_fields":
            values = self._apply_missing_fields(
                values=values,
                removable_groups=[
                    ("experience_years",),
                    ("salary_min", "salary_max", "currency"),
                    ("remote",),
                    ("skills",),
                ],
            )

        elif difficulty not in (
            "simple", "distractors"
        ):
            raise ValueError(
                f"Unsupported difficulty: {difficulty}"
            )

        text = self._render_job_posting(values)

        fields = list(
            DOMAIN_FIELDS["job_posting"].keys()
        )

        return self._build_record(
            domain="job_posting",
            values=values,
            text=text,
            fields=fields,
            difficulty=difficulty,
            template_family="job_posting_listing_v1",
            schema_family="job_posting_full_v1",
        )
    
    def _business_meeting_values(self) -> dict[str, Any]:
        """Generate structured business meeting facts."""

        scenarios = {
            "Product launch": {
                "decisions": [
                    "Approved the product launch plan",
                    "Finalized the marketing strategy",
                    "Confirmed the launch budget",
                ],
                "tasks": [
                    "Prepare the launch presentation",
                    "Create marketing materials",
                    "Finalize the product documentation",
                    "Coordinate the launch event",
                ],
            },
            "Software development": {
                "decisions": [
                    "Approved the sprint plan",
                    "Prioritized critical bug fixes",
                    "Confirmed the release schedule",
                ],
                "tasks": [
                    "Implement the authentication module",
                    "Complete API documentation",
                    "Fix reported software bugs",
                    "Prepare integration tests",
                ],
            },
            "Budget planning": {
                "decisions": [
                    "Approved the departmental budget",
                    "Reduced unnecessary expenses",
                    "Allocated funds for new equipment",
                ],
                "tasks": [
                    "Prepare the financial report",
                    "Review departmental expenses",
                    "Collect supplier quotations",
                    "Update the budget spreadsheet",
                ],
            },
            "Recruitment planning": {
                "decisions": [
                    "Approved new hiring requirements",
                    "Finalized the interview process",
                    "Confirmed the recruitment timeline",
                ],
                "tasks": [
                    "Publish job advertisements",
                    "Shortlist suitable candidates",
                    "Schedule technical interviews",
                    "Prepare interview questions",
                ],
            },
        }

        topic = self.rng.choice(list(scenarios.keys()))
        scenario = scenarios[topic]

        meeting_date = date.fromisoformat(
            self._random_date()
        )

        participants = [
            self.fake.unique.name()
            for _ in range(self.rng.randint(3, 6))
        ]

        decisions = self.rng.sample(
            scenario["decisions"],
            k=self.rng.randint(
                1, len(scenario["decisions"])
            ),
        )

        tasks = self.rng.sample(
            scenario["tasks"],
            k=self.rng.randint(2, 4),
        )

        action_items = []

        for task in tasks:
            deadline = meeting_date + timedelta(
                days=self.rng.randint(1, 30)
            )

            action_items.append({
                "task": task,
                "assignee": self.rng.choice(participants),
                "deadline": deadline.isoformat(),
            })

        return {
            "date": meeting_date.isoformat(),
            "topic": topic,
            "participants": participants,
            "decisions": decisions,
            "assignee": None,
            "deadline": None,
            "action_items": action_items,
        }

    def _render_business_meeting(
        self,
        values: dict[str, Any],
    ) -> str:
        """Render meeting facts, omitting missing values."""

        sentences = [
            f"A meeting regarding {values['topic']} "
            f"was held on {values['date']}."
        ]

        if values["participants"] is not None:
            participants = ", ".join(
                values["participants"]
            )

            sentences.append(
                f"The participants were {participants}."
            )

        if values["decisions"] is not None:
            decisions = "; ".join(
                values["decisions"]
            )

            sentences.append(
                f"The following decisions were made: "
                f"{decisions}."
            )

        if values["action_items"] is not None:

            sentences.append(
                "The assigned action items are as follows."
            )

            for item in values["action_items"]:
                sentences.append(
                    f"{item['assignee']} was assigned to "
                    f"{item['task']} with a deadline of "
                    f"{item['deadline']}."
                )

        return " ".join(sentences)

    def generate_business_meeting(
        self,
        difficulty: str = "nested",
    ) -> dict[str, Any]:
        """Generate a business meeting record."""

        values = self._business_meeting_values()
        if difficulty == "simple":

            values["action_items"] = None

            text = self._render_business_meeting(
                values
            )

            return self._build_record(
                domain="business_meeting",
                values=values,
                text=text,
                fields=[
                    "date",
                    "topic",
                    "participants",
                    "decisions",
                ],
                difficulty="simple",
                template_family=(
                    "business_meeting_flat_v1"
                ),
                schema_family=(
                    "business_meeting_flat_v1"
                ),
            )

        if difficulty == "missing_fields":
            values = self._apply_missing_fields(
                values=values,
                removable_groups=[
                    ("participants", "action_items"),
                    ("decisions",),
                    ("action_items",),
                ],
                max_missing_groups=1,
            )

        elif difficulty not in (
            "nested", "distractors"
        ):
            raise ValueError(
                f"Unsupported difficulty: {difficulty}"
            )

        text = self._render_business_meeting(values)

        fields = [
            "date",
            "topic",
            "participants",
            "decisions",
            "action_items",
        ]

        return self._build_record(
            domain="business_meeting",
            values=values,
            text=text,
            fields=fields,
            difficulty=difficulty,
            template_family="business_meeting_minutes_v1",
            schema_family="business_meeting_nested_v1",
        )
    
    def _event_registration_values(self) -> dict[str, Any]:
        """Generate structured event registration facts."""

        events = {
            "AI Developers Summit": [
                "Technology Convention Centre",
                "Innovation Hub",
            ],
            "International Data Science Conference": [
                "Grand Convention Centre",
                "City Exhibition Hall",
            ],
            "Startup Networking Meetup": [
                "Business Innovation Centre",
                "Startup Hub",
            ],
            "Cybersecurity Workshop": [
                "Digital Learning Centre",
                "Technology Park",
            ],
            "Cloud Computing Expo": [
                "International Exhibition Centre",
                "Tech Convention Hall",
            ],
            "Annual Business Leadership Forum": [
                "Grand Conference Hall",
                "Business Convention Centre",
            ],
        }

        event_name = self.rng.choice(
            list(events.keys())
        )

        venue = self.rng.choice(
            events[event_name]
        )

        return {
            "event_name": event_name,
            "attendee": self.fake.name(),
            "ticket_type": self.rng.choice([
                "Standard",
                "VIP",
                "Premium",
                "Student",
                "Early Bird",
            ]),
            "seats": self.rng.randint(1, 6),
            "dietary_requirement": self.rng.choice([
                "Vegetarian",
                "Vegan",
                "Gluten-free",
                "Halal",
                "No dietary restrictions",
            ]),
            "payment_status": self.rng.choice([
                "paid",
                "pending",
                "unpaid",
            ]),
            "venue": venue,
        }
    def _render_event_registration(
        self,
        values: dict[str, Any],
    ) -> str:
        """Render event facts, omitting missing values."""

        sentences = [
            f"{values['attendee']} would like to register "
            f"for the {values['event_name']}."
        ]

        if values["venue"] is not None:
            sentences.append(
                f"The event will take place at "
                f"{values['venue']}."
            )

        if values["seats"] is not None:
            sentences.append(
                f"The attendee requested "
                f"{values['seats']} seat(s)."
            )

        if values["ticket_type"] is not None:
            sentences.append(
                f"The requested ticket type is "
                f"{values['ticket_type']}."
            )

        if values["dietary_requirement"] is not None:
            sentences.append(
                f"The stated dietary requirement is: "
                f"{values['dietary_requirement']}."
            )

        if values["payment_status"] is not None:
            sentences.append(
                f"The current payment status is "
                f"{values['payment_status']}."
            )

        return " ".join(sentences)
    
    def generate_event_registration(
        self,
        difficulty: str = "simple",
    ) -> dict[str, Any]:
        """Generate an event registration record."""

        values = self._event_registration_values()

        if difficulty == "missing_fields":
            values = self._apply_missing_fields(
                values=values,
                removable_groups=[
                    ("venue",),
                    ("seats",),
                    ("ticket_type",),
                    ("dietary_requirement",),
                    ("payment_status",),
                ],
            )

        elif difficulty not in (
            "simple", "distractors"
        ):
            raise ValueError(
                f"Unsupported difficulty: {difficulty}"
            )

        text = self._render_event_registration(values)

        fields = list(
            DOMAIN_FIELDS["event_registration"].keys()
        )

        return self._build_record(
            domain="event_registration",
            values=values,
            text=text,
            fields=fields,
            difficulty=difficulty,
            template_family="event_registration_request_v1",
            schema_family="event_registration_full_v1",
        )

    def generate(
        self,
        domain: str,
        difficulty: str | None = None,
        schema_variant: str = "default",
    ) -> dict[str, Any]:
        """Generate a record with a requested schema."""

        generators = {
            "purchase_order": self.generate_purchase_order,
            "customer_support": self.generate_customer_support,
            "job_posting": self.generate_job_posting,
            "travel_booking": self.generate_travel_booking,
            "business_meeting": self.generate_business_meeting,
            "event_registration": self.generate_event_registration,
        }

        if domain not in generators:
            raise ValueError(
                f"Unknown domain: {domain}. "
                f"Available domains: {list(generators.keys())}"
            )

        if difficulty == "multiple_entities":

            record = self._generate_multiple_entities(
                domain
            )

        else:

            generator = generators[domain]

            if difficulty is None:
                record = generator()
            else:
                record = generator(
                    difficulty=difficulty
                )

        return self._apply_schema_variant(
            record=record,
            variant=schema_variant,
        )

    def generate_batch(
        self,
        domain: str,
        count: int,
        difficulty: str | None = None,
        schema_variant: str = "default",
    ) -> list[dict[str, Any]]:
        """Generate multiple records."""

        if count <= 0:
            raise ValueError(
                "Count must be greater than zero."
            )

        return [
            self.generate(
                domain=domain,
                difficulty=difficulty,
                schema_variant=schema_variant,
            )
            for _ in range(count)
        ]
    
    def _apply_missing_fields(
        self,
        values: dict[str, Any],
        removable_groups: list[tuple[str, ...]],
        max_missing_groups: int = 3,
    ) -> dict[str, Any]:
        """Replace selected groups of fields with None."""

        modified = values.copy()

        candidates = [
            group
            for group in removable_groups
            if any(
                modified[field] is not None
                for field in group
            )
        ]

        if not candidates:
            return modified

        missing_count = self.rng.randint(
            1,
            min(max_missing_groups, len(candidates)),
        )

        selected_groups = self.rng.sample(
            candidates,
            k=missing_count,
        )

        for group in selected_groups:
            for field in group:
                modified[field] = None

        return modified
    
    def _add_distractors(
        self,
        domain: str,
        values: dict[str, Any],
        text: str,
    ) -> str:
        """Add outdated and unrelated information."""

        if domain == "purchase_order":

            old_quantity = (
                values["quantity"]
                + self.rng.randint(1, 20)
            )

            return (
                f"An initial draft listed "
                f"{old_quantity} units, but that "
                f"quantity was incorrect. "
                f"The corrected order is as follows: "
                f"{text} "
                f"A separate archived order contained "
                f"75 printers and is unrelated."
            )

        if domain == "customer_support":

            old_id = (
                int(values["customer_id"]) + 1
            ) % 1000000

            return (
                f"An earlier note incorrectly listed "
                f"customer ID {old_id:06d}. "
                f"The corrected support ticket follows. "
                f"{text} "
                f"An unrelated ticket about a broken "
                f"keyboard was closed yesterday."
            )

        if domain == "job_posting":

            old_salary = (
                values["salary_min"] + 2000000
            )

            return (
                f"An outdated advertisement listed "
                f"a minimum annual salary of "
                f"INR {old_salary}. "
                f"That advertisement is no longer valid. "
                f"The current job posting follows. "
                f"{text}"
            )

        if domain == "travel_booking":

            old_count = (
                values["passenger_count"] + 2
            )

            return (
                f"The original request was for "
                f"{old_count} passengers, but the "
                f"traveler corrected the booking. "
                f"The updated request follows. "
                f"{text} "
                f"A separate customer requested "
                f"a trip to Berlin."
            )

        if domain == "business_meeting":

            return (
                f"A previous meeting about office "
                f"renovation was held on 2024-01-15. "
                f"Those minutes are unrelated. "
                f"The current meeting minutes follow. "
                f"{text}"
            )

        if domain == "event_registration":

            old_seats = values["seats"] + 2

            return (
                f"The initial registration requested "
                f"{old_seats} seats, but this was "
                f"subsequently corrected. "
                f"The final registration follows. "
                f"{text}"
            )

        raise ValueError(
            f"Unsupported domain: {domain}"
        )
    def _nested_purchase_order_values(
        self,
    ) -> dict[str, Any]:
        """Generate a purchase order with multiple items."""

        values = self._purchase_order_values()

        products = [
            "laptops",
            "monitors",
            "keyboards",
            "printers",
            "office chairs",
            "routers",
            "webcams",
        ]

        selected_products = self.rng.sample(
            products,
            k=self.rng.randint(2, 4),
        )

        items = []

        for product in selected_products:

            items.append({
                "product": product,
                "quantity": self.rng.randint(1, 50),
                "unit_price": self.rng.randint(
                    500, 50000
                ),
            })

        values["items"] = items

        values["product"] = None
        values["quantity"] = None
        values["unit_price"] = None

        return values       

    def _render_nested_purchase_order(
        self,
        values: dict[str, Any],
    ) -> str:
        """Render a purchase order with nested items."""

        sentences = [
            f"{values['customer']} placed a purchase "
            f"order with {values['supplier']}.",

            f"The order is for the "
            f"{values['department']} department.",
        ]

        for item in values["items"]:

            sentences.append(
                f"The order includes "
                f"{item['quantity']} "
                f"{item['product']} at "
                f"{values['currency']} "
                f"{item['unit_price']} per unit."
            )

        sentences.append(
            f"Delivery is requested by "
            f"{values['delivery_date']} "
            f"to {values['shipping_city']}."
        )

        return " ".join(sentences)

    def _generate_nested_purchase_order(
        self,
    ) -> dict[str, Any]:
        """Generate a nested purchase order record."""

        values = self._nested_purchase_order_values()

        text = self._render_nested_purchase_order(
            values
        )

        fields = [
            "customer",
            "supplier",
            "currency",
            "department",
            "delivery_date",
            "shipping_city",
            "items",
        ]

        return self._build_record(
            domain="purchase_order",
            values=values,
            text=text,
            fields=fields,
            difficulty="nested",
            template_family="purchase_order_items_v1",
            schema_family="purchase_order_nested_v1",
        )
    def _generate_multiple_entities(
        self,
        domain: str,
    ) -> dict[str, Any]:
        """Generate text containing two competing entities."""

        primary = self.generate(domain)

        secondary = self.generate(domain)

        while secondary["text"] == primary["text"]:
            secondary = self.generate(domain)

        sections = [
            (
                "Record A",
                primary["text"],
            ),
            (
                "Record B",
                secondary["text"],
            ),
        ]

        self.rng.shuffle(sections)

        combined_text = " ".join(
            f"{label}: {text}"
            for label, text in sections
        )

        text = (
            "The requested information concerns "
            "Record A only. "
            f"{combined_text}"
        )

        record_id = self._generate_id(domain)

        return {
    **primary,
    "id": record_id,
    "source_group_id": record_id,
    "difficulty": "multiple_entities",
    "template_family": (
        f"{primary['template_family']}"
        "_multiple_entities"
    ),
    "text": text,
}

    def _apply_schema_variant(
        self,
        record: dict[str, Any],
        variant: str,
    ) -> dict[str, Any]:
        """Project a record onto a requested schema variant."""

        domain = record["domain"]

        if variant == "default":
            return record

        variants = SCHEMA_VARIANTS[domain]

        if variant not in variants:
            raise ValueError(
                f"Unknown schema variant: {variant} "
                f"for domain: {domain}"
            )

        fields = variants[variant]

        available_fields = set(
            record["target"].keys()
        )

        if not set(fields).issubset(
            available_fields
        ):
            raise ValueError(
                f"Schema variant {variant} is not "
                f"compatible with this record."
            )

        schema = get_schema(
            domain,
            fields,
        )

        target = {
            field: record["target"][field]
            for field in fields
        }

        validate_target(target, schema)

        return {
            **record,
            "schema": schema,
            "target": target,
            "schema_family": f"{domain}_{variant}_v1",
        }

    def _format_field_value(
        self,
        value: Any,
    ) -> str:
        """Format a structured value as readable text."""

        if isinstance(value, bool):
            return "Yes" if value else "No"

        if isinstance(value, list):

            if not value:
                return "None reported"

            return "; ".join(
                self._format_field_value(item)
                for item in value
            )

        if isinstance(value, dict):

            return ", ".join(
                f"{key.replace('_', ' ')}: "
                f"{self._format_field_value(item)}"
                for key, item in value.items()
                if item is not None
            )

        return str(value)

    def _render_template(
        self,
        domain: str,
        values: dict[str, Any],
        template_family: str,
        original_text: str,
    ) -> str:
        """Render facts using a selected template family."""

        domain_name = domain.replace("_", " ")

        facts = [
            (
                key.replace("_", " "),
                self._format_field_value(value),
            )
            for key, value in values.items()
            if value is not None
        ]

        if template_family == "narrative_v1":
            return original_text

        if template_family == "narrative_v2":

            self.rng.shuffle(facts)

            sentences = [
                f"The {key} is {value}."
                for key, value in facts
            ]

            return (
                f"The following information concerns "
                f"a {domain_name}. "
                + " ".join(sentences)
            )

        if template_family == "structured_note_v1":

            lines = [
                f"{key.upper()}: {value}"
                for key, value in facts
            ]

            return (
                f"Internal {domain_name} note\n"
                + "\n".join(lines)
            )

        if template_family == "email_v1":

            lines = [
                f"- {key.capitalize()}: {value}"
                for key, value in facts
            ]

            return (
                f"Subject: {domain_name.title()} update\n"
                f"Hello team,\n"
                f"Please process the following details:\n"
                + "\n".join(lines)
                + "\nThank you."
            )

        if template_family == "registration_form_v1":

            lines = [
                f"{index + 1}. {key.title()} = {value}"
                for index, (key, value)
                in enumerate(facts)
            ]

            return (
                "EVENT REGISTRATION FORM\n"
                + "\n".join(lines)
            )

        raise ValueError(
            f"Unknown template family: "
            f"{template_family}"
        )

    def generate_for_split(
        self,
        domain: str,
        difficulty: str,
        split: str,
        schema_variant: str = "default",
    ) -> dict[str, Any]:
        """Generate a record using split-specific rules."""

        if split not in SPLIT_TEMPLATE_FAMILIES:
            raise ValueError(
                f"Unknown split: {split}"
            )

        if split == "ood_test":

            if domain not in OOD_DOMAINS:
                raise ValueError(
                    "OOD split requires an OOD domain."
                )

        elif domain not in TRAIN_DOMAINS:

            raise ValueError(
                "OOD domains cannot enter "
                "in-distribution splits."
            )

        if difficulty not in DOMAIN_DIFFICULTIES[domain]:

            raise ValueError(
                f"Unsupported difficulty {difficulty} "
                f"for {domain}."
            )

        if split == "train" and schema_variant == "heldout":

            raise ValueError(
                "Held-out schemas cannot enter training."
            )

        previous_template = self._active_template

        self._active_template = self.rng.choice(
            SPLIT_TEMPLATE_FAMILIES[split]
        )

        try:

            record = self.generate(
                domain=domain,
                difficulty=difficulty,
                schema_variant=schema_variant,
            )

            record["split"] = split

            return record

        finally:

            self._active_template = previous_template

    def _select_schema_variant(
        self,
        record: dict[str, Any],
        split: str,
    ) -> str:
        """Select a compatible schema variant."""

        domain = record["domain"]

        available_fields = set(
            record["target"]
        )

        candidates = ["default"]

        for name, fields in SCHEMA_VARIANTS[domain].items():

            if name == "heldout" and split == "train":
                continue

            if not set(fields).issubset(
                available_fields
            ):
                continue

            if record["difficulty"] == "missing_fields":

                has_missing = any(
                    record["target"][field] is None
                    for field in fields
                )

                if not has_missing:
                    continue

            if record["difficulty"] == "nested":

                nested_fields = {
                    "items",
                    "action_items",
                }

                if not nested_fields.intersection(fields):
                    continue

            candidates.append(name)

        if (
            split == "test"
            and "heldout" in candidates
            and self.rng.random() < 0.30
        ):
            return "heldout"

        if self.rng.random() < 0.50:
            return "default"

        return self.rng.choice(candidates)

def build_split_plan(
    split: str,
    smoke: bool = False,
) -> list[tuple[str, str]]:
    """Build a domain and difficulty generation plan."""

    if split not in SPLIT_COUNTS:
        raise ValueError(
            f"Unknown split: {split}"
        )

    counts = (
        SMOKE_SPLIT_COUNTS
        if smoke
        else SPLIT_COUNTS
    )

    total = counts[split]

    if split == "train" and not smoke:

        return [
            (domain, difficulty)
            for domain, difficulties
            in TRAIN_DIFFICULTY_COUNTS.items()
            for difficulty, count
            in difficulties.items()
            for _ in range(count)
        ]

    domains = (
        OOD_DOMAINS
        if split == "ood_test"
        else TRAIN_DOMAINS
    )

    plan = []

    for index in range(total):

        domain = domains[
            index % len(domains)
        ]

        difficulties = DOMAIN_DIFFICULTIES[domain]

        difficulty_index = (
            index // len(domains)
        ) % len(difficulties)

        difficulty = difficulties[
            difficulty_index
        ]

        plan.append(
            (domain, difficulty)
        )

    return plan

def text_fingerprint(text: str) -> str:
    """Create a normalized fingerprint for input text."""

    normalized = " ".join(
        text.casefold().split()
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

def generate_datasets(
    seed: int = DEFAULT_SEED,
    smoke: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Generate all dataset splits."""

    generator = SyntheticDataGenerator(seed=seed)

    datasets = {}

    seen_texts = set()

    for split in SPLIT_COUNTS:

        plan = build_split_plan(
            split=split,
            smoke=smoke,
        )

        generator.rng.shuffle(plan)

        records = []

        for domain, difficulty in plan:

            for attempt in range(100):

                record = generator.generate_for_split(
                    domain=domain,
                    difficulty=difficulty,
                    split=split,
                )

                fingerprint = text_fingerprint(
                    record["text"]
                )

                if fingerprint in seen_texts:
                    continue

                variant = generator._select_schema_variant(
                    record=record,
                    split=split,
                )

                record = generator._apply_schema_variant(
                    record=record,
                    variant=variant,
                )

                record["text_hash"] = fingerprint

                seen_texts.add(fingerprint)

                records.append(record)

                break

            else:

                raise RuntimeError(
                    f"Unable to generate a unique "
                    f"record for {domain}/{difficulty}"
                )

        datasets[split] = records

        print(
            f"Generated {len(records)} "
            f"records for {split}"
        )

    return datasets

def validate_datasets(
    datasets: dict[str, list[dict[str, Any]]],
    smoke: bool = False,
) -> None:
    """Validate dataset sizes and leakage constraints."""

    expected_counts = (
        SMOKE_SPLIT_COUNTS
        if smoke
        else SPLIT_COUNTS
    )

    if set(datasets) != set(expected_counts):
        raise ValueError("Unexpected dataset splits.")

    all_ids = set()
    all_hashes = set()

    source_groups = {}
    template_groups = {}

    for split, records in datasets.items():

        if len(records) != expected_counts[split]:
            raise ValueError(
                f"Incorrect record count for {split}"
            )

        for record in records:

            validate_target(
                record["target"],
                record["schema"],
            )

            if record["split"] != split:
                raise ValueError(
                    "Incorrect split metadata."
                )

            record_id = record["id"]

            if record_id in all_ids:
                raise ValueError(
                    f"Duplicate ID: {record_id}"
                )

            all_ids.add(record_id)

            fingerprint = text_fingerprint(
                record["text"]
            )

            if fingerprint in all_hashes:
                raise ValueError(
                    "Duplicate input text detected."
                )

            all_hashes.add(fingerprint)

            group = record["source_group_id"]

            previous_split = source_groups.setdefault(
                group,
                split,
            )

            if previous_split != split:
                raise ValueError(
                    "Source-group leakage detected."
                )

            template = record["template_family"]

            previous_split = template_groups.setdefault(
                template,
                split,
            )

            if previous_split != split:
                raise ValueError(
                    "Template leakage detected."
                )

            domain = record["domain"]

            if split == "ood_test":

                if domain not in OOD_DOMAINS:
                    raise ValueError(
                        "Unexpected OOD domain."
                    )

            elif domain not in TRAIN_DOMAINS:

                raise ValueError(
                    "OOD domain leakage detected."
                )

            if (
                split == "train"
                and "_heldout_" in record["schema_family"]
            ):
                raise ValueError(
                    "Held-out schema leakage detected."
                )

            if record["difficulty"] == "missing_fields":

                if not any(
                    value is None
                    for value in record["target"].values()
                ):
                    raise ValueError(
                        "Incorrect missing-field label."
                    )

            if record["difficulty"] == "nested":

                if not any(
                    isinstance(
                        record["target"].get(field),
                        list,
                    )
                    for field in ("items", "action_items")
                ):
                    raise ValueError(
                        "Incorrect nested label."
                    )

    print("Dataset validation passed.")

def write_jsonl(
    records: list[dict[str, Any]],
    path: Path,
) -> None:
    """Write records to a JSON Lines file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in records:

            line = json.dumps(
                record,
                ensure_ascii=False,
            )

            file.write(line + "\n")

    print(
        f"Saved {len(records)} records to {path}"
    )

def read_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    """Read records from a JSON Lines file."""

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]

def export_datasets(
    datasets: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> None:
    """Export all canonical dataset splits."""

    for split, records in datasets.items():

        path = output_dir / f"{split}.jsonl"

        write_jsonl(
            records=records,
            path=path,
        )

def dataset_statistics(
    datasets: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Calculate statistics for every dataset split."""

    statistics = {}

    for split, records in datasets.items():

        statistics[split] = {
            "total_records": len(records),

            "domains": dict(
                Counter(
                    r["domain"]
                    for r in records
                )
            ),

            "difficulties": dict(
                Counter(
                    r["difficulty"]
                    for r in records
                )
            ),

            "schema_families": dict(
                Counter(
                    r["schema_family"]
                    for r in records
                )
            ),

            "template_families": dict(
                Counter(
                    r["template_family"]
                    for r in records
                )
            ),
        }

    return statistics


def main() -> None:
    """CLI entry point for synthetic data generation."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate SchemaLM synthetic datasets."
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/training.yaml",
        help="Path to project configuration.",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Generate a small smoke-test dataset.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory.",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else (
            Path("data/raw/smoke")
            if args.smoke
            else Path("data/raw")
        )
    )

    print("=" * 60)
    print("SchemaLM Dataset Generation")
    print("=" * 60)

    print(f"Seed: {config.seed}")
    print(f"Smoke mode: {args.smoke}")
    print(f"Output directory: {output_dir}")

    datasets = generate_datasets(
        seed=config.seed,
        smoke=args.smoke,
    )

    validate_datasets(
        datasets=datasets,
        smoke=args.smoke,
    )

    export_datasets(
        datasets=datasets,
        output_dir=output_dir,
    )

    statistics = dataset_statistics(
        datasets
    )

    stats_path = (
        output_dir / "statistics.json"
    )

    with stats_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            statistics,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nDataset statistics:")

    print(json.dumps(
        statistics,
        indent=2,
    ))

    print("\nGeneration completed successfully.")


if __name__ == "__main__":
    main()