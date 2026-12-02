from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.schemas.evidence import Evidence, SourceType


def _base_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "evidence_id": "slack:SL-0001",
        "source_type": SourceType.SLACK,
        "source_file": "slack/messages.json",
        "source_record_id": "SL-0001",
        "content": "Investigating payout hold for CR-042.",
        "timestamp_utc": "2026-10-14T09:15:00Z",
        "citation": "[SLACK: SL-0001]",
        "metadata": {"channel": {"id": "C-01", "name": "incident-response"}},
    }
    payload.update(overrides)
    return payload


def test_valid_evidence_all_source_types() -> None:
    """Valid Evidence instances accept all constrained SourceType values and nested metadata."""
    for source_type in (
        "document",
        "email",
        "email_attachment",
        "slack",
        "log",
        "csv",
        "sql",
    ):
        item = Evidence(**_base_payload(source_type=source_type))
        assert item.source_type == SourceType(source_type)
        assert item.timestamp_utc == datetime(2026, 10, 14, 9, 15, tzinfo=timezone.utc)
        assert item.metadata == {"channel": {"id": "C-01", "name": "incident-response"}}


def test_optional_fields_defaults_and_explicit_none() -> None:
    """source_record_id, timestamp_utc, and metadata have safe optional defaults."""
    minimal = Evidence(
        evidence_id="doc:Employee_Handbook_2026.pdf:p1:c0",
        source_type=SourceType.DOCUMENT,
        source_file="documents/Employee_Handbook_2026.pdf",
        content="All employees must complete security onboarding.",
        citation="[DOC: Employee_Handbook_2026.pdf#p1]",
    )
    assert minimal.source_record_id is None
    assert minimal.timestamp_utc is None
    assert minimal.metadata == {}

    explicit_none = Evidence(
        **_base_payload(source_record_id=None, timestamp_utc=None),
    )
    assert explicit_none.source_record_id is None
    assert explicit_none.timestamp_utc is None


def test_metadata_default_not_shared_across_instances() -> None:
    """Mutating default metadata on one Evidence instance must not affect another."""
    first = Evidence(
        evidence_id="e1",
        source_type=SourceType.CSV,
        source_file="logs/gifting_events.csv",
        content="row 2",
        citation="[LOG: gifting_events.csv:2]",
    )
    second = Evidence(
        evidence_id="e2",
        source_type=SourceType.CSV,
        source_file="logs/gifting_events.csv",
        content="row 3",
        citation="[LOG: gifting_events.csv:3]",
    )
    first.metadata["line_number"] = 2
    assert second.metadata == {}


@pytest.mark.parametrize("bad_source_type", ["pdf", "sqlite", "unknown", "", None])
def test_invalid_source_type_rejected(bad_source_type: object) -> None:
    """Unsupported or missing source_type values raise ValidationError."""
    with pytest.raises(ValidationError):
        Evidence(**_base_payload(source_type=bad_source_type))


@pytest.mark.parametrize(
    "naive_ts",
    [
        datetime(2026, 10, 14, 9, 15),
        "2026-10-14T09:15:00",
        "2026-10-14 09:15:00",
    ],
)
def test_naive_timestamp_rejected(naive_ts: object) -> None:
    """Naive datetime objects or strings without timezone offset must be rejected."""
    with pytest.raises(ValidationError):
        Evidence(**_base_payload(timestamp_utc=naive_ts))


@pytest.mark.parametrize(
    "numeric_ts",
    [
        0,
        1700000000,
        -1700000000,
        1700000000.5,
        0.0,
        "1700000000",
        "1700000000.5",
    ],
)
def test_numeric_timestamp_rejected(numeric_ts: object) -> None:
    """Numeric Unix timestamps (int, float, or numeric strings) must be rejected."""
    with pytest.raises(ValidationError):
        Evidence(**_base_payload(timestamp_utc=numeric_ts))


def test_aware_non_utc_timestamp_normalized_to_utc() -> None:
    """Timezone-aware non-UTC timestamps are accepted and converted to UTC."""
    ist = timezone(timedelta(hours=5, minutes=30))
    dt_ist = datetime(2026, 10, 14, 14, 45, tzinfo=ist)
    item = Evidence(**_base_payload(timestamp_utc=dt_ist))
    assert item.timestamp_utc == datetime(2026, 10, 14, 9, 15, tzinfo=timezone.utc)


@pytest.mark.parametrize("blank_value", ["", "   "])
@pytest.mark.parametrize("field_name", ["evidence_id", "source_file", "source_record_id", "content", "citation"])
def test_blank_strings_rejected(field_name: str, blank_value: str) -> None:
    """Empty or whitespace-only strings are rejected for identifier, content, and citation fields."""
    with pytest.raises(ValidationError):
        Evidence(**_base_payload(**{field_name: blank_value}))
