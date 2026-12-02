from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.ingestion.loaders.csv_events import CsvLoadError, load_csv_file
from app.schemas.evidence import Evidence, SourceType


def _dataset_logs_dir() -> Path | None:
    """Return external dataset logs directory only if readable on disk."""
    logs_dir = get_settings().resolved_dataset_dir / "logs"
    probe = logs_dir / "gifting_events.csv"
    try:
        with probe.open("rb") as fh:
            fh.read(1)
        return logs_dir
    except OSError:
        return None


def test_load_gifting_events_schema_decimal_and_timestamps(tmp_path: Path) -> None:
    """gifting_events.csv rows map to Evidence with Decimal amounts and UTC timestamps."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    csv_path = logs_dir / "gifting_events.csv"
    csv_path.write_text(
        "\n".join(
            [
                "timestamp_utc,viewer_id,viewer_created_at,viewer_ip,creator_id,item_type,amount_inr",
                "2026-07-03T14:51:57Z,VWR-8508,2026-07-02T02:50:12Z,49.37.214.169,CR-208,STAR_BADGE,100.00",
                "2026-07-03T20:30:00+05:30,VWR-9001,2026-07-02T08:20:12+05:30,49.37.214.170,CR-409,SUPER_CROWN,2500.50",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_csv_file(csv_path, dataset_dir=tmp_path)

    assert len(records) == 2
    r1, r2 = records
    assert isinstance(r1, Evidence)
    assert r1.source_type == SourceType.CSV
    assert r1.evidence_id == "csv:gifting_events.csv:2"
    assert r1.source_file == "logs/gifting_events.csv"
    assert r1.source_record_id == "L2"
    assert r1.citation == "[LOG: gifting_events.csv:2]"
    assert r1.timestamp_utc == datetime(2026, 7, 3, 14, 51, 57, tzinfo=timezone.utc)
    assert r1.metadata["format"] == "csv"
    assert r1.metadata["line_number"] == 2
    assert r1.metadata["row_number"] == 1
    assert r1.metadata["amount_inr"] == "100.00"
    assert r1.metadata["amount_inr_decimal"] == Decimal("100.00")
    assert r1.metadata["viewer_created_at"] == "2026-07-02T02:50:12Z"
    assert r1.metadata["viewer_created_at_utc"] == datetime(2026, 7, 2, 2, 50, 12, tzinfo=timezone.utc)

    # Non-UTC offset normalized cleanly for both timestamp_utc and viewer_created_at.
    assert r2.citation == "[LOG: gifting_events.csv:3]"
    assert r2.timestamp_utc == datetime(2026, 7, 3, 15, 0, 0, tzinfo=timezone.utc)
    assert r2.metadata["viewer_created_at_utc"] == datetime(2026, 7, 2, 2, 50, 12, tzinfo=timezone.utc)
    assert r2.metadata["amount_inr"] == "2500.50"
    assert r2.metadata["amount_inr_decimal"] == Decimal("2500.50")


def test_load_payment_gateway_schema_and_optional_empty_error_code(tmp_path: Path) -> None:
    """payment_gateway.csv allows empty error_code on SUCCESS rows and preserves FAILED codes."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    csv_path = logs_dir / "payment_gateway.csv"
    csv_path.write_text(
        "\n".join(
            [
                "timestamp_utc,txn_id,gateway_ref,event_type,amount_inr,status,error_code",
                "2026-10-01T01:08:32Z,TXN-00001,PGW-0000001,AUTH_INIT,199.00,SUCCESS,",
                "2026-10-02T04:10:00Z,TXN-00002,PGW-0000002,CHARGEBACK_REVERSAL,55000.00,FAILED,PG_ERR_4092",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_csv_file(csv_path, dataset_dir=tmp_path)

    assert len(records) == 2
    ok_row, fail_row = records

    assert ok_row.evidence_id == "csv:payment_gateway.csv:2"
    assert ok_row.citation == "[LOG: payment_gateway.csv:2]"
    assert ok_row.metadata["error_code"] == ""
    assert ok_row.metadata["status"] == "SUCCESS"
    assert ok_row.metadata["amount_inr_decimal"] == Decimal("199.00")

    assert fail_row.evidence_id == "csv:payment_gateway.csv:3"
    assert fail_row.citation == "[LOG: payment_gateway.csv:3]"
    assert fail_row.metadata["error_code"] == "PG_ERR_4092"
    assert fail_row.metadata["amount_inr_decimal"] == Decimal("55000.00")


def test_multiline_quoted_csv_fields_preserve_physical_line_numbers(tmp_path: Path) -> None:
    """Physical line numbers remain exact across multiline quoted fields via csv.reader.line_num."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    csv_path = logs_dir / "events.csv"
    csv_path.write_text(
        'timestamp_utc,event_id,note,amount_inr\n'
        '2026-07-01T00:00:00Z,EV-1,"line one\n'
        'line two",10.00\n'
        '2026-07-01T00:05:00Z,EV-2,"single line",20.00\n',
        encoding="utf-8",
    )

    first = load_csv_file(csv_path, dataset_dir=tmp_path)
    second = load_csv_file(csv_path, dataset_dir=tmp_path)

    assert len(first) == 2
    r1, r2 = first

    # Header is line 1; multiline row 1 spans lines 2..3; row 2 is line 4.
    assert r1.evidence_id == "csv:events.csv:2"
    assert r1.source_record_id == "L2"
    assert r1.citation == "[LOG: events.csv:2]"
    assert r1.metadata["line_number"] == 2
    assert r1.metadata["line_end"] == 3
    assert r1.metadata["row_number"] == 1
    assert r1.metadata["note"] == "line one\nline two"

    assert r2.evidence_id == "csv:events.csv:4"
    assert r2.source_record_id == "L4"
    assert r2.citation == "[LOG: events.csv:4]"
    assert r2.metadata["line_number"] == 4
    assert r2.metadata["line_end"] == 4
    assert r2.metadata["row_number"] == 2

    # Determinism across repeated loads
    assert [(r.evidence_id, r.citation) for r in first] == [
        (r.evidence_id, r.citation) for r in second
    ]


def test_header_validation_and_missing_required_fields(tmp_path: Path) -> None:
    """Duplicate headers, blank headers, wrong column counts, and missing required fields fail."""
    dup_header = tmp_path / "dup.csv"
    dup_header.write_text("timestamp_utc,id,id\n2026-07-01T00:00:00Z,1,2\n", encoding="utf-8")
    with pytest.raises(CsvLoadError, match="Duplicate column header"):
        load_csv_file(dup_header)

    blank_header = tmp_path / "blank_hdr.csv"
    blank_header.write_text("timestamp_utc, ,val\n2026-07-01T00:00:00Z,1,2\n", encoding="utf-8")
    with pytest.raises(CsvLoadError, match="Blank column header"):
        load_csv_file(blank_header)

    missing_ts_col = tmp_path / "no_ts.csv"
    missing_ts_col.write_text("id,val\n1,2\n", encoding="utf-8")
    with pytest.raises(CsvLoadError, match="timestamp_utc"):
        load_csv_file(missing_ts_col)

    missing_gifting_col = tmp_path / "gifting_events.csv"
    missing_gifting_col.write_text("timestamp_utc,viewer_id\n2026-07-01T00:00:00Z,VWR-1\n", encoding="utf-8")
    with pytest.raises(CsvLoadError, match="gifting_events"):
        load_csv_file(missing_gifting_col)

    wrong_cols = tmp_path / "wrong_cols.csv"
    wrong_cols.write_text("timestamp_utc,id,val\n2026-07-01T00:00:00Z,1\n", encoding="utf-8")
    with pytest.raises(CsvLoadError, match="Column count mismatch"):
        load_csv_file(wrong_cols)

    blank_required = tmp_path / "blank_req.csv"
    blank_required.write_text(
        "timestamp_utc,txn_id,amount_inr\n2026-07-01T00:00:00Z,,100.00\n",
        encoding="utf-8",
    )
    with pytest.raises(CsvLoadError, match="Missing or blank required field 'txn_id'"):
        load_csv_file(blank_required)


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-07-01T00:00:00",  # naive
        "1700000000",           # numeric string
        "not-a-timestamp",
    ],
)
def test_invalid_timestamps_and_invalid_decimal_rejected(tmp_path: Path, bad_ts: str) -> None:
    """Naive/numeric/invalid timestamps and bad decimals raise CsvLoadError."""
    bad_ts_csv = tmp_path / "bad_ts.csv"
    bad_ts_csv.write_text(f"timestamp_utc,amount_inr\n{bad_ts},10.00\n", encoding="utf-8")
    with pytest.raises(CsvLoadError):
        load_csv_file(bad_ts_csv)

    bad_vca_csv = tmp_path / "bad_vca.csv"
    bad_vca_csv.write_text(
        f"timestamp_utc,viewer_created_at\n2026-07-01T00:00:00Z,{bad_ts}\n",
        encoding="utf-8",
    )
    with pytest.raises(CsvLoadError, match="viewer_created_at"):
        load_csv_file(bad_vca_csv)

    bad_amt_csv = tmp_path / "bad_amt.csv"
    bad_amt_csv.write_text(
        "timestamp_utc,amount_inr\n2026-07-01T00:00:00Z,NaN\n",
        encoding="utf-8",
    )
    with pytest.raises(CsvLoadError, match="amount_inr"):
        load_csv_file(bad_amt_csv)


def test_file_errors_empty_and_header_only_csv(tmp_path: Path) -> None:
    """Missing, directory, bad extension, invalid UTF-8, empty, and header-only files behave cleanly."""
    with pytest.raises(CsvLoadError, match="does not exist"):
        load_csv_file(tmp_path / "missing.csv")

    subdir = tmp_path / "dir.csv"
    subdir.mkdir()
    with pytest.raises(CsvLoadError, match="not a file"):
        load_csv_file(subdir)

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(CsvLoadError, match="Unsupported"):
        load_csv_file(txt_file)

    bad_utf8 = tmp_path / "bad_bytes.csv"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(CsvLoadError, match="UTF-8"):
        load_csv_file(bad_utf8)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert load_csv_file(empty_csv) == []

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("timestamp_utc,amount_inr\n", encoding="utf-8")
    assert load_csv_file(header_only) == []


@pytest.mark.parametrize(
    "bad_csv_content",
    [
        'timestamp_utc,note\n2026-07-01T00:00:00Z,"bad"quote\n',
        'timestamp_utc,note\n2026-07-01T00:00:00Z,"unclosed quote\n',
    ],
)
def test_malformed_quoted_csv_raises_csv_load_error(
    tmp_path: Path,
    bad_csv_content: str,
) -> None:
    """Strict CSV parsing rejects malformed quoting with file context."""
    bad_csv = tmp_path / "malformed_quotes.csv"
    bad_csv.write_text(bad_csv_content, encoding="utf-8")
    with pytest.raises(CsvLoadError, match="malformed_quotes.csv"):
        load_csv_file(bad_csv)


def test_external_dataset_csv_files_integration() -> None:
    """Optional integration test: load all 10,000 rows from both MWI CSV files."""
    logs_dir = _dataset_logs_dir()
    if logs_dir is None:
        pytest.skip("External dataset not present or inaccessible in current environment")

    dataset_root = logs_dir.parent

    gifting = load_csv_file(logs_dir / "gifting_events.csv", dataset_dir=dataset_root)
    assert len(gifting) == 10000
    assert gifting[0].citation == "[LOG: gifting_events.csv:2]"
    assert gifting[-1].citation == "[LOG: gifting_events.csv:10001]"
    assert all(isinstance(r, Evidence) and r.source_type == SourceType.CSV for r in gifting)
    assert all(isinstance(r.metadata["amount_inr_decimal"], Decimal) for r in gifting)

    gateway = load_csv_file(logs_dir / "payment_gateway.csv", dataset_dir=dataset_root)
    assert len(gateway) == 10000
    assert gateway[0].citation == "[LOG: payment_gateway.csv:2]"
    assert gateway[-1].citation == "[LOG: payment_gateway.csv:10001]"
    assert sum(1 for r in gateway if r.metadata["error_code"] == "") == 9957
    assert sum(1 for r in gateway if r.metadata["status"] == "FAILED") == 43
