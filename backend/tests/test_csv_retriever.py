from pathlib import Path

import pytest

from app.core.config import Settings
from app.retrieval import (
    MAX_CSV_LIMIT,
    CsvEventInvestigator,
    CsvInvestigationError,
    CsvQueryResult,
)
from app.schemas.evidence import SourceType


def _create_synthetic_csv_logs(root: Path) -> Path:
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    (logs_dir / "gifting_events.csv").write_text(
        "\n".join(
            [
                "timestamp_utc,viewer_id,viewer_created_at,viewer_ip,creator_id,item_type,amount_inr",
                "2026-07-03T14:51:57Z,VWR-8508,2026-07-02T02:50:12Z,49.37.214.169,CR-208,STAR_BADGE,100.00",
                "2026-07-03T14:56:19Z,VWR-3476,2026-07-01T16:36:44Z,49.36.144.182,CR-208,SUPER_CROWN,2000.00",
                "2026-07-04T17:32:21Z,VWR-8508,2026-07-03T22:49:05Z,152.58.179.99,CR-145,STAR_BADGE,100.00",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (logs_dir / "payment_gateway.csv").write_text(
        "\n".join(
            [
                "timestamp_utc,txn_id,gateway_ref,event_type,amount_inr,status,error_code",
                "2026-10-01T01:08:32Z,TXN-00001,PGW-0000001,AUTH_INIT,199.00,SUCCESS,",
                "2026-10-01T01:08:50Z,TXN-00001,PGW-0000001,PAYMENT_CAPTURED,199.00,SUCCESS,",
                "2026-10-02T03:12:00Z,TXN-00009,PGW-0000009,AUTH_FAILED,1999.00,FAILED,INSUFFICIENT_FUNDS",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def _settings(dataset_dir: Path) -> Settings:
    return Settings(_env_file=None, dataset_dir=str(dataset_dir))


def test_gifting_events_filtering_totals_and_exact_citations(tmp_path: Path) -> None:
    root = _create_synthetic_csv_logs(tmp_path)
    inv = CsvEventInvestigator(settings=_settings(root))

    res = inv.gifting_events(creator_id="cr-208")
    assert isinstance(res, CsvQueryResult)
    assert res.query_name == "gifting_events"
    assert res.filename == "gifting_events.csv"
    assert res.total_matches == 2
    assert res.total_amount_inr == "2100.00"
    assert res.counts_by_key["item_type"] == {"STAR_BADGE": 1, "SUPER_CROWN": 1}
    assert [ev.citation for ev in res.evidences] == [
        "[LOG: gifting_events.csv:2]",
        "[LOG: gifting_events.csv:3]",
    ]
    assert all(ev.source_type == SourceType.CSV for ev in res.evidences)

    by_viewer = inv.gifting_events(viewer_id="VWR-8508")
    assert by_viewer.total_matches == 2
    assert by_viewer.total_amount_inr == "200.00"


def test_payment_gateway_events_filtering_and_failed_status(tmp_path: Path) -> None:
    root = _create_synthetic_csv_logs(tmp_path)
    inv = CsvEventInvestigator(logs_dir=root / "logs")

    by_txn = inv.payment_gateway_events(txn_id="TXN-00001")
    assert by_txn.total_matches == 2
    assert by_txn.total_amount_inr == "398.00"
    assert [ev.citation for ev in by_txn.evidences] == [
        "[LOG: payment_gateway.csv:2]",
        "[LOG: payment_gateway.csv:3]",
    ]

    failed = inv.payment_gateway_events(status="FAILED")
    assert failed.total_matches == 1
    assert failed.total_amount_inr == "1999.00"
    assert failed.counts_by_key["error_code"] == {"INSUFFICIENT_FUNDS": 1}
    assert failed.evidences[0].citation == "[LOG: payment_gateway.csv:4]"


def test_events_by_entity_exact_match_and_clamping(tmp_path: Path) -> None:
    root = _create_synthetic_csv_logs(tmp_path)
    inv = CsvEventInvestigator(settings=_settings(root), default_limit=200)
    assert inv.default_limit == MAX_CSV_LIMIT

    by_ip = inv.events_by_entity("49.37.214.169")
    assert by_ip.total_matches == 1
    assert by_ip.evidences[0].citation == "[LOG: gifting_events.csv:2]"

    # Partial IP prefix must NOT match full IPv4.
    partial_ip = inv.events_by_entity("49.37.214")
    assert partial_ip.total_matches == 0

    by_ref = inv.events_by_entity("PGW-0000009")
    assert by_ref.total_matches == 1
    assert by_ref.evidences[0].citation == "[LOG: payment_gateway.csv:4]"

    clamped = inv.gifting_events(limit=1)
    assert clamped.total_matches == 3
    assert len(clamped.evidences) == 1


def test_csv_investigator_validation_and_errors(tmp_path: Path) -> None:
    with pytest.raises(CsvInvestigationError, match="does not exist"):
        CsvEventInvestigator(logs_dir=tmp_path / "missing_logs")

    root = _create_synthetic_csv_logs(tmp_path)
    inv = CsvEventInvestigator(settings=_settings(root))

    with pytest.raises(CsvInvestigationError, match="limit"):
        inv.gifting_events(limit=0)
    with pytest.raises(CsvInvestigationError, match="limit"):
        inv.gifting_events(limit=True)  # type: ignore[arg-type]
    with pytest.raises(CsvInvestigationError, match="non-empty"):
        inv.gifting_events(creator_id="   ")
    with pytest.raises(CsvInvestigationError, match="non-whitespace"):
        inv.events_by_entity("two tokens")
    with pytest.raises(CsvInvestigationError, match="Unsupported CSV"):
        inv.events_by_entity("CR-208", csv_filename="../secret.csv")
