from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.ingestion.chunking import (
    ChunkingError,
    EvidenceChunk,
    chunk_evidence,
    chunk_evidences,
)
from app.schemas.evidence import Evidence, SourceType


def _make_evidence(
    *,
    source_type: SourceType = SourceType.DOCUMENT,
    evidence_id: str = "doc:Employee_Handbook_2026.pdf:p1",
    source_file: str = "documents/Employee_Handbook_2026.pdf",
    source_record_id: str | None = "p1",
    content: str = "Standard security onboarding policy text.",
    citation: str = "[DOC: Employee_Handbook_2026.pdf#p1]",
    timestamp_utc: datetime | None = None,
    metadata: dict[str, object] | None = None,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        source_type=source_type,
        source_file=source_file,
        source_record_id=source_record_id,
        content=content,
        citation=citation,
        timestamp_utc=timestamp_utc,
        metadata={"nested": {"section": "Overview"}, "tags": ["policy"]}
        if metadata is None
        else metadata,
    )


@pytest.mark.parametrize(
    ("source_type", "evidence_id", "source_file", "record_id", "citation", "ts"),
    [
        (
            SourceType.DOCUMENT,
            "doc:Policy.pdf:p2",
            "documents/Policy.pdf",
            "p2",
            "[DOC: Policy.pdf#p2]",
            None,
        ),
        (
            SourceType.EMAIL,
            "email:EM-0001",
            "emails/emails.json",
            "EM-0001",
            "[EMAIL: EM-0001]",
            datetime(2026, 7, 2, 9, 0, tzinfo=timezone.utc),
        ),
        (
            SourceType.EMAIL_ATTACHMENT,
            "email_attachment:EM-0018:notice.txt",
            "emails/attachments/notice.txt",
            "EM-0018:notice.txt",
            "[EMAIL: EM-0018]",
            datetime(2026, 10, 22, 11, 15, tzinfo=timezone.utc),
        ),
        (
            SourceType.SLACK,
            "slack:SL-0001",
            "slack/messages.json",
            "SL-0001",
            "[SLACK: SL-0001]",
            datetime(2026, 7, 2, 4, 30, tzinfo=timezone.utc),
        ),
    ],
)
def test_supported_source_types_produce_valid_chunks_with_provenance(
    source_type: SourceType,
    evidence_id: str,
    source_file: str,
    record_id: str,
    citation: str,
    ts: datetime | None,
) -> None:
    """All four semantic source types chunk cleanly and preserve exact citations and provenance."""
    ev = _make_evidence(
        source_type=source_type,
        evidence_id=evidence_id,
        source_file=source_file,
        source_record_id=record_id,
        citation=citation,
        timestamp_utc=ts,
    )

    chunks = chunk_evidence(ev)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, EvidenceChunk)
    assert chunk.chunk_id == f"{evidence_id}:c0"
    assert chunk.parent_evidence_id == evidence_id
    assert chunk.source_type == source_type
    assert chunk.source_file == source_file
    assert chunk.source_record_id == record_id
    assert chunk.chunk_index == 0
    assert chunk.total_chunks == 1
    assert chunk.citation == citation
    assert chunk.timestamp_utc == ts
    assert chunk.metadata == ev.metadata

    # Mutating chunk metadata must not mutate parent Evidence metadata.
    chunk.metadata["nested"]["section"] = "Mutated"
    assert ev.metadata["nested"]["section"] == "Overview"


@pytest.mark.parametrize(
    ("blocked_type", "citation"),
    [
        (SourceType.LOG, "[LOG: auth_access.log:1]"),
        (SourceType.CSV, "[LOG: gifting_events.csv:2]"),
        (SourceType.SQL, "[SQL: employees:EMP-001]"),
    ],
)
def test_non_semantic_source_types_rejected(
    blocked_type: SourceType,
    citation: str,
) -> None:
    """LOG, CSV, and SQL evidence must be rejected by both chunk_evidence and EvidenceChunk."""
    ev = _make_evidence(
        source_type=blocked_type,
        evidence_id=f"{blocked_type.value}:1",
        source_file="logs/data",
        source_record_id="1",
        citation=citation,
    )

    with pytest.raises(ChunkingError, match="cannot be chunked"):
        chunk_evidence(ev)

    with pytest.raises(ValidationError):
        EvidenceChunk(
            chunk_id="bad:c0",
            parent_evidence_id="bad",
            source_type=blocked_type,
            source_file="logs/data",
            chunk_index=0,
            total_chunks=1,
            content="row",
            citation=citation,
        )


def test_empty_and_short_content_handling() -> None:
    """Whitespace-only content (via model_construct) yields []; short content yields 1 chunk."""
    empty_ev = Evidence.model_construct(
        evidence_id="doc:empty.txt:L1-L1",
        source_type=SourceType.DOCUMENT,
        source_file="documents/empty.txt",
        source_record_id="L1-L1",
        content="   \n\t  ",
        timestamp_utc=None,
        citation="[DOC: empty.txt#L1-L1]",
        metadata={},
    )
    assert chunk_evidence(empty_ev) == []

    short_ev = _make_evidence(content="Short paragraph.", source_record_id=None)
    chunks = chunk_evidence(short_ev, chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].content == "Short paragraph."
    assert chunks[0].source_record_id is None


def test_long_content_splits_without_mid_word_breaks_and_preserves_citation() -> None:
    """Long content splits across multiple chunks on natural boundaries, keeping exact parent citation."""
    paragraphs = [
        "Paragraph one describes MWI creator onboarding rules and verification gates for new channels.",
        "Paragraph two outlines anti-fraud circuit breakers for high velocity gifting events above INR 25000.",
        "Paragraph three details mandatory legal escalation within thirty minutes for DMCA notices.",
    ]
    ev = _make_evidence(
        content="\n\n".join(paragraphs),
        citation="[DOC: Policy_v4.pdf#p4]",
        source_record_id="p4",
    )

    chunks = chunk_evidence(ev, chunk_size=120, chunk_overlap=25)

    assert len(chunks) >= 3
    total = len(chunks)
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"{ev.evidence_id}:c{idx}"
        assert chunk.chunk_index == idx
        assert chunk.total_chunks == total
        assert chunk.citation == "[DOC: Policy_v4.pdf#p4]"
        assert chunk.parent_evidence_id == ev.evidence_id
        assert len(chunk.content) <= 120

    # Ensure words are intact (no truncated fragments of key terms).
    joined = " ".join(c.content for c in chunks)
    for word in ("onboarding", "verification", "circuit", "escalation", "mandatory"):
        assert word in joined


def test_overlapping_chunks_preserve_trailing_word_context() -> None:
    """Consecutive chunks share trailing whole-word overlap when chunk_overlap > 0."""
    words = [f"word{i:02d}" for i in range(30)]
    text = " ".join(words)
    ev = _make_evidence(content=text)

    chunks = chunk_evidence(ev, chunk_size=65, chunk_overlap=20)

    assert len(chunks) >= 3
    for idx in range(len(chunks) - 1):
        current_words = chunks[idx].content.split()
        next_words = chunks[idx + 1].content.split()
        assert set(current_words) & set(next_words), "Expected overlapping whole words between adjacent chunks"
        # First word of next chunk must be a complete word from the original text.
        assert next_words[0] in words


def test_deterministic_ids_and_batch_chunk_evidences() -> None:
    """Repeated chunking with identical config yields identical IDs, content, and citations."""
    ev1 = _make_evidence(
        evidence_id="email:EM-0018",
        source_type=SourceType.EMAIL,
        source_file="emails/emails.json",
        source_record_id="EM-0018",
        citation="[EMAIL: EM-0018]",
        content="Subject: DMCA Notice\n\n" + " ".join(f"term{i}" for i in range(40)),
    )
    ev2 = _make_evidence(
        evidence_id="slack:SL-0005",
        source_type=SourceType.SLACK,
        source_file="slack/messages.json",
        source_record_id="SL-0005",
        citation="[SLACK: SL-0005]",
        content="Channel: #incident-response (private)\n\nShort Slack update.",
    )

    run1 = chunk_evidences([ev1, ev2], chunk_size=90, chunk_overlap=15)
    run2 = chunk_evidences([ev1, ev2], chunk_size=90, chunk_overlap=15)

    assert [(c.chunk_id, c.content, c.citation, c.chunk_index, c.total_chunks) for c in run1] == [
        (c.chunk_id, c.content, c.citation, c.chunk_index, c.total_chunks) for c in run2
    ]
    assert len({c.chunk_id for c in run1}) == len(run1)


def test_boundary_conditions_exact_size_zero_overlap_and_unbroken_token() -> None:
    """Exact chunk_size fits in 1 chunk; zero overlap and unbroken tokens advance cleanly."""
    exact_text = "a" * 50
    exact_ev = _make_evidence(content=exact_text)
    exact_chunks = chunk_evidence(exact_ev, chunk_size=50, chunk_overlap=10)
    assert len(exact_chunks) == 1
    assert exact_chunks[0].content == exact_text

    # Unbroken token longer than chunk_size must still terminate without infinite loop.
    unbroken_ev = _make_evidence(content="x" * 125)
    unbroken_chunks = chunk_evidence(unbroken_ev, chunk_size=50, chunk_overlap=10)
    assert len(unbroken_chunks) == 3
    assert all(len(c.content) <= 50 for c in unbroken_chunks)

    # Zero overlap produces non-overlapping slices.
    zero_ov_ev = _make_evidence(content="alpha beta gamma delta epsilon zeta eta")
    zero_ov_chunks = chunk_evidence(zero_ov_ev, chunk_size=18, chunk_overlap=0)
    assert len(zero_ov_chunks) >= 2
    assert "".join(c.content.replace(" ", "") for c in zero_ov_chunks) == zero_ov_ev.content.replace(" ", "")


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
        (True, 0),
        (100, False),
    ],
)
def test_invalid_chunk_parameters_rejected(chunk_size: int, chunk_overlap: int) -> None:
    """Invalid chunk_size or chunk_overlap values raise ChunkingError."""
    ev = _make_evidence()
    with pytest.raises(ChunkingError):
        chunk_evidence(ev, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_evidence_chunk_index_bounds_validated() -> None:
    """EvidenceChunk rejects chunk_index >= total_chunks."""
    with pytest.raises(ValidationError):
        EvidenceChunk(
            chunk_id="doc:x:c1",
            parent_evidence_id="doc:x",
            source_type=SourceType.DOCUMENT,
            source_file="documents/x.md",
            chunk_index=1,
            total_chunks=1,
            content="text",
            citation="[DOC: x.md#s]",
        )


def test_multi_chunk_email_and_attachment_preserve_context_within_chunk_size() -> None:
    """Subsequent chunks of EMAIL and EMAIL_ATTACHMENT include compact context within chunk_size."""
    email_ts = datetime(2026, 10, 22, 11, 15, tzinfo=timezone.utc)
    email_meta = {
        "email_id": "EM-0018",
        "thread_id": "THR-0006",
        "sender": "legal@apexaudiogroup.com",
        "recipients": ["dmca@mwi.in", "trust@mwi.in"],
        "cc": ["amrita.mahajan@mwi.in"],
        "subject": "DMCA Takedown Notice",
        "attachments": ["notice.txt"],
    }
    email_ev = _make_evidence(
        source_type=SourceType.EMAIL,
        evidence_id="email:EM-0018",
        source_file="emails/emails.json",
        source_record_id="EM-0018",
        citation="[EMAIL: EM-0018]",
        timestamp_utc=email_ts,
        metadata=email_meta,
        content=(
            "Subject: DMCA Takedown Notice\n"
            "From: legal@apexaudiogroup.com\n"
            "To: dmca@mwi.in, trust@mwi.in\n"
            "Thread ID: THR-0006\n"
            "Timestamp (UTC): 2026-10-22T11:15:00Z\n\n"
            + " ".join(f"clause{i:02d} requires takedown review." for i in range(18))
        ),
    )

    email_chunks = chunk_evidence(email_ev, chunk_size=240, chunk_overlap=30)
    assert len(email_chunks) >= 3
    assert not email_chunks[0].content.startswith("[Context]")
    for chunk in email_chunks[1:]:
        assert chunk.content.startswith("[Context] ")
        assert "Subject: DMCA Takedown Notice" in chunk.content
        assert "From: legal@apexaudiogroup.com" in chunk.content
        assert "trust@mwi.in" not in chunk.content  # large recipients list not repeated
        assert len(chunk.content) <= 240
        assert chunk.citation == "[EMAIL: EM-0018]"
        assert chunk.metadata == email_meta

    att_meta = {
        "filename": "notice.txt",
        "parent_email_id": "EM-0018",
        "thread_id": "THR-0006",
        "sender": "legal@apexaudiogroup.com",
        "recipients": ["dmca@mwi.in"],
        "cc": [],
        "subject": "DMCA Takedown Notice",
        "line_count": 30,
    }
    att_ev = _make_evidence(
        source_type=SourceType.EMAIL_ATTACHMENT,
        evidence_id="email_attachment:EM-0018:notice.txt",
        source_file="emails/attachments/notice.txt",
        source_record_id="EM-0018:notice.txt",
        citation="[EMAIL: EM-0018]",
        timestamp_utc=email_ts,
        metadata=att_meta,
        content=(
            "Parent Email: EM-0018\n"
            "Attachment: notice.txt\n\n"
            + " ".join(f"evidence_item_{i:02d} infringed copyright." for i in range(20))
        ),
    )

    att_chunks = chunk_evidence(att_ev, chunk_size=260, chunk_overlap=30)
    assert len(att_chunks) >= 3
    assert not att_chunks[0].content.startswith("[Context]")
    for chunk in att_chunks[1:]:
        assert "Email: EM-0018" in chunk.content
        assert "Attachment: notice.txt" in chunk.content
        assert "Subject: DMCA Takedown Notice" in chunk.content
        assert len(chunk.content) <= 260
        assert chunk.citation == "[EMAIL: EM-0018]"
        assert chunk.metadata == att_meta


def test_missing_email_and_document_metadata_never_invented() -> None:
    """Missing metadata fields are omitted cleanly without fabricating placeholders."""
    sparse_email = _make_evidence(
        source_type=SourceType.EMAIL,
        evidence_id="email:EM-9999",
        source_file="emails/emails.json",
        source_record_id="EM-9999",
        citation="[EMAIL: EM-9999]",
        timestamp_utc=None,
        metadata={},
        content=" ".join(f"bodyword{i}" for i in range(40)),
    )

    chunks = chunk_evidence(sparse_email, chunk_size=120, chunk_overlap=15)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert "[Context]" not in chunk.content
        assert "Subject:" not in chunk.content
        assert "From:" not in chunk.content
        assert chunk.metadata == {}
        assert chunk.citation == "[EMAIL: EM-9999]"


def test_document_section_prefix_non_redundant_and_bounded() -> None:
    """DOCUMENT section prefix is skipped when heading is already present and added when missing."""
    doc_ev = _make_evidence(
        source_type=SourceType.DOCUMENT,
        evidence_id="doc:handbook.md:s1",
        source_file="documents/handbook.md",
        source_record_id="s1",
        citation="[DOC: handbook.md#security-rules]",
        metadata={
            "filename": "handbook.md",
            "format": "md",
            "section": "Security Rules",
            "heading_path": ["Employee Handbook", "Security Rules"],
        },
        content=(
            "## Security Rules\n\n"
            + " ".join(f"ruleword{i:02d} applies to all staff." for i in range(20))
        ),
    )

    chunks = chunk_evidence(doc_ev, chunk_size=180, chunk_overlap=20)
    assert len(chunks) >= 3
    # Chunk 0 already starts with '## Security Rules', so no redundant [Section] prefix.
    assert not chunks[0].content.startswith("[Section]")
    for chunk in chunks[1:]:
        assert chunk.content.startswith("[Section] Employee Handbook > Security Rules")
        assert len(chunk.content) <= 180
        assert chunk.citation == "[DOC: handbook.md#security-rules]"


def test_markdown_table_repeats_headers_across_chunks_without_duplicating_rows() -> None:
    """Multi-chunk Markdown table repeats header+separator in each chunk with distinct data rows."""
    header = "Tier | Watch Hours | Split"
    sep = "--- | --- | ---"
    rows = [
        f"Creator-{i:02d} | {1000 * i} | 70/30"
        for i in range(1, 9)
    ]
    doc_ev = _make_evidence(
        source_type=SourceType.DOCUMENT,
        evidence_id="doc:report.pdf:p2",
        source_file="documents/report.pdf",
        source_record_id="p2",
        citation="[DOC: report.pdf#p2]",
        metadata={"filename": "report.pdf", "format": "pdf", "page": 2},
        content=(
            "Intro summary before table.\n\n"
            + "\n".join([header, sep, *rows])
            + "\n\nClosing note after table."
        ),
    )

    chunks = chunk_evidence(doc_ev, chunk_size=160, chunk_overlap=20)

    assert len(chunks) >= 3
    table_chunks = [c for c in chunks if header in c.content]
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert f"{header}\n{sep}" in tc.content
        assert len(tc.content) <= 160
        assert tc.citation == "[DOC: report.pdf#p2]"

    # Each data row appears once in exact original order without duplication across table chunks.
    seen_rows: list[str] = []
    for chunk in chunks:
        for line in chunk.content.splitlines():
            if line.startswith("Creator-"):
                seen_rows.append(line)
    assert seen_rows == rows

    # Surrounding prose before and after table is preserved.
    assert "Intro summary before table." in chunks[0].content
    assert "Closing note after table." in chunks[-1].content


def test_markdown_table_oversized_header_falls_back_safely() -> None:
    """If a table header itself exceeds chunk_size, chunker falls back safely without losing or duplicating rows."""
    long_header = "Very_Long_Column_Alpha | Very_Long_Column_Beta | Very_Long_Column_Gamma"
    sep = "--- | --- | ---"
    data_rows = [
        "Val1 | Val2 | Val3",
        "Val4 | Val5 | Val6",
        "Val7 | Val8 | Val9",
    ]
    doc_ev = _make_evidence(
        source_type=SourceType.DOCUMENT,
        evidence_id="doc:wide.pdf:p1",
        source_file="documents/wide.pdf",
        source_record_id="p1",
        citation="[DOC: wide.pdf#p1]",
        metadata={"filename": "wide.pdf", "format": "pdf", "page": 1},
        content="\n".join([long_header, sep, *data_rows]),
    )

    chunks = chunk_evidence(doc_ev, chunk_size=50, chunk_overlap=10)

    assert len(chunks) >= 3
    assert all(len(c.content) <= 50 for c in chunks)
    assert all(c.citation == "[DOC: wide.pdf#p1]" for c in chunks)

    seen_data_rows = [
        line
        for chunk in chunks
        for line in chunk.content.splitlines()
        if line.startswith("Val")
    ]
    assert seen_data_rows == data_rows


def test_chunk_evidences_rejects_duplicate_evidence_ids() -> None:
    """chunk_evidences raises ChunkingError identifying duplicate parent evidence_id values."""
    first = _make_evidence(evidence_id="doc:dup.md:s1", content="First item.")
    duplicate = _make_evidence(evidence_id="doc:dup.md:s1", content="Duplicate item.")

    with pytest.raises(ChunkingError, match="doc:dup.md:s1"):
        chunk_evidences([first, duplicate])
