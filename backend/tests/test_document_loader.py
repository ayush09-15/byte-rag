from pathlib import Path

import docx
import pymupdf
import pytest
from docx.shared import Pt

from app.core.config import get_settings
from app.ingestion.loaders.documents import DocumentLoadError, load_document
from app.schemas.evidence import Evidence, SourceType


def _dataset_documents_dir() -> Path | None:
    """Return the external dataset documents directory only if readable on disk."""
    docs_dir = get_settings().resolved_dataset_dir / "documents"
    try:
        if docs_dir.is_dir() and any(docs_dir.iterdir()):
            return docs_dir
    except OSError:
        return None
    return None


def _create_synthetic_pdf(path: Path) -> None:
    """Create a 3-page PDF where page 2 is blank to test 1-based page skipping."""
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one policy overview.\nRevenue split is 70/30.")
    doc.new_page()  # Blank page 2
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Page three escalation matrix.\nContact legal@mwi.in.")
    doc.save(path)
    doc.close()


def _create_synthetic_docx(path: Path) -> None:
    """Create a DOCX with header/footer, visual headings, list items, and interleaved tables."""
    doc = docx.Document()
    section = doc.sections[0]
    section.header.paragraphs[0].text = "MWI Pvt. Ltd. | DOC-SYN-001 (v1.0)"
    section.footer.paragraphs[0].text = "Effective: 2026-08-01 | Page 1"

    # Title using visual font size + bold (no Word Heading style, matching dataset).
    title_p = doc.add_paragraph()
    title_run = title_p.add_run("Synthetic Partner Governance Guide")
    title_run.bold = True
    title_run.font.size = Pt(18)

    # Numbered section heading via 13pt bold.
    sec1_p = doc.add_paragraph()
    sec1_run = sec1_p.add_run("1. Standard Revenue Split")
    sec1_run.bold = True
    sec1_run.font.size = Pt(13)

    doc.add_paragraph("Partners receive standard tier terms prior to table review.")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Split"
    table.cell(1, 0).text = "Partner"
    table.cell(1, 1).text = "70/30"

    doc.add_paragraph("Post-table note under section 1.")

    # Subsection heading via 11pt bold.
    sec1_1_p = doc.add_paragraph()
    sec1_1_run = sec1_1_p.add_run("1.1 Override Approval Rules")
    sec1_1_run.bold = True
    sec1_1_run.font.size = Pt(11)

    # Numbered list item with bold lead-in (must NOT be treated as a heading).
    list_p = doc.add_paragraph(style="List Number")
    lead = list_p.add_run("VP Sign-Off: ")
    lead.bold = True
    list_p.add_run("Requires written approval prior to activation.")

    doc.save(path)


def _create_synthetic_table_pdf(path: Path) -> None:
    """Create a PDF page with prose before and after a multi-column gridded table."""
    doc = pymupdf.open()
    page = doc.new_page()

    # Paragraph above table (y around 60-95)
    page.insert_text((50, 65), "1. Settlement Summary")
    page.insert_text((50, 85), "Monthly creator payout summary prior to table.")

    # Draw a 3-column, 3-row grid table from x=50..500, y=110..200
    col_x = [50, 200, 350, 500]
    row_y = [110, 140, 170, 200]
    for y in row_y:
        page.draw_line((col_x[0], y), (col_x[-1], y))
    for x in col_x:
        page.draw_line((x, row_y[0]), (x, row_y[-1]))

    grid_data = [
        ["Month", "Tier", "Payout_INR"],
        ["2026-07", "Partner", "1506300"],
        ["2026-08", "Affiliate", "835600"],
    ]
    for r_idx, row in enumerate(grid_data):
        for c_idx, cell in enumerate(row):
            page.insert_text((col_x[c_idx] + 8, row_y[r_idx] + 20), cell)

    # Paragraph below table (y around 230)
    page.insert_text((50, 235), "Post-table reconciliation notes for Finance Ops.")

    doc.save(path)
    doc.close()


def test_load_pdf_page_numbering_and_citations(tmp_path: Path) -> None:
    """PDF loader emits 1-based page Evidence objects and skips empty pages."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    pdf_path = docs_dir / "Sample_Policy.pdf"
    _create_synthetic_pdf(pdf_path)

    records = load_document(pdf_path, dataset_dir=tmp_path)

    assert len(records) == 2
    assert all(isinstance(r, Evidence) for r in records)

    assert records[0].source_type == SourceType.DOCUMENT
    assert records[0].source_file == "documents/Sample_Policy.pdf"
    assert records[0].source_record_id == "p1"
    assert records[0].timestamp_utc is None
    assert records[0].citation == "[DOC: Sample_Policy.pdf#p1]"
    assert "Revenue split is 70/30." in records[0].content
    assert records[0].metadata["page"] == 1
    assert records[0].metadata["page_count"] == 3
    assert records[0].metadata["has_tables"] is False

    # Blank page 2 skipped, page 3 preserves exact #p3 page number.
    assert records[1].source_record_id == "p3"
    assert records[1].citation == "[DOC: Sample_Policy.pdf#p3]"
    assert "Contact legal@mwi.in." in records[1].content
    assert records[1].metadata["page"] == 3
    assert records[1].metadata["has_tables"] is False


def test_load_pdf_multicolumn_table_order_and_no_duplication(tmp_path: Path) -> None:
    """PDF tables render as pipe-delimited Markdown in reading order without duplicating cell text."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    pdf_path = docs_dir / "Financial_Summary.pdf"
    _create_synthetic_table_pdf(pdf_path)

    records = load_document(pdf_path, dataset_dir=tmp_path)

    assert len(records) == 1
    record = records[0]
    assert isinstance(record, Evidence)
    assert record.citation == "[DOC: Financial_Summary.pdf#p1]"
    assert record.metadata["has_tables"] is True

    expected_header = "Month | Tier | Payout_INR"
    expected_row1 = "2026-07 | Partner | 1506300"
    expected_row2 = "2026-08 | Affiliate | 835600"
    assert expected_header in record.content
    assert "--- | --- | ---" in record.content
    assert expected_row1 in record.content
    assert expected_row2 in record.content

    # Surrounding text preserved in reading order around the table.
    pre_idx = record.content.index("Monthly creator payout summary prior to table.")
    tbl_idx = record.content.index(expected_header)
    post_idx = record.content.index("Post-table reconciliation notes for Finance Ops.")
    assert pre_idx < tbl_idx < post_idx

    # Table cell values must not be duplicated outside the Markdown table.
    assert record.content.count("1506300") == 1
    assert record.content.count("835600") == 1


def test_load_pdf_table_detection_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If PyMuPDF find_tables raises, PDF loader falls back gracefully to plain-text extraction."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    pdf_path = docs_dir / "Fallback_Summary.pdf"
    _create_synthetic_table_pdf(pdf_path)

    def _broken_find_tables(self: pymupdf.Page, *args: object, **kwargs: object) -> object:
        raise RuntimeError("simulated table detection failure")

    monkeypatch.setattr(pymupdf.Page, "find_tables", _broken_find_tables)

    records = load_document(pdf_path, dataset_dir=tmp_path)

    assert len(records) == 1
    record = records[0]
    assert isinstance(record, Evidence)
    assert record.citation == "[DOC: Fallback_Summary.pdf#p1]"
    assert record.metadata["has_tables"] is False
    assert "Monthly creator payout summary prior to table." in record.content
    assert "1506300" in record.content
    assert "Post-table reconciliation notes for Finance Ops." in record.content


def test_load_pdf_table_cell_extraction_failure_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If cell extraction fails on a detected table, skip it and fall back to plain text."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    pdf_path = docs_dir / "Cell_Fallback.pdf"
    _create_synthetic_table_pdf(pdf_path)

    original_get_text = pymupdf.Page.get_text

    def _fail_on_cell_clip(self: pymupdf.Page, *args: object, **kwargs: object) -> object:
        if kwargs.get("clip") is not None:
            raise RuntimeError("simulated cell clip extraction failure")
        return original_get_text(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", _fail_on_cell_clip)

    records = load_document(pdf_path, dataset_dir=tmp_path)

    assert len(records) == 1
    record = records[0]
    assert isinstance(record, Evidence)
    assert record.citation == "[DOC: Cell_Fallback.pdf#p1]"
    assert record.metadata["has_tables"] is False
    assert "Monthly creator payout summary prior to table." in record.content
    assert "1506300" in record.content
    assert "Post-table reconciliation notes for Finance Ops." in record.content


def test_load_docx_visual_headings_table_order_and_headers(tmp_path: Path) -> None:
    """DOCX loader recognizes visual headings, preserves paragraph/table order, and keeps headers/footers."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    docx_path = docs_dir / "Partner_Guide.docx"
    _create_synthetic_docx(docx_path)

    records = load_document(docx_path, dataset_dir=tmp_path)

    assert len(records) == 3
    assert all(isinstance(r, Evidence) for r in records)

    # First section retains document header/footer metadata & prefix.
    assert records[0].citation == "[DOC: Partner_Guide.docx#synthetic-partner-governance-guide]"
    assert "DOC-SYN-001" in records[0].content
    assert records[0].metadata["document_headers"] == ["MWI Pvt. Ltd. | DOC-SYN-001 (v1.0)"]
    assert records[0].metadata["document_footers"] == ["Effective: 2026-08-01 | Page 1"]

    # Section 1 preserves paragraph -> table -> post-table paragraph ordering.
    sec1 = records[1]
    assert sec1.citation == "[DOC: Partner_Guide.docx#1-standard-revenue-split]"
    assert sec1.metadata["has_tables"] is True
    assert sec1.metadata["heading_path"] == [
        "Synthetic Partner Governance Guide",
        "1. Standard Revenue Split",
    ]
    pre_idx = sec1.content.index("Partners receive standard tier terms")
    tbl_idx = sec1.content.index("Partner | 70/30")
    post_idx = sec1.content.index("Post-table note under section 1.")
    assert pre_idx < tbl_idx < post_idx

    # Subsection 1.1 includes List Number item without misclassifying it as a heading.
    sec1_1 = records[2]
    assert sec1_1.citation == "[DOC: Partner_Guide.docx#1-1-override-approval-rules]"
    assert sec1_1.metadata["heading_path"] == [
        "Synthetic Partner Governance Guide",
        "1. Standard Revenue Split",
        "1.1 Override Approval Rules",
    ]
    assert "VP Sign-Off: Requires written approval" in sec1_1.content


def test_load_markdown_hierarchy_duplicate_slugs_and_code_fences(tmp_path: Path) -> None:
    """Markdown loader preserves heading_path, 1-based line ranges, and unique duplicate slugs."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    md_path = docs_dir / "runbook.md"
    md_path.write_text(
        "\n".join(
            [
                "# Runbook Title",
                "## Section A",
                "### Notes",
                "First notes body.",
                "```bash",
                "# Comment inside code block must not split section",
                "echo ok",
                "```",
                "## Section B",
                "### Notes",
                "Second notes body.",
            ]
        ),
        encoding="utf-8",
    )

    records = load_document(md_path, dataset_dir=tmp_path)

    assert len(records) == 2
    assert all(isinstance(r, Evidence) for r in records)

    first, second = records
    assert first.citation == "[DOC: runbook.md#notes]"
    assert first.metadata["heading_path"] == ["Runbook Title", "Section A", "Notes"]
    assert first.metadata["line_start"] == 3
    assert first.metadata["line_end"] == 8
    assert "# Comment inside code block" in first.content

    assert second.citation == "[DOC: runbook.md#notes-2]"
    assert second.evidence_id != first.evidence_id
    assert second.metadata["heading_path"] == ["Runbook Title", "Section B", "Notes"]
    assert second.metadata["line_start"] == 10
    assert second.metadata["line_end"] == 11


def test_load_txt_banners_line_ranges_and_ascii_tables(tmp_path: Path) -> None:
    """TXT loader preserves 1-based line ranges and keeps ASCII tables intact with headers."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    txt_path = docs_dir / "directory.txt"
    txt_path.write_text(
        "\n".join(
            [
                "========================================",
                "INTERNAL DIRECTORY",
                "========================================",
                "Version: 1.0",
                "========================================",
                "",
                "1. CONTACTS",
                "----------------------------------------",
                "Team    | Email",
                "--------+--------------------",
                "Legal   | legal@mwi.in",
                "Finance | finance@mwi.in",
                "========================================",
            ]
        ),
        encoding="utf-8",
    )

    records = load_document(txt_path, dataset_dir=tmp_path)

    assert len(records) == 2
    assert all(isinstance(r, Evidence) for r in records)

    banner, contacts = records
    assert banner.citation == "[DOC: directory.txt#L1-L5]"
    assert banner.metadata["line_start"] == 1
    assert banner.metadata["line_end"] == 5

    assert contacts.citation == "[DOC: directory.txt#L7-L13]"
    assert contacts.metadata["has_tables"] is True
    assert contacts.metadata["line_start"] == 7
    assert contacts.metadata["line_end"] == 13
    assert "Team    | Email" in contacts.content
    assert "Finance | finance@mwi.in" in contacts.content


def test_deterministic_ids_and_citations(tmp_path: Path) -> None:
    """Repeated loads produce identical evidence_id and citation values."""
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    md_path = docs_dir / "deterministic.md"
    md_path.write_text("# Policy\nDetails here.\n", encoding="utf-8")

    first = load_document(md_path, dataset_dir=tmp_path)
    second = load_document(md_path, dataset_dir=tmp_path)

    assert [(r.evidence_id, r.citation, r.source_record_id) for r in first] == [
        (r.evidence_id, r.citation, r.source_record_id) for r in second
    ]


def test_empty_unsupported_and_corrupt_files(tmp_path: Path) -> None:
    """Empty text/blank PDF returns []; unsupported or corrupt files raise DocumentLoadError."""
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n", encoding="utf-8")
    assert load_document(empty_txt, dataset_dir=tmp_path) == []

    empty_md = tmp_path / "empty.md"
    empty_md.write_text("", encoding="utf-8")
    assert load_document(empty_md, dataset_dir=tmp_path) == []

    blank_pdf = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(blank_pdf)
    doc.close()
    assert load_document(blank_pdf, dataset_dir=tmp_path) == []

    csv_file = tmp_path / "events.csv"
    csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document(csv_file, dataset_dir=tmp_path)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf")
    with pytest.raises(DocumentLoadError):
        load_document(corrupt_pdf, dataset_dir=tmp_path)

    corrupt_docx = tmp_path / "corrupt.docx"
    corrupt_docx.write_bytes(b"not a valid zip docx")
    with pytest.raises(DocumentLoadError):
        load_document(corrupt_docx, dataset_dir=tmp_path)

    with pytest.raises(DocumentLoadError, match="does not exist"):
        load_document(tmp_path / "missing.txt", dataset_dir=tmp_path)


def test_external_dataset_all_30_documents_integration() -> None:
    """Optional integration test: load all 30 MWI documents when external dataset is available."""
    docs_dir = _dataset_documents_dir()
    if docs_dir is None:
        pytest.skip("External dataset not present or inaccessible in current environment")

    dataset_root = docs_dir.parent
    files = sorted(docs_dir.iterdir())
    assert len(files) == 30

    total_records = 0
    for file_path in files:
        records = load_document(file_path, dataset_dir=dataset_root)
        assert records, f"Expected non-empty Evidence list for {file_path.name}"
        assert len({r.evidence_id for r in records}) == len(records)
        for record in records:
            assert isinstance(record, Evidence)
            assert record.source_type == SourceType.DOCUMENT
            assert record.source_file == f"documents/{file_path.name}"
            assert record.timestamp_utc is None
            assert record.citation.startswith(f"[DOC: {file_path.name}#")
            assert record.content.strip()
        total_records += len(records)

    assert total_records > 30
