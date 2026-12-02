from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import docx
import pymupdf
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.config import get_settings
from app.schemas.evidence import Evidence, SourceType

SUPPORTED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".md", ".txt"})

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S+")
_TXT_DIVIDER_RE = re.compile(r"^[=\-]{20,}$")
_TXT_TABLE_RULE_RE = re.compile(r"^[-+=]+(?:\+[-+=]+)+$")


class DocumentLoadError(Exception):
    """Raised when a document cannot be read, validated, or parsed."""


class _UniqueSlugger:
    """Generate deterministic unique URL-safe slugs within a single document."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def next_slug(self, text: str, fallback: str = "section") -> str:
        base = re.sub(r"[^a-z0-9]+", "-", text.lower().replace("`", "")).strip("-")
        if not base:
            base = fallback
        candidate = base
        suffix = 2
        while candidate in self._seen:
            candidate = f"{base}-{suffix}"
            suffix += 1
        self._seen.add(candidate)
        return candidate


@dataclass
class _SectionBuffer:
    """Mutable accumulator for building a single logical document section."""

    title: str
    heading_path: list[str]
    heading_level: int | None
    blocks: list[str] = field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None
    has_tables: bool = False


def load_document(
    path: Path | str,
    dataset_dir: Path | str | None = None,
) -> list[Evidence]:
    """Load a PDF, DOCX, Markdown, or TXT file into normalized Evidence records."""
    file_path = Path(path)
    if not file_path.exists():
        raise DocumentLoadError(f"Document does not exist: {file_path}")
    if not file_path.is_file():
        raise DocumentLoadError(f"Document path is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported document extension '{file_path.suffix}' for '{file_path.name}'"
        )

    source_file = _resolve_source_file(file_path, dataset_dir)

    if suffix == ".pdf":
        return _load_pdf(file_path, source_file)
    if suffix == ".docx":
        return _load_docx(file_path, source_file)
    if suffix == ".md":
        return _load_markdown(file_path, source_file)
    return _load_txt(file_path, source_file)


def _resolve_source_file(file_path: Path, dataset_dir: Path | str | None) -> str:
    """Resolve source_file relative to dataset_dir when available."""
    resolved_file = file_path.resolve()
    base_dir = Path(dataset_dir).resolve() if dataset_dir is not None else get_settings().resolved_dataset_dir
    try:
        return resolved_file.relative_to(base_dir).as_posix()
    except ValueError:
        parts = resolved_file.parts
        if "documents" in parts:
            idx = len(parts) - 1 - parts[::-1].index("documents")
            return Path(*parts[idx:]).as_posix()
        return file_path.name


def _read_utf8_text(path: Path) -> str:
    """Read UTF-8 text strictly, wrapping OS/decode failures in DocumentLoadError."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DocumentLoadError(f"Failed to read UTF-8 text from '{path}': {exc}") from exc


def _normalize_whitespace(text: str) -> str:
    """Collapse excessive blank lines while preserving line structure."""
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def _load_pdf(path: Path, source_file: str) -> list[Evidence]:
    """Extract 1-based page Evidence objects from a text PDF using PyMuPDF."""
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise DocumentLoadError(f"Failed to open PDF '{path}': {exc}") from exc

    records: list[Evidence] = []
    with doc:
        page_count = doc.page_count
        for page_number, page in enumerate(doc, start=1):
            try:
                content, has_tables = _extract_pdf_page_content(page)
            except Exception as exc:
                raise DocumentLoadError(
                    f"Failed to extract text from '{path}' page {page_number}: {exc}"
                ) from exc

            if not content:
                continue

            record_id = f"p{page_number}"
            records.append(
                Evidence(
                    evidence_id=f"doc:{source_file}:{record_id}",
                    source_type=SourceType.DOCUMENT,
                    source_file=source_file,
                    source_record_id=record_id,
                    content=content,
                    timestamp_utc=None,
                    citation=f"[DOC: {path.name}#p{page_number}]",
                    metadata={
                        "filename": path.name,
                        "format": "pdf",
                        "page": page_number,
                        "page_count": page_count,
                        "has_tables": has_tables,
                    },
                )
            )
    return records


def _extract_pdf_page_content(page: pymupdf.Page) -> tuple[str, bool]:
    """Extract PDF page text with table columns preserved and graceful plain-text fallback."""
    table_items = _extract_usable_pdf_tables(page)
    if not table_items:
        return _normalize_whitespace(page.get_text("text")), False

    table_rects = [rect for rect, _ in table_items]
    positioned_blocks: list[tuple[float, float, str]] = [
        (rect.y0, rect.x0, table_md) for rect, table_md in table_items
    ]
    positioned_blocks.extend(_extract_pdf_non_table_blocks(page, table_rects))
    positioned_blocks.sort(key=lambda item: (item[0], item[1]))

    combined = _normalize_whitespace("\n\n".join(text for _, _, text in positioned_blocks))
    if not combined:
        return _normalize_whitespace(page.get_text("text")), False
    return combined, True


def _extract_usable_pdf_tables(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    """Detect structured PDF tables via strict line geometry; return empty list on failure."""
    try:
        finder = page.find_tables(strategy="lines_strict")
        raw_tables = list(getattr(finder, "tables", []))
    except Exception:
        return []

    usable: list[tuple[pymupdf.Rect, str]] = []
    for table in raw_tables:
        if getattr(table, "row_count", 0) < 2 or getattr(table, "col_count", 0) < 2:
            continue
        try:
            formatted = _format_pdf_table(page, table)
            table_rect = pymupdf.Rect(table.bbox)
        except Exception:
            continue
        if not formatted:
            continue
        usable.append((table_rect, formatted))
    return usable


def _format_pdf_table(page: pymupdf.Page, table: object) -> str:
    """Extract cell text by bounding box and render a PDF table as pipe-delimited Markdown."""
    rows: list[list[str]] = []
    for row in getattr(table, "rows", []):
        cells: list[str] = []
        seen_cell_rects: set[tuple[float, float, float, float]] = set()
        for cell_bbox in getattr(row, "cells", []):
            if cell_bbox is None:
                cells.append("")
                continue
            bbox_key = tuple(cell_bbox)
            if bbox_key in seen_cell_rects:
                cells.append("")
                continue
            seen_cell_rects.add(bbox_key)
            cell_text = " ".join(page.get_text("text", clip=pymupdf.Rect(cell_bbox)).split())
            cells.append(cell_text)
        if any(cells):
            rows.append(cells)
    if len(rows) < 2:
        return ""
    return _format_pipe_table(rows)


def _extract_pdf_non_table_blocks(
    page: pymupdf.Page,
    table_rects: list[pymupdf.Rect],
) -> list[tuple[float, float, str]]:
    """Collect text blocks outside detected table bounding boxes without duplicating table text."""
    results: list[tuple[float, float, str]] = []
    for block in page.get_text("blocks"):
        if len(block) < 7 or block[6] != 0:
            continue
        x0, y0, x1, y1, raw_text = block[:5]
        block_rect = pymupdf.Rect(x0, y0, x1, y1)
        block_area = max(block_rect.get_area(), 1e-6)
        overlap_area = sum((block_rect & tr).get_area() for tr in table_rects)
        overlap_ratio = overlap_area / block_area

        if overlap_ratio >= 0.5:
            continue
        if overlap_ratio > 0.0:
            cleaned = _extract_lines_outside_rects(page, block_rect, table_rects)
        else:
            cleaned = _normalize_whitespace(raw_text)

        if cleaned:
            results.append((float(y0), float(x0), cleaned))
    return results


def _extract_lines_outside_rects(
    page: pymupdf.Page,
    clip_rect: pymupdf.Rect,
    excluded_rects: list[pymupdf.Rect],
) -> str:
    """Extract only lines inside clip_rect whose centers fall outside excluded_rects."""
    kept_lines: list[str] = []
    text_dict = page.get_text("dict", clip=clip_rect)
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            center = pymupdf.Point((lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0)
            if any(rect.contains(center) for rect in excluded_rects):
                continue
            line_text = "".join(span.get("text", "") for span in line.get("spans", [])).rstrip()
            if line_text.strip():
                kept_lines.append(line_text)
    return _normalize_whitespace("\n".join(kept_lines))


def _load_docx(path: Path, source_file: str) -> list[Evidence]:
    """Extract ordered section Evidence objects from a DOCX including tables and headers/footers."""
    try:
        doc = docx.Document(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Failed to open DOCX '{path}': {exc}") from exc

    headers, footers = _extract_docx_headers_footers(doc)
    heading_stack: list[tuple[int, str]] = []
    sections: list[_SectionBuffer] = []
    current: _SectionBuffer | None = None

    for block in _iter_docx_body_blocks(doc):
        if isinstance(block, Paragraph):
            text = _normalize_whitespace(block.text)
            if not text:
                continue

            heading = _detect_docx_heading(block, text)
            if heading is not None:
                level, title = heading
                if current is not None and current.blocks:
                    sections.append(current)
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current = _SectionBuffer(
                    title=title,
                    heading_path=[item[1] for item in heading_stack],
                    heading_level=level,
                    blocks=[title],
                )
                continue

            if current is None:
                current = _SectionBuffer(
                    title="Document Overview",
                    heading_path=["Document Overview"],
                    heading_level=None,
                )
            current.blocks.append(text)
        else:
            table_text = _format_docx_table(block)
            if not table_text:
                continue
            if current is None:
                current = _SectionBuffer(
                    title="Document Overview",
                    heading_path=["Document Overview"],
                    heading_level=None,
                )
            current.blocks.append(table_text)
            current.has_tables = True

    if current is not None and current.blocks:
        sections.append(current)

    if not sections and not headers and not footers:
        return []

    if not sections:
        sections.append(
            _SectionBuffer(
                title="Document Metadata",
                heading_path=["Document Metadata"],
                heading_level=None,
            )
        )

    header_footer_prefix = _format_header_footer_prefix(headers, footers)
    if header_footer_prefix:
        sections[0].blocks.insert(0, header_footer_prefix)

    slugger = _UniqueSlugger()
    records: list[Evidence] = []
    for index, section in enumerate(sections, start=1):
        content = _normalize_whitespace("\n\n".join(section.blocks))
        if not content:
            continue
        slug = slugger.next_slug(section.title, fallback=f"section-{index}")
        metadata: dict[str, object] = {
            "filename": path.name,
            "format": "docx",
            "section": section.title,
            "heading_path": section.heading_path,
            "heading_level": section.heading_level,
            "section_index": index,
            "has_tables": section.has_tables,
        }
        if headers:
            metadata["document_headers"] = headers
        if footers:
            metadata["document_footers"] = footers

        records.append(
            Evidence(
                evidence_id=f"doc:{source_file}:{slug}",
                source_type=SourceType.DOCUMENT,
                source_file=source_file,
                source_record_id=slug,
                content=content,
                timestamp_utc=None,
                citation=f"[DOC: {path.name}#{slug}]",
                metadata=metadata,
            )
        )
    return records


def _iter_docx_body_blocks(doc: DocxDocument) -> Iterable[Paragraph | Table]:
    """Yield Paragraph and Table objects in exact document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, doc)
        elif child.tag.endswith("}tbl"):
            yield Table(child, doc)


def _extract_docx_headers_footers(doc: DocxDocument) -> tuple[list[str], list[str]]:
    """Extract unique non-trivial header and footer lines across DOCX sections."""
    headers: list[str] = []
    footers: list[str] = []
    for section in doc.sections:
        for text in _collect_header_footer_part(section.header):
            if text not in headers:
                headers.append(text)
        for text in _collect_header_footer_part(section.footer):
            if text not in footers:
                footers.append(text)
    return headers, footers


def _collect_header_footer_part(part: object) -> list[str]:
    """Collect cleaned lines from a DOCX header/footer object, ignoring bare page-number labels."""
    lines: list[str] = []
    for para in getattr(part, "paragraphs", []):
        cleaned = re.sub(r"\s+", " ", para.text).strip()
        if not cleaned or re.fullmatch(r"(?:Page(?:\s+\d+(?:\s+of\s+\d+)?)?|\d+)", cleaned, re.I):
            continue
        lines.append(cleaned)
    for table in getattr(part, "tables", []):
        table_text = _format_docx_table(table)
        if table_text:
            lines.append(table_text)
    return lines


def _format_header_footer_prefix(headers: list[str], footers: list[str]) -> str:
    """Format meaningful DOCX header/footer lines so metadata remains searchable."""
    parts: list[str] = []
    if headers:
        parts.append("[Document Header] " + " | ".join(headers))
    if footers:
        parts.append("[Document Footer] " + " | ".join(footers))
    return "\n".join(parts)


def _detect_docx_heading(para: Paragraph, text: str) -> tuple[int, str] | None:
    """Detect DOCX headings from Word styles or visual formatting (size, bold, numbering)."""
    style_name = para.style.name if para.style is not None and para.style.name else ""
    style_match = re.match(r"^Heading\s+(\d+)$", style_name, re.I)
    if style_match:
        return int(style_match.group(1)), text

    # List items (e.g., ListNumber / ListBullet or XML numPr) often use bold lead-ins and are body items.
    if style_name.startswith("List") or para._p.find(f".//{qn('w:numPr')}") is not None:
        return None

    if len(text) > 160 or "\n" in text:
        return None

    non_empty_runs = [run for run in para.runs if run.text.strip()]
    if not non_empty_runs:
        return None

    all_bold = all(_is_run_bold(run) for run in non_empty_runs)
    if not all_bold:
        return None

    sizes_pt = [pt for run in non_empty_runs if (pt := _get_run_size_pt(run)) is not None]
    max_pt = max(sizes_pt) if sizes_pt else None

    if max_pt is not None:
        if max_pt >= 16.0:
            return 1, text
        if max_pt >= 12.5:
            return 2, text
        if max_pt >= 11.0 and (_NUMBERED_HEADING_RE.match(text) or not text.endswith(".")):
            return 3, text
        return None

    # Fallback when synthetic DOCX sets bold without explicit font sizes.
    num_match = _NUMBERED_HEADING_RE.match(text)
    if num_match and not text.endswith("."):
        depth = num_match.group(1).count(".") + 2
        return min(depth, 4), text
    return None


def _is_run_bold(run: object) -> bool:
    """Check whether a DOCX run is bold via python-docx or underlying XML."""
    if getattr(run, "bold", None) is True:
        return True
    r_pr = getattr(getattr(run, "_r", None), "rPr", None)
    if r_pr is None:
        return False
    b_el = r_pr.find(qn("w:b"))
    if b_el is None:
        return False
    val = b_el.get(qn("w:val"))
    return val not in {"0", "false", "False"}


def _get_run_size_pt(run: object) -> float | None:
    """Return font size in points for a DOCX run when explicitly set."""
    font = getattr(run, "font", None)
    if font is not None and font.size is not None:
        return float(font.size.pt)
    r_pr = getattr(getattr(run, "_r", None), "rPr", None)
    if r_pr is None:
        return None
    sz_el = r_pr.find(qn("w:sz"))
    if sz_el is None:
        return None
    val = sz_el.get(qn("w:val"))
    return int(val) / 2.0 if val is not None and val.isdigit() else None


def _format_docx_table(table: Table) -> str:
    """Render a DOCX table as pipe-delimited Markdown rows."""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    return _format_pipe_table(rows)


def _format_pipe_table(rows: list[list[str]]) -> str:
    """Format cleaned row cells as pipe-delimited Markdown."""
    lines = [" | ".join(rows[0])]
    if len(rows) > 1:
        lines.append(" | ".join("---" for _ in rows[0]))
        for row in rows[1:]:
            lines.append(" | ".join(row))
    return "\n".join(lines)


def _load_markdown(path: Path, source_file: str) -> list[Evidence]:
    """Parse ATX-headed Markdown into logical sections with 1-based line ranges."""
    raw_text = _read_utf8_text(path)
    if not raw_text.strip():
        return []

    lines = raw_text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[_SectionBuffer] = []
    current: _SectionBuffer | None = None
    in_fence = False

    for line_no, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence

        heading_match = None if in_fence else _ATX_HEADING_RE.match(line)
        if heading_match:
            if current is not None and _has_meaningful_body(current):
                sections.append(current)

            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))

            current = _SectionBuffer(
                title=title,
                heading_path=[item[1] for item in heading_stack],
                heading_level=level,
                blocks=[line],
                line_start=line_no,
                line_end=line_no,
            )
            continue

        if current is None:
            if not line.strip():
                continue
            current = _SectionBuffer(
                title="Preamble",
                heading_path=["Preamble"],
                heading_level=None,
                blocks=[line],
                line_start=line_no,
                line_end=line_no,
            )
        else:
            current.blocks.append(line)
            if line.strip():
                current.line_end = line_no

    if current is not None and _section_has_text(current):
        sections.append(current)

    slugger = _UniqueSlugger()
    records: list[Evidence] = []
    for index, section in enumerate(sections, start=1):
        content = _normalize_whitespace("\n".join(section.blocks))
        if not content:
            continue
        slug = slugger.next_slug(section.title, fallback=f"section-{index}")
        line_start = section.line_start or 1
        line_end = section.line_end or line_start
        records.append(
            Evidence(
                evidence_id=f"doc:{source_file}:{slug}",
                source_type=SourceType.DOCUMENT,
                source_file=source_file,
                source_record_id=slug,
                content=content,
                timestamp_utc=None,
                citation=f"[DOC: {path.name}#{slug}]",
                metadata={
                    "filename": path.name,
                    "format": "md",
                    "section": section.title,
                    "heading_path": section.heading_path,
                    "heading_level": section.heading_level,
                    "line_start": line_start,
                    "line_end": line_end,
                },
            )
        )
    return records


def _has_meaningful_body(section: _SectionBuffer) -> bool:
    """Return True when a Markdown section has body lines beyond its heading line."""
    return any(line.strip() for line in section.blocks[1:])


def _section_has_text(section: _SectionBuffer) -> bool:
    """Return True when any line in a section contains non-whitespace characters."""
    return any(line.strip() for line in section.blocks)


def _load_txt(path: Path, source_file: str) -> list[Evidence]:
    """Parse structured plain-text files preserving 1-based line ranges and ASCII tables."""
    raw_text = _read_utf8_text(path)
    if not raw_text.strip():
        return []

    lines = raw_text.splitlines()
    total = len(lines)
    sections: list[_SectionBuffer] = []
    current: _SectionBuffer | None = None
    i = 0

    while i < total:
        line = lines[i]
        stripped = line.strip()

        # Pattern 1: Fenced banner block (=== or --- wrapping header lines).
        if _TXT_DIVIDER_RE.match(stripped):
            close_idx = _find_txt_banner_close(lines, i)
            if close_idx is not None:
                if current is not None:
                    sections.append(current)
                banner_lines = lines[i : close_idx + 1]
                title = _first_non_divider_line(banner_lines) or f"Section L{i + 1}"
                current = _SectionBuffer(
                    title=title,
                    heading_path=[title],
                    heading_level=1,
                    blocks=list(banner_lines),
                    line_start=i + 1,
                    line_end=close_idx + 1,
                )
                i = close_idx + 1
                continue

        # Pattern 2: Title line underlined by === or --- (ignoring ASCII table rules,
        # indented/bullet lines, key-value metadata lines, and closing === rules at block ends).
        if (
            stripped
            and line == line.lstrip()
            and not stripped.startswith(("* ", "- "))
            and not re.match(r"^[A-Za-z0-9 /()_-]+\s{2,}:", stripped)
            and not _TXT_DIVIDER_RE.match(stripped)
            and "|" not in line
            and i + 1 < total
            and _TXT_DIVIDER_RE.match(lines[i + 1].strip())
            and i + 2 < total
            and not (lines[i + 1].strip().startswith("=") and not lines[i + 2].strip())
        ):
            if current is not None:
                sections.append(current)
            current = _SectionBuffer(
                title=stripped,
                heading_path=[stripped],
                heading_level=1,
                blocks=[line, lines[i + 1]],
                line_start=i + 1,
                line_end=i + 2,
            )
            i += 2
            continue

        if current is None:
            if not stripped:
                i += 1
                continue
            current = _SectionBuffer(
                title="Body",
                heading_path=["Body"],
                heading_level=None,
                blocks=[line],
                line_start=i + 1,
                line_end=i + 1,
            )
        else:
            current.blocks.append(line)
            if stripped:
                current.line_end = i + 1

        if _TXT_TABLE_RULE_RE.match(stripped) and current is not None:
            current.has_tables = True

        i += 1

    if current is not None:
        sections.append(current)

    records: list[Evidence] = []
    for section in sections:
        trimmed = _trim_section_lines(section.blocks, section.line_start or 1)
        if trimmed is None:
            continue
        content, line_start, line_end = trimmed
        has_tables = section.has_tables or any(
            _TXT_TABLE_RULE_RE.match(ln.strip()) for ln in content.splitlines()
        )
        record_id = f"L{line_start}-L{line_end}"
        records.append(
            Evidence(
                evidence_id=f"doc:{source_file}:{record_id}",
                source_type=SourceType.DOCUMENT,
                source_file=source_file,
                source_record_id=record_id,
                content=content,
                timestamp_utc=None,
                citation=f"[DOC: {path.name}#{record_id}]",
                metadata={
                    "filename": path.name,
                    "format": "txt",
                    "section": section.title,
                    "line_start": line_start,
                    "line_end": line_end,
                    "has_tables": has_tables,
                },
            )
        )
    return records


def _find_txt_banner_close(lines: list[str], start_idx: int, max_scan: int = 12) -> int | None:
    """Find closing divider line for a TXT fenced banner block."""
    limit = min(len(lines), start_idx + max_scan + 1)
    has_inner_text = False
    for idx in range(start_idx + 1, limit):
        stripped = lines[idx].strip()
        if not stripped:
            return None
        if _TXT_DIVIDER_RE.match(stripped):
            return idx if has_inner_text else None
        has_inner_text = True
    return None


def _first_non_divider_line(lines: list[str]) -> str | None:
    """Return the first non-empty, non-divider line from a TXT banner."""
    for line in lines:
        stripped = line.strip()
        if stripped and not _TXT_DIVIDER_RE.match(stripped):
            return stripped
    return None


def _trim_section_lines(
    raw_lines: list[str],
    initial_line_start: int,
) -> tuple[str, int, int] | None:
    """Trim leading and trailing blank lines while adjusting 1-based line offsets."""
    start_offset = 0
    end_offset = len(raw_lines) - 1
    while start_offset <= end_offset and not raw_lines[start_offset].strip():
        start_offset += 1
    while end_offset >= start_offset and not raw_lines[end_offset].strip():
        end_offset -= 1
    if start_offset > end_offset:
        return None
    sliced = [line.rstrip() for line in raw_lines[start_offset : end_offset + 1]]
    return "\n".join(sliced), initial_line_start + start_offset, initial_line_start + end_offset
