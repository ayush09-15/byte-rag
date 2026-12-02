from __future__ import annotations

import copy
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

from app.schemas.chunk import EvidenceChunk, SUPPORTED_CHUNK_SOURCE_TYPES
from app.schemas.evidence import Evidence, SourceType

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200

_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")
_MD_TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")


class ChunkingError(Exception):
    """Raised when Evidence records or chunking parameters fail validation."""


@dataclass(frozen=True)
class _ProseSegment:
    text: str


@dataclass(frozen=True)
class _TableSegment:
    header: str
    separator: str
    rows: list[str]

    @property
    def header_block(self) -> str:
        return f"{self.header}\n{self.separator}"

    @property
    def full_text(self) -> str:
        if not self.rows:
            return self.header_block
        return f"{self.header_block}\n" + "\n".join(self.rows)


@dataclass(frozen=True)
class _RawPiece:
    text: str
    allow_prefix: bool = True


def chunk_evidence(
    evidence: Evidence,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[EvidenceChunk]:
    """Split a semantic Evidence record into deterministic, citation-preserving chunks."""
    _validate_chunk_params(chunk_size, chunk_overlap)

    if evidence.source_type not in SUPPORTED_CHUNK_SOURCE_TYPES:
        raise ChunkingError(
            f"Source type '{evidence.source_type}' cannot be chunked for semantic retrieval "
            f"(evidence_id='{evidence.evidence_id}')"
        )

    cleaned_text = evidence.content.strip()
    if not cleaned_text:
        return []

    if len(cleaned_text) <= chunk_size:
        pieces = [cleaned_text]
    else:
        pieces = _chunk_long_evidence_text(
            evidence=evidence,
            cleaned_text=cleaned_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    total_chunks = len(pieces)
    chunks: list[EvidenceChunk] = []
    for index, piece in enumerate(pieces):
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{evidence.evidence_id}:c{index}",
                parent_evidence_id=evidence.evidence_id,
                source_type=evidence.source_type,
                source_file=evidence.source_file,
                source_record_id=evidence.source_record_id,
                chunk_index=index,
                total_chunks=total_chunks,
                content=piece,
                citation=evidence.citation,
                timestamp_utc=evidence.timestamp_utc,
                metadata=copy.deepcopy(evidence.metadata),
            )
        )
    return chunks


def chunk_evidences(
    evidences: Iterable[Evidence],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[EvidenceChunk]:
    """Chunk an iterable of semantic Evidence records in deterministic input order."""
    _validate_chunk_params(chunk_size, chunk_overlap)
    seen_evidence_ids: set[str] = set()
    results: list[EvidenceChunk] = []
    for item in evidences:
        if item.evidence_id in seen_evidence_ids:
            raise ChunkingError(
                f"Duplicate evidence_id '{item.evidence_id}' in chunk_evidences input"
            )
        seen_evidence_ids.add(item.evidence_id)
        results.extend(
            chunk_evidence(
                item,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return results


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk_size and chunk_overlap parameters."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ChunkingError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        raise ChunkingError(f"chunk_overlap must be a non-negative integer, got {chunk_overlap!r}")
    if chunk_overlap >= chunk_size:
        raise ChunkingError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
        )


def _chunk_long_evidence_text(
    *,
    evidence: Evidence,
    cleaned_text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Chunk multi-chunk Evidence text while preserving context prefixes and Markdown tables."""
    continuation_prefix = _build_bounded_context_prefix(evidence, chunk_size=chunk_size)
    prefix_overhead = len(continuation_prefix) + 2 if continuation_prefix else 0
    subsequent_budget = max(1, chunk_size - prefix_overhead)

    if evidence.source_type == SourceType.DOCUMENT:
        segments = _segment_markdown_tables(cleaned_text)
        raw_pieces = _pack_document_segments(
            segments=segments,
            chunk_size=chunk_size,
            subsequent_budget=subsequent_budget,
            chunk_overlap=chunk_overlap,
        )
    else:
        split_strs = _split_text(
            cleaned_text,
            first_chunk_size=chunk_size,
            next_chunk_size=subsequent_budget,
            chunk_overlap=chunk_overlap,
        )
        raw_pieces = [_RawPiece(text=part, allow_prefix=True) for part in split_strs]

    return _apply_context_prefixes(
        evidence=evidence,
        raw_pieces=raw_pieces,
        continuation_prefix=continuation_prefix,
        chunk_size=chunk_size,
    )


def _build_bounded_context_prefix(evidence: Evidence, *, chunk_size: int) -> str:
    """Build a compact metadata context prefix bounded to at most half of chunk_size."""
    max_prefix_len = (chunk_size // 2) - 2
    if max_prefix_len < 20:
        return ""

    if evidence.source_type == SourceType.EMAIL:
        parts = _collect_email_prefix_parts(evidence, is_attachment=False)
        label = "[Context]"
    elif evidence.source_type == SourceType.EMAIL_ATTACHMENT:
        parts = _collect_email_prefix_parts(evidence, is_attachment=True)
        label = "[Context]"
    elif evidence.source_type == SourceType.DOCUMENT:
        parts = _collect_document_prefix_parts(evidence)
        label = "[Section]"
    else:
        return ""

    if not parts:
        return ""

    return _fit_prefix_parts(label, parts, max_len=max_prefix_len)


def _collect_email_prefix_parts(evidence: Evidence, *, is_attachment: bool) -> list[str]:
    """Collect ordered compact metadata parts for EMAIL or EMAIL_ATTACHMENT without inventing fields."""
    meta = evidence.metadata
    parts: list[str] = []

    if is_attachment:
        parent_id = _non_empty_str(meta.get("parent_email_id"))
        filename = _non_empty_str(meta.get("filename"))
        if parent_id:
            parts.append(f"Email: {parent_id}")
        if filename:
            parts.append(f"Attachment: {filename}")

    subject = _non_empty_str(meta.get("subject"))
    sender = _non_empty_str(meta.get("sender"))
    if subject:
        parts.append(f"Subject: {subject}")
    if sender:
        parts.append(f"From: {sender}")

    if evidence.timestamp_utc is not None:
        parts.append(f"Timestamp (UTC): {_format_utc_iso(evidence.timestamp_utc)}")

    if not is_attachment and not subject and not sender:
        email_id = _non_empty_str(meta.get("email_id"))
        if email_id:
            parts.append(f"Email: {email_id}")

    return parts


def _collect_document_prefix_parts(evidence: Evidence) -> list[str]:
    """Collect heading_path or section metadata for DOCUMENT evidence when available."""
    meta = evidence.metadata
    raw_path = meta.get("heading_path")
    if isinstance(raw_path, list):
        cleaned_items = [item.strip() for item in raw_path if isinstance(item, str) and item.strip()]
        if cleaned_items:
            return [" > ".join(cleaned_items)]

    section = _non_empty_str(meta.get("section"))
    if section:
        return [section]
    return []


def _fit_prefix_parts(label: str, parts: list[str], *, max_len: int) -> str:
    """Assemble prefix parts within max_len, dropping trailing fields or truncating cleanly."""
    candidate_parts = list(parts)
    while candidate_parts:
        candidate = f"{label} {' | '.join(candidate_parts)}"
        if len(candidate) <= max_len:
            return candidate
        if len(candidate_parts) > 1:
            candidate_parts.pop()
            continue
        # Single remaining part exceeds max_len: truncate with ellipsis cleanly.
        available = max_len - len(label) - 4  # space + "..."
        if available <= 8:
            return ""
        return f"{label} {candidate_parts[0][:available].rstrip()}..."
    return ""


def _apply_context_prefixes(
    *,
    evidence: Evidence,
    raw_pieces: list[_RawPiece],
    continuation_prefix: str,
    chunk_size: int,
) -> list[str]:
    """Prepend bounded context prefixes to subsequent chunks when non-redundant."""
    if not continuation_prefix or len(raw_pieces) <= 1:
        return [piece.text for piece in raw_pieces]

    leaf_heading = _document_leaf_heading(evidence) if evidence.source_type == SourceType.DOCUMENT else None
    rendered: list[str] = []

    for index, piece in enumerate(raw_pieces):
        if index == 0 or not piece.allow_prefix:
            rendered.append(piece.text)
            continue

        if leaf_heading and _chunk_contains_heading(piece.text, leaf_heading):
            rendered.append(piece.text)
            continue

        with_prefix = f"{continuation_prefix}\n\n{piece.text}"
        if len(with_prefix) <= chunk_size:
            rendered.append(with_prefix)
        else:
            rendered.append(piece.text)
    return rendered


def _document_leaf_heading(evidence: Evidence) -> str | None:
    """Return the deepest heading title from DOCUMENT metadata if present."""
    raw_path = evidence.metadata.get("heading_path")
    if isinstance(raw_path, list):
        cleaned = [item.strip() for item in raw_path if isinstance(item, str) and item.strip()]
        if cleaned:
            return cleaned[-1]
    return _non_empty_str(evidence.metadata.get("section"))


def _chunk_contains_heading(chunk_text: str, heading: str) -> bool:
    """Return True if the chunk already includes the heading text."""
    normalized_heading = re.sub(r"\s+", " ", heading.strip()).lower()
    if not normalized_heading:
        return False
    normalized_chunk = re.sub(r"\s+", " ", chunk_text).lower()
    return normalized_heading in normalized_chunk


def _segment_markdown_tables(text: str) -> list[_ProseSegment | _TableSegment]:
    """Split text into alternating prose segments and pipe-delimited Markdown table segments."""
    lines = text.splitlines()
    total = len(lines)
    segments: list[_ProseSegment | _TableSegment] = []
    prose_lines: list[str] = []
    i = 0

    while i < total:
        if (
            i + 1 < total
            and "|" in lines[i]
            and not _is_md_table_separator(lines[i])
            and _is_md_table_separator(lines[i + 1])
        ):
            if prose_lines:
                prose_text = "\n".join(prose_lines).strip()
                if prose_text:
                    segments.append(_ProseSegment(text=prose_text))
                prose_lines = []

            header = lines[i].rstrip()
            separator = lines[i + 1].rstrip()
            i += 2
            data_rows: list[str] = []
            while i < total:
                candidate = lines[i]
                if not candidate.strip() or "|" not in candidate or _is_md_table_separator(candidate):
                    break
                data_rows.append(candidate.rstrip())
                i += 1
            segments.append(_TableSegment(header=header, separator=separator, rows=data_rows))
            continue

        prose_lines.append(lines[i])
        i += 1

    if prose_lines:
        prose_text = "\n".join(prose_lines).strip()
        if prose_text:
            segments.append(_ProseSegment(text=prose_text))

    return segments


def _is_md_table_separator(line: str) -> bool:
    """Return True when a line matches a Markdown table header separator (e.g. --- | ---)."""
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    return bool(cells) and all(bool(_MD_TABLE_SEP_CELL_RE.match(cell)) for cell in cells)


def _pack_document_segments(
    *,
    segments: list[_ProseSegment | _TableSegment],
    chunk_size: int,
    subsequent_budget: int,
    chunk_overlap: int,
) -> list[_RawPiece]:
    """Pack prose and table segments into chunks, repeating headers on multi-chunk tables."""
    pieces: list[_RawPiece] = []
    current_parts: list[str] = []
    current_len = 0

    def active_budget() -> int:
        return chunk_size if not pieces else subsequent_budget

    def flush_current() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            pieces.append(_RawPiece(text="\n\n".join(current_parts), allow_prefix=True))
            current_parts = []
            current_len = 0

    for segment in segments:
        if isinstance(segment, _ProseSegment):
            budget = active_budget()
            if current_parts and current_len + 2 + len(segment.text) <= budget:
                current_parts.append(segment.text)
                current_len += 2 + len(segment.text)
                continue

            flush_current()
            budget = active_budget()
            if len(segment.text) <= budget:
                current_parts = [segment.text]
                current_len = len(segment.text)
            else:
                split_parts = _split_text(
                    segment.text,
                    first_chunk_size=budget,
                    next_chunk_size=subsequent_budget,
                    chunk_overlap=chunk_overlap,
                )
                pieces.extend(_RawPiece(text=part, allow_prefix=True) for part in split_parts)
            continue

        # _TableSegment
        full_table = segment.full_text
        budget = active_budget()
        if current_parts and current_len + 2 + len(full_table) <= budget:
            current_parts.append(full_table)
            current_len += 2 + len(full_table)
            continue

        # If current prose fits alongside the table header + first row, start table in current chunk.
        if (
            current_parts
            and segment.rows
            and current_len + 2 + len(segment.header_block) + 1 + len(segment.rows[0]) <= budget
        ):
            table_chunk_lines = [segment.header, segment.separator]
            used = current_len + 2 + len(segment.header_block)
            consumed = 0
            for row in segment.rows:
                if used + 1 + len(row) <= budget:
                    table_chunk_lines.append(row)
                    used += 1 + len(row)
                    consumed += 1
                else:
                    break
            current_parts.append("\n".join(table_chunk_lines))
            flush_current()
            remaining_rows = segment.rows[consumed:]
            if remaining_rows:
                pieces.extend(
                    _split_table_rows(
                        header=segment.header,
                        separator=segment.separator,
                        rows=remaining_rows,
                        chunk_size=chunk_size,
                        subsequent_budget=subsequent_budget,
                        is_first_chunk=False,
                    )
                )
            continue

        flush_current()
        if not segment.rows:
            if len(full_table) <= active_budget():
                current_parts = [full_table]
                current_len = len(full_table)
            else:
                for part in _split_text(
                    full_table,
                    first_chunk_size=chunk_size,
                    next_chunk_size=chunk_size,
                    chunk_overlap=0,
                ):
                    pieces.append(_RawPiece(text=part, allow_prefix=False))
            continue

        pieces.extend(
            _split_table_rows(
                header=segment.header,
                separator=segment.separator,
                rows=segment.rows,
                chunk_size=chunk_size,
                subsequent_budget=subsequent_budget,
                is_first_chunk=(len(pieces) == 0),
            )
        )

    flush_current()
    return pieces


def _split_table_rows(
    *,
    header: str,
    separator: str,
    rows: list[str],
    chunk_size: int,
    subsequent_budget: int,
    is_first_chunk: bool,
) -> list[_RawPiece]:
    """Split a Markdown table across chunks, repeating header + separator safely."""
    header_block = f"{header}\n{separator}"
    header_len = len(header_block)

    # Determine whether header_block fits within chunk_size (with or without prefix).
    if header_len >= chunk_size:
        # Table header itself exceeds chunk_size: deterministic text fallback without corruption.
        fallback_text = f"{header_block}\n" + "\n".join(rows)
        return [
            _RawPiece(text=part, allow_prefix=False)
            for part in _split_text(
                fallback_text,
                first_chunk_size=chunk_size,
                next_chunk_size=chunk_size,
                chunk_overlap=0,
            )
        ]

    results: list[_RawPiece] = []
    idx = 0
    total_rows = len(rows)

    while idx < total_rows:
        use_prefix = not (is_first_chunk and not results)
        budget = subsequent_budget if use_prefix else chunk_size

        # If prefix leaves no room for header + current row, omit optional prefix to keep table intact.
        row = rows[idx]
        if header_len + 1 + len(row) > budget:
            if header_len + 1 + len(row) <= chunk_size:
                use_prefix = False
                budget = chunk_size
            else:
                # Single data row + header exceeds chunk_size: split this oversized row cleanly.
                oversized_block = f"{header_block}\n{row}"
                for part in _split_text(
                    oversized_block,
                    first_chunk_size=chunk_size,
                    next_chunk_size=chunk_size,
                    chunk_overlap=0,
                ):
                    results.append(_RawPiece(text=part, allow_prefix=False))
                idx += 1
                continue

        chunk_lines = [header, separator]
        chunk_len = header_len
        while idx < total_rows:
            candidate_row = rows[idx]
            if chunk_len + 1 + len(candidate_row) <= budget:
                chunk_lines.append(candidate_row)
                chunk_len += 1 + len(candidate_row)
                idx += 1
            else:
                break

        results.append(_RawPiece(text="\n".join(chunk_lines), allow_prefix=use_prefix))

    return results


def _split_text(
    text: str,
    *,
    first_chunk_size: int,
    next_chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text deterministically along paragraph, line, sentence, or word boundaries."""
    n = len(text)
    if n <= first_chunk_size:
        return [text]

    pieces: list[str] = []
    start = 0

    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break

        budget = first_chunk_size if not pieces else next_chunk_size
        if n - start <= budget:
            tail = text[start:].strip()
            if tail:
                pieces.append(tail)
            break

        window_end = start + budget
        end = _find_split_boundary(text, start, window_end)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        effective_overlap = min(chunk_overlap, max(0, next_chunk_size - 1))
        if effective_overlap == 0:
            next_start = end
        else:
            raw_overlap = max(start + 1, end - effective_overlap)
            next_start = _align_to_word_start(text, raw_overlap, end)

        start = max(next_start, start + 1)

    return pieces


def _find_split_boundary(text: str, start: int, window_end: int) -> int:
    """Choose the cleanest boundary <= window_end, avoiding mid-word splits whenever possible."""
    min_preferred = start + max(1, (window_end - start) // 3)
    search_end = min(len(text), window_end + 1)
    window = text[start:search_end]

    # 1. Paragraph break
    para_idx = window.rfind("\n\n", min_preferred - start)
    if para_idx != -1:
        return start + para_idx

    # 2. Newline break
    nl_idx = window.rfind("\n", min_preferred - start)
    if nl_idx != -1:
        return start + nl_idx

    # 3. Sentence punctuation followed by whitespace
    sentence_split: int | None = None
    for match in _SENTENCE_END_RE.finditer(window):
        candidate = start + match.start() + 1
        if min_preferred <= candidate <= window_end:
            sentence_split = candidate
    if sentence_split is not None:
        return sentence_split

    # 4. Word boundary (any whitespace inside window)
    for pos in range(min(window_end, len(text)), start, -1):
        if pos < len(text) and text[pos].isspace():
            return pos
        if text[pos - 1].isspace():
            return pos - 1

    # 5. Unbroken token fallback
    return window_end


def _align_to_word_start(text: str, candidate: int, limit: int) -> int:
    """Advance candidate forward to the start of a whole word before limit if mid-word."""
    if candidate <= 0 or candidate >= limit:
        return candidate
    if text[candidate].isspace() or text[candidate - 1].isspace():
        return candidate

    pos = candidate
    while pos < limit and not text[pos].isspace():
        pos += 1
    while pos < limit and text[pos].isspace():
        pos += 1
    return pos if pos < limit else candidate


def _non_empty_str(value: object) -> str | None:
    """Return stripped string if value is a non-empty string, else None."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as an ISO-8601 UTC string ending in Z."""
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


__all__ = [
    "ChunkingError",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "EvidenceChunk",
    "SUPPORTED_CHUNK_SOURCE_TYPES",
    "chunk_evidence",
    "chunk_evidences",
]
