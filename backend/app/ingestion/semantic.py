from __future__ import annotations

from pathlib import Path

from app.core.config import get_settings
from app.ingestion.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_evidences,
)
from app.ingestion.loaders.documents import SUPPORTED_DOCUMENT_EXTENSIONS, load_document
from app.ingestion.loaders.emails import load_emails
from app.ingestion.loaders.slack import load_slack_messages
from app.schemas.chunk import EvidenceChunk, SUPPORTED_CHUNK_SOURCE_TYPES
from app.schemas.evidence import Evidence


class SemanticIngestionError(Exception):
    """Raised when required semantic dataset directories or files are missing or invalid."""


def load_semantic_evidences(dataset_dir: Path | str | None = None) -> list[Evidence]:
    """Load all semantic Evidence records (documents, emails/attachments, Slack) deterministically."""
    dataset_root = _resolve_dataset_root(dataset_dir)
    documents_dir, emails_file, attachments_dir, messages_file, users_file, channels_file = (
        _validate_dataset_layout(dataset_root)
    )

    doc_files = sorted(
        (
            path
            for path in documents_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS
        ),
        key=lambda path: path.name,
    )

    combined: list[Evidence] = []
    for doc_path in doc_files:
        combined.extend(
            _filter_semantic_records(load_document(doc_path, dataset_dir=dataset_root))
        )

    combined.extend(
        _filter_semantic_records(
            load_emails(emails_file, attachments_dir=attachments_dir)
        )
    )
    combined.extend(
        _filter_semantic_records(
            load_slack_messages(
                messages_file,
                users_path=users_file,
                channels_path=channels_file,
            )
        )
    )
    return combined


def load_and_chunk_semantic_evidences(
    dataset_dir: Path | str | None = None,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[EvidenceChunk]:
    """Load all semantic Evidence records and convert them into deterministic EvidenceChunk records."""
    evidences = load_semantic_evidences(dataset_dir=dataset_dir)
    return chunk_evidences(
        evidences,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def _resolve_dataset_root(dataset_dir: Path | str | None) -> Path:
    if dataset_dir is None:
        return get_settings().resolved_dataset_dir
    if isinstance(dataset_dir, str) and not dataset_dir.strip():
        raise SemanticIngestionError("dataset_dir must not be empty or whitespace-only.")
    return Path(dataset_dir).resolve()


def _validate_dataset_layout(
    dataset_root: Path,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    if not dataset_root.exists() or not dataset_root.is_dir():
        raise SemanticIngestionError(
            f"Semantic dataset directory does not exist or is not a directory: {dataset_root}"
        )

    documents_dir = dataset_root / "documents"
    if not documents_dir.exists() or not documents_dir.is_dir():
        raise SemanticIngestionError(
            f"Required documents directory not found: {documents_dir}"
        )

    emails_dir = dataset_root / "emails"
    if not emails_dir.exists() or not emails_dir.is_dir():
        raise SemanticIngestionError(
            f"Required emails directory not found: {emails_dir}"
        )

    emails_file = emails_dir / "emails.json"
    if not emails_file.exists() or not emails_file.is_file():
        raise SemanticIngestionError(
            f"Required emails file not found: {emails_file}"
        )

    attachments_dir = emails_dir / "attachments"

    slack_dir = dataset_root / "slack"
    if not slack_dir.exists() or not slack_dir.is_dir():
        raise SemanticIngestionError(
            f"Required slack directory not found: {slack_dir}"
        )

    messages_file = slack_dir / "messages.json"
    users_file = slack_dir / "users.json"
    channels_file = slack_dir / "channels.json"
    for required_file in (messages_file, users_file, channels_file):
        if not required_file.exists() or not required_file.is_file():
            raise SemanticIngestionError(
                f"Required slack file not found: {required_file}"
            )

    return (
        documents_dir,
        emails_file,
        attachments_dir,
        messages_file,
        users_file,
        channels_file,
    )


def _filter_semantic_records(records: list[Evidence]) -> list[Evidence]:
    return [
        record
        for record in records
        if record.source_type in SUPPORTED_CHUNK_SOURCE_TYPES
    ]
