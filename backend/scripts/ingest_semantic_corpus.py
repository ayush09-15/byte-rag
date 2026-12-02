"""CLI runner for BYTE's semantic corpus indexing pipeline."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.embeddings.gemini import EmbeddingError  # noqa: E402
from app.embeddings.pipeline import (  # noqa: E402
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_INTER_BATCH_DELAY_SECONDS,
    DEFAULT_MAX_BACKOFF_SECONDS,
    DEFAULT_MAX_RETRY_AFTER_SECONDS,
    DEFAULT_MAX_RETRIES,
    BatchFailure,
    EmbeddingPipelineError,
)
from app.ingestion.chunking import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingError,
)
from app.ingestion.semantic import SemanticIngestionError  # noqa: E402
from app.vectorstore.indexing import (  # noqa: E402
    DEFAULT_EMBEDDING_PROVIDER,
    SUPPORTED_EMBEDDING_PROVIDERS,
    SemanticIndexingError,
    SemanticIndexResult,
    index_semantic_corpus,
)
from app.vectorstore.pinecone_store import (  # noqa: E402
    DEFAULT_UPSERT_BATCH_SIZE,
    PineconeStoreError,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load, chunk, embed, and upsert semantic MWI evidence into Pinecone.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional override for dataset root directory (defaults to Settings.resolved_dataset_dir).",
    )
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_EMBEDDING_PROVIDERS,
        default=DEFAULT_EMBEDDING_PROVIDER,
        help=f"Embedding provider to use (default: {DEFAULT_EMBEDDING_PROVIDER}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and chunk semantic evidence locally without calling Gemini or Pinecone.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow Pinecone upsert to proceed with succeeded chunks if any embedding batch fails.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Maximum characters per chunk (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Overlapping characters between chunks (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=DEFAULT_EMBEDDING_BATCH_SIZE,
        help=f"Chunks per Gemini embedding request (default: {DEFAULT_EMBEDDING_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--upsert-batch-size",
        type=int,
        default=DEFAULT_UPSERT_BATCH_SIZE,
        help=f"Vectors per Pinecone upsert request (default: {DEFAULT_UPSERT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Max retries for transient Gemini embedding failures (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--max-backoff",
        type=float,
        default=DEFAULT_MAX_BACKOFF_SECONDS,
        help=f"Maximum total local retry backoff in seconds, including jitter (default: {DEFAULT_MAX_BACKOFF_SECONDS}).",
    )
    parser.add_argument(
        "--max-retry-after",
        type=float,
        default=DEFAULT_MAX_RETRY_AFTER_SECONDS,
        help=(
            "Maximum accepted server retry delay in seconds before deferring the batch "
            f"(default: {DEFAULT_MAX_RETRY_AFTER_SECONDS})."
        ),
    )
    parser.add_argument(
        "--inter-batch-delay",
        type=float,
        default=DEFAULT_INTER_BATCH_DELAY_SECONDS,
        help=f"Delay in seconds between consecutive embedding batches (default: {DEFAULT_INTER_BATCH_DELAY_SECONDS}).",
    )
    return parser


MAX_FAILED_CHUNK_ID_PREVIEW = 20
MAX_BATCH_FAILURE_PREVIEW = 20


def _print_counts(heading: str, total: int, counts_by_source: dict[str, int]) -> None:
    print(f"{heading}: {total}")
    for source_type, count in counts_by_source.items():
        print(f"  - {source_type}: {count}")


def _print_failed_chunk_ids(
    failed_chunk_ids: Sequence[str],
    *,
    limit: int = MAX_FAILED_CHUNK_ID_PREVIEW,
    stream=sys.stdout,
) -> None:
    if not failed_chunk_ids:
        return
    preview = ", ".join(failed_chunk_ids[:limit])
    omitted = len(failed_chunk_ids) - limit
    if omitted > 0:
        print(
            f"Failed embedding chunk IDs: {preview} ({omitted} more omitted)",
            file=stream,
        )
    else:
        print(f"Failed embedding chunk IDs: {preview}", file=stream)


def _print_batch_failures(
    batch_failures: Sequence[BatchFailure],
    *,
    limit: int = MAX_BATCH_FAILURE_PREVIEW,
    stream=sys.stdout,
) -> None:
    if not batch_failures:
        return
    print("Failed batch details:", file=stream)
    for failure in batch_failures[:limit]:
        parts = [
            f"chunks={len(failure.chunk_ids)}",
            f"error_type={failure.error_type}",
        ]
        if failure.status_code is not None:
            parts.append(f"status={failure.status_code}")
        parts.extend(
            [
                f"retryable={failure.retryable}",
                f"attempts={failure.attempts}",
                f"message={' '.join(failure.message.splitlines())}",
            ]
        )
        print(
            f"  - Batch {failure.batch_index + 1}: {', '.join(parts)}",
            file=stream,
        )
    omitted = len(batch_failures) - limit
    if omitted > 0:
        print(f"  ... ({omitted} more failed batch(es) omitted)", file=stream)


def _print_report(result: SemanticIndexResult) -> None:
    mode = "dry-run" if result.dry_run else "live"
    print(f"Semantic indexing completed ({mode})")
    print(f"Dataset directory: {result.dataset_dir}")
    print(f"Embedding provider: {result.provider_name}")
    print(f"Target Pinecone index: {result.index_name}")
    print(f"Target Pinecone namespace: {result.namespace}")
    _print_counts("Semantic Evidence loaded", result.evidence_count, result.evidence_counts_by_source)
    _print_counts("Semantic EvidenceChunks generated", result.chunk_count, result.chunk_counts_by_source)

    if result.embedding_result is not None:
        emb = result.embedding_result
        print(
            "Embedding summary: "
            f"embedded={len(emb.embeddings)}/{emb.total_chunks}, "
            f"batches={emb.successful_batches}/{emb.total_batches} succeeded, "
            f"failed_chunks={len(emb.failed_chunk_ids)}"
        )
        _print_failed_chunk_ids(emb.failed_chunk_ids, limit=10, stream=sys.stdout)
        _print_batch_failures(
            emb.batch_failures,
            limit=MAX_BATCH_FAILURE_PREVIEW,
            stream=sys.stdout,
        )

    if result.upsert_result is not None:
        ups = result.upsert_result
        print(
            "Pinecone upsert summary: "
            f"upserted={ups.upserted_count}/{ups.total_chunks}, "
            f"batches={ups.batch_count}, "
            f"skipped_chunks={len(ups.skipped_chunk_ids)}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    def _on_progress(completed: int, total: int) -> None:
        print(f"Embedding progress: batch {completed}/{total}")

    try:
        result = index_semantic_corpus(
            dataset_dir=args.dataset_dir,
            provider_name=args.provider,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_batch_size=args.embedding_batch_size,
            upsert_batch_size=args.upsert_batch_size,
            max_retries=args.max_retries,
            max_backoff_seconds=args.max_backoff,
            max_retry_after_seconds=args.max_retry_after,
            inter_batch_delay_seconds=args.inter_batch_delay,
            skip_failed=args.allow_partial,
            dry_run=args.dry_run,
            on_embedding_progress=None if args.dry_run else _on_progress,
        )
    except (
        SemanticIndexingError,
        SemanticIngestionError,
        ChunkingError,
        EmbeddingError,
        EmbeddingPipelineError,
        PineconeStoreError,
    ) as exc:
        print("Semantic indexing: FAILED", file=sys.stderr)
        print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        if isinstance(exc, SemanticIndexingError) and exc.embedding_result is not None:
            emb = exc.embedding_result
            print(
                f"Failed chunks: {len(emb.failed_chunk_ids)} "
                f"(failed batches: {emb.failed_batches}/{emb.total_batches})",
                file=sys.stderr,
            )
            _print_failed_chunk_ids(
                emb.failed_chunk_ids,
                limit=MAX_FAILED_CHUNK_ID_PREVIEW,
                stream=sys.stderr,
            )
            _print_batch_failures(
                emb.batch_failures,
                limit=MAX_BATCH_FAILURE_PREVIEW,
                stream=sys.stderr,
            )
        return 1
    except Exception as exc:  # noqa: BLE001
        print("Semantic indexing: FAILED", file=sys.stderr)
        print(
            f"Error ({type(exc).__name__}): Unexpected failure during semantic indexing.",
            file=sys.stderr,
        )
        return 1

    _print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
