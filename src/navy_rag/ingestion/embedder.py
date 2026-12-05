"""ChromaDB vector store client and batch embedding management."""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from collections.abc import Sequence

import chromadb
from chromadb.errors import ChromaError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from navy_rag.config import settings

logger = logging.getLogger(__name__)

_EMBEDDINGS_CACHE: dict[str, Embeddings] = {}
_VECTORSTORE_CACHE: dict[str, Chroma] = {}
_CLIENT_CACHE: chromadb.PersistentClient | None = None
# Stay below SQLite's bind-parameter limit when querying or deleting explicit chunk IDs.
_CHROMA_ID_BATCH_SIZE = 500


def clear_vectorstore_cache() -> None:
    """Clear cached vector store, client, embeddings, and BM25 index instances."""
    global _CLIENT_CACHE
    from navy_rag.retrieval.hybrid import clear_bm25_cache

    _VECTORSTORE_CACHE.clear()
    _EMBEDDINGS_CACHE.clear()
    _CLIENT_CACHE = None
    clear_bm25_cache()


def _build_embeddings() -> Embeddings:
    cache_key = f"{settings.embedding_provider}_{settings.embedding_model}"
    if cache_key in _EMBEDDINGS_CACHE:
        return _EMBEDDINGS_CACHE[cache_key]

    if settings.embedding_provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        inst = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
        )
    elif settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        inst = OpenAIEmbeddings(model=settings.embedding_model)
    elif settings.embedding_provider == "huggingface":
        from langchain_community.embeddings import HuggingFaceEmbeddings

        inst = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    else:
        raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")

    _EMBEDDINGS_CACHE[cache_key] = inst
    return inst


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a cached Chroma PersistentClient bound to the configured directory."""
    global _CLIENT_CACHE
    if _CLIENT_CACHE is not None:
        return _CLIENT_CACHE

    settings.chroma_db_dir.mkdir(parents=True, exist_ok=True)
    _CLIENT_CACHE = chromadb.PersistentClient(path=str(settings.chroma_db_dir))
    return _CLIENT_CACHE


def get_chroma_collection(name: str | None = None) -> chromadb.Collection:
    """Return the active Chroma collection instance directly from the client."""
    client = get_chroma_client()
    return client.get_or_create_collection(name=name or settings.chroma_collection)


def get_vectorstore() -> Chroma:
    """Return a cached Chroma client bound to the configured persistent directory."""
    cache_key = f"{settings.chroma_db_dir}_{settings.chroma_collection}"
    if cache_key in _VECTORSTORE_CACHE:
        return _VECTORSTORE_CACHE[cache_key]

    client = get_chroma_client()
    embeddings = _build_embeddings()
    store = Chroma(
        client=client,
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
    )
    _VECTORSTORE_CACHE[cache_key] = store
    return store


def generate_chunk_id(chunk: Document, *, generation: str | None = None) -> str:
    """Generate deterministic versioned chunk ID, optionally scoped to an ingest generation."""
    doc_id = chunk.metadata.get("doc_id") or "doc"
    raw_rev = chunk.metadata.get("revision")
    rev = "0" if (not raw_rev or raw_rev == "BASE") else str(raw_rev)
    change = int(chunk.metadata.get("change", 0))
    chunk_index = int(chunk.metadata.get("chunk_index", 0))
    base_id = f"{doc_id}_rev{rev}_ch{change}_{chunk_index:04d}"
    return f"{base_id}_{generation}" if generation else base_id


def get_ingested_chunk_ids(
    filename: str,
    collection: chromadb.Collection | None = None,
) -> list[str]:
    """Return stored chunk IDs associated with a specific filename."""
    col = collection if collection is not None else get_chroma_collection()
    records = col.get(where={"filename": filename}, include=[])
    return list(records.get("ids") or [])


def get_ingested_chunk_count(
    filename: str,
    collection: chromadb.Collection | None = None,
) -> int:
    """Count stored chunks associated with a specific filename."""
    return len(get_ingested_chunk_ids(filename, collection=collection))


def get_ingested_file_sha256(
    filename: str,
    collection: chromadb.Collection | None = None,
) -> str | None:
    """Retrieve stored file SHA-256 digest for an ingested document."""
    col = collection if collection is not None else get_chroma_collection()
    records = col.get(where={"filename": filename}, limit=1, include=["metadatas"])
    metadatas = records.get("metadatas") or []
    if metadatas and isinstance(metadatas[0], dict):
        sha = metadatas[0].get("file_sha256")
        return sha if isinstance(sha, str) and sha else None
    return None


def fetch_corpus_chunks(audience: str | None = None) -> list[Document]:
    """Fetch stored corpus chunks from ChromaDB for lexical index construction."""
    where_filter = {"audience": audience} if audience else None
    try:
        col = get_chroma_collection()
        raw = col.get(where=where_filter, include=["documents", "metadatas"])
    except (ChromaError, ValueError, RuntimeError, OSError) as exc:
        logger.debug("Failed reading corpus chunks from ChromaDB: %s", exc)
        return []

    raw_docs = raw.get("documents") or []
    raw_metas = raw.get("metadatas") or []
    documents: list[Document] = []
    for content, meta in zip(raw_docs, raw_metas, strict=False):
        if content:
            documents.append(Document(page_content=content, metadata=dict(meta or {})))
    return documents


def _normalize_chunk_metadata(chunk: Document) -> None:
    """Ensure required versioning and routing fields exist on document metadata."""
    if "base_ssic" not in chunk.metadata or not chunk.metadata["base_ssic"]:
        chunk.metadata["base_ssic"] = chunk.metadata.get("instruction_number", "")
    if "revision" not in chunk.metadata or chunk.metadata["revision"] is None:
        chunk.metadata["revision"] = "BASE"
    if "change" not in chunk.metadata:
        chunk.metadata["change"] = 0
    else:
        chunk.metadata["change"] = int(chunk.metadata["change"])
    if "is_latest" not in chunk.metadata:
        chunk.metadata["is_latest"] = True
    else:
        chunk.metadata["is_latest"] = bool(chunk.metadata["is_latest"])


def _add_documents_with_retry(
    vectorstore: Chroma,
    batch: list[Document],
    ids: list[str] | None = None,
    *,
    max_retries: int = 5,
    initial_backoff: float = 35.0,
) -> None:
    """Add a batch of documents to Chroma with rate-limit and backoff retry logic."""
    for attempt in range(1, max_retries + 1):
        try:
            vectorstore.add_documents(batch, ids=ids)
            return
        except Exception as exc:
            err_msg = str(exc)
            is_rate_limit = (
                "429" in err_msg
                or "RESOURCE_EXHAUSTED" in err_msg
                or "quota" in err_msg.lower()
            )
            if not is_rate_limit or attempt == max_retries:
                raise

            backoff = initial_backoff * attempt
            delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_msg)
            if delay_match:
                backoff = max(backoff, float(delay_match.group(1)) + 3.0)

            logger.warning(
                "Rate limit encountered (429). Backing off %.1fs (attempt %d/%d)...",
                backoff,
                attempt,
                max_retries,
            )
            time.sleep(backoff)


def _partition_chunks_by_file(chunks: Sequence[Document]) -> dict[str, list[Document]]:
    """Group document chunks by their source filename."""
    grouped: dict[str, list[Document]] = {}
    for chunk in chunks:
        fname = chunk.metadata.get("filename", "unknown")
        grouped.setdefault(fname, []).append(chunk)
    return grouped


def _delete_ids_in_batches(collection: chromadb.Collection, ids: Sequence[str]) -> None:
    """Delete explicit chunk IDs in bounded batches."""
    for idx in range(0, len(ids), _CHROMA_ID_BATCH_SIZE):
        batch_ids = list(ids[idx : idx + _CHROMA_ID_BATCH_SIZE])
        if batch_ids:
            collection.delete(ids=batch_ids)


def _verify_ids_present(collection: chromadb.Collection, ids: Sequence[str]) -> bool:
    """Confirm all staged chunk IDs are readable in Chroma before retiring old chunks."""
    for idx in range(0, len(ids), _CHROMA_ID_BATCH_SIZE):
        batch_ids = list(ids[idx : idx + _CHROMA_ID_BATCH_SIZE])
        records = collection.get(ids=batch_ids, include=[])
        returned_ids = set(records.get("ids") or [])
        if not set(batch_ids).issubset(returned_ids):
            return False
    return True


def _plan_file_updates(
    grouped_chunks: dict[str, list[Document]],
    collection: chromadb.Collection,
    *,
    skip_existing: bool,
    changed_filenames: set[str] | None,
) -> list[tuple[str, list[Document], list[str]]]:
    """Identify files requiring re-indexing and snapshot existing chunk IDs without deleting."""
    pending: list[tuple[str, list[Document], list[str]]] = []
    for fname, file_chunks in grouped_chunks.items():
        existing_ids = get_ingested_chunk_ids(fname, collection=collection)
        existing_count = len(existing_ids)
        incoming_sha256 = file_chunks[0].metadata.get("file_sha256") if file_chunks else None
        existing_sha256 = (
            get_ingested_file_sha256(fname, collection=collection) if existing_count > 0 else None
        )
        force_file = changed_filenames is not None and fname in changed_filenames
        hash_mismatch = bool(
            incoming_sha256 and existing_sha256 and incoming_sha256 != existing_sha256
        )
        count_mismatch = existing_count != len(file_chunks)

        if skip_existing and not force_file and not hash_mismatch and not count_mismatch:
            logger.info("Skipping already indexed file: %s (%d chunks)", fname, existing_count)
            continue

        if existing_count > 0:
            logger.info(
                "Staging replacement for %s (%d -> %d chunks)...",
                fname,
                existing_count,
                len(file_chunks),
            )

        pending.append((fname, file_chunks, existing_ids))
    return pending


def embed_and_store(
    chunks: Sequence[Document],
    *,
    skip_existing: bool = True,
    changed_filenames: set[str] | None = None,
    batch_size: int = 50,
) -> int:
    """Embed and persist document chunks atomically, preserving prior chunks on failure."""
    if not chunks:
        logger.warning("No chunks provided for embedding.")
        return 0

    vectorstore = get_vectorstore()
    collection = get_chroma_collection()

    grouped_chunks = _partition_chunks_by_file(chunks)
    pending_files = _plan_file_updates(
        grouped_chunks,
        collection,
        skip_existing=skip_existing,
        changed_filenames=changed_filenames,
    )

    if not pending_files:
        logger.info("All documents are up-to-date in collection '%s'.", settings.chroma_collection)
        return 0

    to_store: list[Document] = []
    old_ids_to_purge: list[str] = []
    for _, file_chunks, existing_ids in pending_files:
        to_store.extend(file_chunks)
        old_ids_to_purge.extend(existing_ids)

    # Scope staged chunks with a unique generation suffix so replacement batches never
    # overwrite or collide with live chunks before verification completes.
    generation = uuid.uuid4().hex[:8]
    staged_ids: list[str] = []
    stored = 0
    total_batches = math.ceil(len(to_store) / batch_size)

    try:
        for i in range(0, len(to_store), batch_size):
            batch = to_store[i : i + batch_size]
            for chunk in batch:
                _normalize_chunk_metadata(chunk)
                chunk.metadata["ingest_generation"] = generation

            ids = [generate_chunk_id(chunk, generation=generation) for chunk in batch]
            _add_documents_with_retry(vectorstore, batch, ids=ids)
            staged_ids.extend(ids)
            stored += len(batch)
            logger.info(
                "Staged batch %d/%d (%d chunks)",
                i // batch_size + 1,
                total_batches,
                len(batch),
            )
            time.sleep(0.4)

        if not _verify_ids_present(collection, staged_ids):
            raise RuntimeError(
                f"Staged replacement verification failed for generation '{generation}'"
            )
    except Exception:
        if staged_ids:
            logger.warning(
                "Rolling back %d staged chunk(s) from failed generation '%s'; "
                "prior index state preserved.",
                len(staged_ids),
                generation,
            )
            try:
                _delete_ids_in_batches(collection, staged_ids)
            except Exception:
                logger.exception(
                    "Failed cleaning up staged chunks for generation '%s'",
                    generation,
                )
        raise

    # Retire superseded chunk IDs only after every replacement batch is persisted and verified.
    if old_ids_to_purge:
        _delete_ids_in_batches(collection, old_ids_to_purge)
        logger.info("Retired %d superseded chunk(s) after commit.", len(old_ids_to_purge))

    if stored > 0:
        from navy_rag.retrieval.hybrid import clear_bm25_cache

        clear_bm25_cache()

    logger.info("Stored %d new chunk(s) in '%s'.", stored, settings.chroma_collection)
    return stored
