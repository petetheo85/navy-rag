"""ChromaDB vector store client and batch embedding management."""

from __future__ import annotations

import logging
import math
import re
import time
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


def generate_chunk_id(chunk: Document) -> str:
    """Generate deterministic versioned chunk ID: {doc_id}_rev{rev}_ch{change}_{chunk_index:04d}."""
    doc_id = chunk.metadata.get("doc_id") or "doc"
    raw_rev = chunk.metadata.get("revision")
    rev = "0" if (not raw_rev or raw_rev == "BASE") else str(raw_rev)
    change = int(chunk.metadata.get("change", 0))
    chunk_index = int(chunk.metadata.get("chunk_index", 0))
    return f"{doc_id}_rev{rev}_ch{change}_{chunk_index:04d}"


def get_ingested_chunk_count(
    filename: str,
    collection: chromadb.Collection | None = None,
) -> int:
    """Count stored chunks associated with a specific filename."""
    col = collection if collection is not None else get_chroma_collection()
    records = col.get(where={"filename": filename}, include=[])
    return len(records.get("ids", []))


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


def _resolve_stale_files(
    grouped_chunks: dict[str, list[Document]],
    collection: chromadb.Collection,
    *,
    skip_existing: bool,
    changed_filenames: set[str] | None,
) -> list[Document]:
    """Filter candidate chunks against stored hashes and purge replaced files."""
    to_store: list[Document] = []
    for fname, file_chunks in grouped_chunks.items():
        existing_count = get_ingested_chunk_count(fname, collection=collection)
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
                "Replacing indexed chunks for %s (%d -> %d chunks)...",
                fname,
                existing_count,
                len(file_chunks),
            )
            collection.delete(where={"filename": fname})

        to_store.extend(file_chunks)
    return to_store


def embed_and_store(
    chunks: Sequence[Document],
    *,
    skip_existing: bool = True,
    changed_filenames: set[str] | None = None,
    batch_size: int = 50,
) -> int:
    """Embed and persist document chunks into ChromaDB in batches."""
    if not chunks:
        logger.warning("No chunks provided for embedding.")
        return 0

    vectorstore = get_vectorstore()
    collection = get_chroma_collection()

    grouped_chunks = _partition_chunks_by_file(chunks)
    to_store = _resolve_stale_files(
        grouped_chunks,
        collection,
        skip_existing=skip_existing,
        changed_filenames=changed_filenames,
    )

    if not to_store:
        logger.info("All documents are up-to-date in collection '%s'.", settings.chroma_collection)
        return 0

    stored = 0
    total_batches = math.ceil(len(to_store) / batch_size)
    for i in range(0, len(to_store), batch_size):
        batch = to_store[i : i + batch_size]
        for chunk in batch:
            _normalize_chunk_metadata(chunk)

        ids = [generate_chunk_id(chunk) for chunk in batch]
        _add_documents_with_retry(vectorstore, batch, ids=ids)
        stored += len(batch)
        logger.info(
            "Persisted batch %d/%d (%d chunks)",
            i // batch_size + 1,
            total_batches,
            len(batch),
        )
        time.sleep(0.4)

    if stored > 0:
        from navy_rag.retrieval.hybrid import clear_bm25_cache

        clear_bm25_cache()

    logger.info("Stored %d new chunk(s) in '%s'.", stored, settings.chroma_collection)
    return stored
