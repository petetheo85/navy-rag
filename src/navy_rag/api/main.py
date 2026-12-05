"""FastAPI application exposing chat, health check, and administrative routes."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from navy_rag.api.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestResponse,
    SourceDocument,
    SyncRequest,
    SyncResponse,
)
from navy_rag.chain.graph import run_graph
from navy_rag.config import settings, validate_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Validate configuration and secrets on application startup."""
    validate_settings()
    yield


app = FastAPI(
    title="Navy RAG API",
    description=(
        "Knowledge retrieval and grounded Q&A service backed by published naval instructions."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    """Return backend service status and active index details."""
    return HealthResponse(
        llm_provider=settings.llm_provider,
        collection=settings.chroma_collection,
        retrieval_method=settings.retrieval_method,
        system_specs=settings.get_system_specs(),
    )


# Synchronous handler so FastAPI dispatches blocking LangGraph/LLM work to its
# worker threadpool instead of stalling the asyncio event loop.
@app.post("/api/chat", response_model=ChatResponse, tags=["rag"])
def chat(request: ChatRequest) -> ChatResponse | StreamingResponse:
    """Process an inquiry through the RAG workflow with optional response streaming."""
    try:
        result = run_graph(
            request.question,
            audience=request.audience,
            chat_history=request.chat_history,
        )
    except Exception as exc:
        logger.exception("Inference failed for question: %s", request.question)
        raise HTTPException(
            status_code=500,
            detail="Failed to process question. Please retry.",
        ) from exc

    if request.stream:
        # Buffer through run_graph before streaming so scope classification, referral
        # routing, and fail-closed citation verification run identically in both modes.
        return StreamingResponse(iter((result["answer"],)), media_type="text/plain")

    return ChatResponse(
        answer=result["answer"],
        scope=result["scope"],
        sources=[SourceDocument(**s) for s in result.get("sources", [])],
    )


# Synchronous handler to offload blocking PDF loading and embedding off the event loop.
@app.post("/api/ingest", response_model=IngestResponse, tags=["admin"])
def ingest() -> IngestResponse:
    """Trigger manual re-indexing of documents in the data directory."""
    from navy_rag.ingestion.chunker import chunk_documents
    from navy_rag.ingestion.embedder import embed_and_store
    from navy_rag.ingestion.loader import load_all

    docs = load_all()
    if not docs:
        return IngestResponse(chunks_stored=0, message="No documents found in data directory.")

    chunks = chunk_documents(docs)
    stored = embed_and_store(chunks)
    return IngestResponse(
        chunks_stored=stored,
        message=f"Ingestion complete. {stored} chunk(s) stored in '{settings.chroma_collection}'.",
    )


# Synchronous handler to offload blocking upstream HTTP probing and indexing off the event loop.
@app.post("/api/sync", response_model=SyncResponse, tags=["admin"])
def sync(request: SyncRequest | None = None) -> SyncResponse:
    """Probe upstream directives by cadence and differentially re-index changed PDFs."""
    from navy_rag.ingestion.sync import run_policy_sync

    req = request or SyncRequest()
    report = run_policy_sync(
        include_crawlers=req.include_crawlers,
        respect_cadence=req.respect_cadence,
        cadence_filter=req.cadence_filter,
        dry_run=req.dry_run,
        force=req.force,
    )
    return SyncResponse(
        checked_count=report.checked_count,
        downloaded_docs=report.downloaded_docs,
        updated_docs=report.updated_docs,
        skipped_docs=report.skipped_docs,
        deferred_by_cadence=report.deferred_by_cadence,
        failed_docs=report.failed_docs,
        chunks_reindexed=report.chunks_reindexed,
        message=(
            f"Sync complete: {len(report.updated_docs)} updated, "
            f"{len(report.downloaded_docs)} downloaded, "
            f"{report.chunks_reindexed} chunk(s) re-indexed."
        ),
    )
