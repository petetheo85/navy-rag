"""FastAPI application exposing read-only chat and health check routes."""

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
    SourceDocument,
)
from navy_rag.chain.graph import run_graph
from navy_rag.config import settings, validate_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Validate configuration and secrets on application startup."""
    validate_settings()
    yield


# Corpus ingestion and policy sync are intentionally CLI/CI-only (navy-rag ingest/sync)
# so state-mutating operations are not exposed over unauthenticated HTTP endpoints.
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
