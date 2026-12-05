"""Integration and concurrency tests for FastAPI chat, streaming parity, and event-loop safety."""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from navy_rag.api.main import app, chat
from navy_rag.chain.prompts import RECRUITER_REFERRAL_MESSAGE


def _fake_llm(content: str) -> RunnableLambda:
    """Return a Runnable matching LangChain's chat-model output contract."""
    return RunnableLambda(lambda _: AIMessage(content=content))


def _sample_docs() -> list[Document]:
    """Return >=2 bm25-hit documents so retrieval sufficiency passes in graph runs."""
    return [
        Document(
            page_content="Prior-service applicants with an RE-4 code are ineligible.",
            metadata={
                "instruction_number": "MILPERSMAN 1133-020",
                "source": "Prior Service Enlistment",
                "filename": "milpersman-1133-020.pdf",
                "page": 2,
                "chunk_index": 0,
                "bm25_hit": True,
            },
        ),
        Document(
            page_content="Medical waiver authorities are defined in Chapter 15.",
            metadata={
                "instruction_number": "DoDI 6130.03 Vol. 1",
                "source": "Medical Standards",
                "filename": "dodi-6130-03-v1.pdf",
                "page": 99,
                "chunk_index": 0,
                "bm25_hit": True,
            },
        ),
    ]


@contextmanager
def _api_client() -> Iterator[TestClient]:
    """Yield a TestClient with startup credential validation bypassed for offline tests."""
    with patch("navy_rag.api.main.validate_settings"):
        with TestClient(app) as client:
            yield client


class TestHealthAndHandlerSignatures:
    def test_health_endpoint_returns_ok(self) -> None:
        with _api_client() as client:
            resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "llm_provider" in body
        assert "collection" in body

    def test_chat_endpoint_is_sync_function(self) -> None:
        assert not inspect.iscoroutinefunction(chat)

    def test_admin_routes_are_not_exposed(self) -> None:
        with _api_client() as client:
            assert client.post("/api/ingest").status_code == 404
            assert client.post("/api/sync").status_code == 404


class TestChatStreamingGuardrailParity:
    def test_chat_grounded_valid_citation_parity(self) -> None:
        docs = _sample_docs()
        fake_retriever = RunnableLambda(lambda _: docs)
        with (
            _api_client() as client,
            patch("navy_rag.chain.graph.get_llm", return_value=_fake_llm("in_scope_with_docs")),
            patch("navy_rag.chain.graph.get_retriever", return_value=fake_retriever),
            patch(
                "navy_rag.chain.rag_chain.get_llm",
                return_value=_fake_llm("RE-4 codes are ineligible.\n\nSOURCES_USED: DOC-1"),
            ),
        ):
            sync_resp = client.post(
                "/api/chat",
                json={"question": "Can an RE-4 code enlist?", "stream": False},
            )
            stream_resp = client.post(
                "/api/chat",
                json={"question": "Can an RE-4 code enlist?", "stream": True},
            )

        assert sync_resp.status_code == 200
        payload = sync_resp.json()
        assert payload["scope"] == "in_scope_with_docs"
        assert payload["answer"] == "RE-4 codes are ineligible."
        assert len(payload["sources"]) == 1
        assert payload["sources"][0]["source"] == "MILPERSMAN 1133-020"

        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/plain")
        assert stream_resp.text == payload["answer"]
        assert "SOURCES_USED" not in stream_resp.text

    def test_chat_absent_citation_fails_closed_in_both_modes(self) -> None:
        docs = _sample_docs()
        fake_retriever = RunnableLambda(lambda _: docs)
        with (
            _api_client() as client,
            patch("navy_rag.chain.graph.get_llm", return_value=_fake_llm("in_scope_with_docs")),
            patch("navy_rag.chain.graph.get_retriever", return_value=fake_retriever),
            patch(
                "navy_rag.chain.rag_chain.get_llm",
                return_value=_fake_llm("Uncited claim about eligibility."),
            ),
        ):
            sync_resp = client.post(
                "/api/chat",
                json={"question": "Can an RE-4 code enlist?", "stream": False},
            )
            stream_resp = client.post(
                "/api/chat",
                json={"question": "Can an RE-4 code enlist?", "stream": True},
            )

        assert sync_resp.status_code == 200
        payload = sync_resp.json()
        assert payload["scope"] == "referred"
        assert payload["sources"] == []
        assert payload["answer"] == RECRUITER_REFERRAL_MESSAGE

        assert stream_resp.status_code == 200
        assert stream_resp.text == RECRUITER_REFERRAL_MESSAGE

    def test_chat_invalid_doc_citation_fails_closed_when_streaming(self) -> None:
        docs = _sample_docs()
        fake_retriever = RunnableLambda(lambda _: docs)
        with (
            _api_client() as client,
            patch("navy_rag.chain.graph.get_llm", return_value=_fake_llm("in_scope_with_docs")),
            patch("navy_rag.chain.graph.get_retriever", return_value=fake_retriever),
            patch(
                "navy_rag.chain.rag_chain.get_llm",
                return_value=_fake_llm("Fabricated citation.\n\nSOURCES_USED: DOC-99"),
            ),
        ):
            stream_resp = client.post(
                "/api/chat",
                json={"question": "Can an RE-4 code enlist?", "stream": True},
            )

        assert stream_resp.status_code == 200
        assert stream_resp.text == RECRUITER_REFERRAL_MESSAGE

    def test_chat_out_of_scope_refuses_without_retrieval_in_both_modes(self) -> None:
        refusal_text = "I can only assist with U.S. Navy recruiting and policy questions."

        def _out_of_scope_llm(*, temperature: float | None = None, **_: object) -> RunnableLambda:
            if temperature == 0.0:
                return _fake_llm("out_of_scope")
            return _fake_llm(refusal_text)

        mock_get_retriever = MagicMock()
        with (
            _api_client() as client,
            patch("navy_rag.chain.graph.get_llm", side_effect=_out_of_scope_llm),
            patch("navy_rag.chain.graph.get_retriever", mock_get_retriever),
        ):
            sync_resp = client.post(
                "/api/chat",
                json={"question": "How do I bake sourdough bread?", "stream": False},
            )
            stream_resp = client.post(
                "/api/chat",
                json={"question": "How do I bake sourdough bread?", "stream": True},
            )

        assert sync_resp.status_code == 200
        payload = sync_resp.json()
        assert payload["scope"] == "out_of_scope"
        assert payload["sources"] == []
        assert payload["answer"] == refusal_text

        assert stream_resp.status_code == 200
        assert stream_resp.text == refusal_text
        mock_get_retriever.assert_not_called()

    def test_chat_inference_error_returns_500_in_both_modes(self) -> None:
        with (
            _api_client() as client,
            patch("navy_rag.api.main.run_graph", side_effect=RuntimeError("provider outage")),
        ):
            sync_resp = client.post(
                "/api/chat",
                json={"question": "What is the tattoo policy?", "stream": False},
            )
            stream_resp = client.post(
                "/api/chat",
                json={"question": "What is the tattoo policy?", "stream": True},
            )

        assert sync_resp.status_code == 500
        assert sync_resp.json()["detail"] == "Failed to process question. Please retry."
        assert stream_resp.status_code == 500
        assert stream_resp.json()["detail"] == "Failed to process question. Please retry."


class TestEventLoopNonBlocking:
    @pytest.mark.asyncio
    async def test_blocking_chat_handler_does_not_block_event_loop(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def _blocking_run_graph(
            question: str,
            *,
            audience: str | None = None,
            chat_history: list | None = None,
        ) -> dict:
            entered.set()
            assert release.wait(timeout=5.0), "Timed out waiting for test to release handler"
            return {"answer": "Unblocked answer", "scope": "in_scope_with_docs", "sources": []}

        transport = httpx.ASGITransport(app=app)
        with patch("navy_rag.api.main.run_graph", side_effect=_blocking_run_graph):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                chat_task = asyncio.create_task(
                    client.post(
                        "/api/chat",
                        json={"question": "What is the Navy tattoo policy?", "stream": False},
                    )
                )

                for _ in range(100):
                    if entered.is_set():
                        break
                    await asyncio.sleep(0.01)
                assert entered.is_set(), "chat handler never entered run_graph"

                # Health check must complete promptly while /api/chat is still blocked
                health_resp = await asyncio.wait_for(client.get("/api/health"), timeout=1.0)
                assert health_resp.status_code == 200
                assert health_resp.json()["status"] == "ok"
                assert not chat_task.done()

                release.set()
                chat_resp = await asyncio.wait_for(chat_task, timeout=2.0)

        assert chat_resp.status_code == 200
        assert chat_resp.json()["answer"] == "Unblocked answer"
