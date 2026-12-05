"""Unit and end-to-end tests for context formatting, scope routing, and citation enforcement."""

from __future__ import annotations

from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from navy_rag.chain.prompts import RECRUITER_REFERRAL_MESSAGE
from navy_rag.chain.rag_chain import (
    _consolidate_docs_and_sources,
    _filter_sources_and_clean_answer,
    _format_context,
    invoke_rag,
)


def _fake_llm(content: str) -> RunnableLambda:
    """Return a Runnable matching LangChain's chat-model output contract."""
    return RunnableLambda(lambda _: AIMessage(content=content))


def _sample_retrieved_docs() -> list[Document]:
    """Return >=2 bm25-hit documents so retrieval sufficiency passes in graph runs."""
    return [
        Document(
            page_content=(
                "Prior-service applicants with an RE-4 code are ineligible for enlistment."
            ),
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
            page_content="Medical waiver authorities are specified in Chapter 15.",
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


class TestFormatContext:
    def _doc(self, content: str, **meta) -> Document:
        return Document(page_content=content, metadata=meta)

    def test_includes_instruction_number(self):
        doc = self._doc("Pay is $2,000/mo.", instruction_number="MILPERSMAN 7000-010", page=3)
        result = _format_context([doc])
        assert "MILPERSMAN 7000-010" in result
        assert "p.3" in result

    def test_falls_back_to_source_when_no_instruction_number(self):
        doc = self._doc("Some content.", source="Navy Pay Guide", page=1)
        result = _format_context([doc])
        assert "Navy Pay Guide" in result

    def test_multiple_docs_separated(self):
        docs = [
            self._doc("Content A.", source="Doc A"),
            self._doc("Content B.", source="Doc B"),
        ]
        result = _format_context(docs)
        assert "---" in result
        assert "Content A." in result
        assert "Content B." in result

    def test_empty_docs_returns_empty_string(self):
        assert _format_context([]) == ""

    def test_missing_page_omitted(self):
        doc = self._doc("text", source="DocA")
        assert "p." not in _format_context([doc])


class TestScopeClassification:
    def _base_state(self, question: str) -> dict:
        return {
            "question": question,
            "scope": "",
            "retrieved_docs": [],
            "retrieval_sufficient": False,
            "answer": "",
            "sources": [],
            "chat_history": [],
            "audience": None,
            "retry_count": 0,
        }

    def test_valid_scope_label_passes_through_normalized(self):
        from navy_rag.chain.graph import classify_scope

        with patch(
            "navy_rag.chain.graph.get_llm",
            return_value=_fake_llm("  IN_SCOPE_WITH_DOCS \n"),
        ):
            result = classify_scope(self._base_state("What is the Navy tattoo policy?"))
        assert result == {"scope": "in_scope_with_docs"}

        with patch("navy_rag.chain.graph.get_llm", return_value=_fake_llm("out_of_scope")):
            result = classify_scope(self._base_state("What is the weather in Tokyo?"))
        assert result == {"scope": "out_of_scope"}

    def test_unrecognized_scope_defaults_to_in_scope_with_docs(self):
        from navy_rag.chain.graph import classify_scope

        with patch("navy_rag.chain.graph.get_llm", return_value=_fake_llm("maybe_navy")):
            result = classify_scope(self._base_state("Tell me about Navy recruiting."))
        assert result == {"scope": "in_scope_with_docs"}


class TestFilterSourcesAndCleanAnswer:
    def test_filters_to_cited_pages_from_sources_used(self):
        raw_answer = (
            "The maximum enlistment age is 41 for active duty.\n\nSOURCES_USED: p. 137, 392, 431"
        )
        sources = [
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 52},
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 137},
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 392},
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 431},
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 537},
        ]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "The maximum enlistment age is 41 for active duty."
        assert [s["page"] for s in filtered] == [137, 392, 431]

    def test_cleans_trailing_parenthetical_source(self):
        raw_answer = (
            "You can enlist up to age 41.\n\n(Source: COMNAVCRUITCOMINST 1130.8K, p. 137, 392)"
        )
        sources = [
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 52},
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 137},
            {"source": "COMNAVCRUITCOMINST 1130.8K", "filename": "doc.pdf", "page": 392},
        ]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "You can enlist up to age 41."
        assert [s["page"] for s in filtered] == [137, 392]

    def test_handles_page_range(self):
        raw_answer = "Policy details.\n\nSOURCES_USED: pp. 10-12"
        sources = [
            {"source": "Doc", "filename": "doc.pdf", "page": 9},
            {"source": "Doc", "filename": "doc.pdf", "page": 10},
            {"source": "Doc", "filename": "doc.pdf", "page": 11},
            {"source": "Doc", "filename": "doc.pdf", "page": 12},
            {"source": "Doc", "filename": "doc.pdf", "page": 13},
        ]
        _, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert [s["page"] for s in filtered] == [10, 11, 12]

    def test_handles_none_sources(self):
        raw_answer = "No policy was found.\n\nSOURCES_USED: none"
        sources = [{"source": "Doc", "filename": "doc.pdf", "page": 5}]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "No policy was found."
        assert filtered == []

    def test_fails_closed_when_no_citations(self):
        raw_answer = "General statement without citations."
        sources = [{"source": "Doc", "filename": "doc.pdf", "page": 5}]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "General statement without citations."
        assert filtered == []

    def test_fails_closed_on_empty_sources_used_trailer(self):
        raw_answer = "Policy text.\n\nSOURCES_USED:   "
        sources = [{"source": "Doc", "filename": "doc.pdf", "page": 5}]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "Policy text."
        assert filtered == []

    def test_fails_closed_on_invalid_doc_id_even_when_page_matches_number(self):
        raw_answer = "Policy text.\n\nSOURCES_USED: DOC-99"
        sources = [{"source": "Doc", "filename": "doc.pdf", "page": 99}]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "Policy text."
        assert filtered == []

    def test_fails_closed_on_doc_zero(self):
        raw_answer = "Policy text.\n\nSOURCES_USED: DOC-0"
        sources = [{"source": "Doc", "filename": "doc.pdf", "page": 1}]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "Policy text."
        assert filtered == []

    def test_fails_closed_on_unmatched_page_citation(self):
        raw_answer = "Policy text.\n\nSOURCES_USED: p. 999"
        sources = [{"source": "Doc", "filename": "doc.pdf", "page": 5}]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "Policy text."
        assert filtered == []

    def test_fails_closed_on_directive_number_without_page_marker(self):
        raw_answer = "Policy text.\n\nSOURCES_USED: MILPERSMAN 1133-020"
        sources = [{"source": "MILPERSMAN 1133-020", "filename": "m.pdf", "page": 20}]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "Policy text."
        assert filtered == []

    def test_mixed_valid_and_invalid_doc_ids_keeps_only_valid(self):
        raw_answer = "RE-4 rule.\n\nSOURCES_USED: DOC-1, DOC-99"
        sources = [
            {"source": "MILPERSMAN 1133-020", "filename": "m.pdf", "page": 2},
            {"source": "DoDI 6130.03", "filename": "d.pdf", "page": 99},
        ]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "RE-4 rule."
        assert len(filtered) == 1
        assert filtered[0]["source"] == "MILPERSMAN 1133-020"

    def test_filters_by_doc_id_preventing_same_page_collision(self):
        raw_answer = "RE-4 is non-waiverable [DOC-1].\n\nSOURCES_USED: DOC-1"
        sources = [
            {"source": "MILPERSMAN 1133-020", "filename": "milpersman.pdf", "page": 2},
            {"source": "DoDI 6130.03 Vol. 1", "filename": "dodi.pdf", "page": 2},
        ]
        answer, filtered = _filter_sources_and_clean_answer(raw_answer, sources)
        assert answer == "RE-4 is non-waiverable."
        assert len(filtered) == 1
        assert filtered[0]["source"] == "MILPERSMAN 1133-020"


class TestInvokeRagAndGraphCitationEnforcement:
    def test_invoke_rag_uncited_response_returns_empty_sources_with_diagnostic_context(self):
        docs = _sample_retrieved_docs()
        with patch(
            "navy_rag.chain.rag_chain.get_llm",
            return_value=_fake_llm("Uncited answer about RE-4 eligibility."),
        ):
            result = invoke_rag("Can an RE-4 code enlist?", docs=docs)

        assert result["answer"] == "Uncited answer about RE-4 eligibility."
        assert result["sources"] == []
        assert result["has_context"] is True
        assert len(result["retrieved_sources"]) == 2

    def test_invoke_rag_valid_citation_filters_sources_and_preserves_retrieved(self):
        docs = _sample_retrieved_docs()
        with patch(
            "navy_rag.chain.rag_chain.get_llm",
            return_value=_fake_llm(
                "RE-4 codes are ineligible.\n\nSOURCES_USED: DOC-1"
            ),
        ):
            result = invoke_rag("Can an RE-4 code enlist?", docs=docs)

        assert result["answer"] == "RE-4 codes are ineligible."
        assert len(result["sources"]) == 1
        assert result["sources"][0]["source"] == "MILPERSMAN 1133-020"
        assert len(result["retrieved_sources"]) == 2

    def test_run_graph_absent_citation_refers_to_recruiter(self):
        from navy_rag.chain.graph import run_graph

        docs = _sample_retrieved_docs()
        fake_retriever = RunnableLambda(lambda _: docs)
        with (
            patch(
                "navy_rag.chain.graph.get_llm",
                return_value=_fake_llm("in_scope_with_docs"),
            ),
            patch(
                "navy_rag.chain.graph.get_retriever",
                return_value=fake_retriever,
            ),
            patch(
                "navy_rag.chain.rag_chain.get_llm",
                return_value=_fake_llm("Uncited answer from retrieved context."),
            ),
        ):
            result = run_graph("Can someone with RE-4 enlist?", audience="public")

        assert result["scope"] == "referred"
        assert result["sources"] == []
        assert result["answer"] == RECRUITER_REFERRAL_MESSAGE

    def test_run_graph_invalid_doc_citation_refers_to_recruiter(self):
        from navy_rag.chain.graph import run_graph

        docs = _sample_retrieved_docs()
        fake_retriever = RunnableLambda(lambda _: docs)
        with (
            patch(
                "navy_rag.chain.graph.get_llm",
                return_value=_fake_llm("in_scope_with_docs"),
            ),
            patch(
                "navy_rag.chain.graph.get_retriever",
                return_value=fake_retriever,
            ),
            patch(
                "navy_rag.chain.rag_chain.get_llm",
                return_value=_fake_llm("Claimed policy.\n\nSOURCES_USED: DOC-99"),
            ),
        ):
            result = run_graph("Can someone with RE-4 enlist?", audience="public")

        assert result["scope"] == "referred"
        assert result["sources"] == []
        assert result["answer"] == RECRUITER_REFERRAL_MESSAGE

    def test_run_graph_explicit_none_citation_refers_to_recruiter(self):
        from navy_rag.chain.graph import run_graph

        docs = _sample_retrieved_docs()
        fake_retriever = RunnableLambda(lambda _: docs)
        with (
            patch(
                "navy_rag.chain.graph.get_llm",
                return_value=_fake_llm("in_scope_with_docs"),
            ),
            patch(
                "navy_rag.chain.graph.get_retriever",
                return_value=fake_retriever,
            ),
            patch(
                "navy_rag.chain.rag_chain.get_llm",
                return_value=_fake_llm("No matching policy.\n\nSOURCES_USED: none"),
            ),
        ):
            result = run_graph("Can someone with RE-4 enlist?", audience="public")

        assert result["scope"] == "referred"
        assert result["sources"] == []
        assert result["answer"] == RECRUITER_REFERRAL_MESSAGE

    def test_run_graph_valid_citation_returns_grounded_answer(self):
        from navy_rag.chain.graph import run_graph

        docs = _sample_retrieved_docs()
        fake_retriever = RunnableLambda(lambda _: docs)
        with (
            patch(
                "navy_rag.chain.graph.get_llm",
                return_value=_fake_llm("in_scope_with_docs"),
            ),
            patch(
                "navy_rag.chain.graph.get_retriever",
                return_value=fake_retriever,
            ),
            patch(
                "navy_rag.chain.rag_chain.get_llm",
                return_value=_fake_llm(
                    "RE-4 codes are ineligible.\n\nSOURCES_USED: DOC-1"
                ),
            ),
        ):
            result = run_graph("Can someone with RE-4 enlist?", audience="public")

        assert result["scope"] == "in_scope_with_docs"
        assert result["answer"] == "RE-4 codes are ineligible."
        assert "SOURCES_USED" not in result["answer"]
        assert len(result["sources"]) == 1
        assert result["sources"][0]["source"] == "MILPERSMAN 1133-020"

    def test_route_after_evaluation_refers_on_insufficient_retrieval(self):
        from navy_rag.chain.graph import route_after_evaluation

        assert (
            route_after_evaluation({"retrieval_sufficient": False, "retry_count": 0})
            == "reformulate_query"
        )
        assert (
            route_after_evaluation({"retrieval_sufficient": False, "retry_count": 1})
            == "refer_recruiter"
        )

    def test_refer_recruiter_node(self):
        from navy_rag.chain.graph import refer_recruiter

        result = refer_recruiter({"question": "Any question"})
        assert result["scope"] == "referred"
        assert result["sources"] == []
        assert result["answer"] == RECRUITER_REFERRAL_MESSAGE


class TestConsolidationAndEvaluation:
    def test_consolidate_docs_merges_same_page_in_chunk_order(self):
        d2 = Document(
            page_content="Second half of table.",
            metadata={"filename": "prt.pdf", "page": 4, "chunk_index": 11, "source": "PRT"},
        )
        d1 = Document(
            page_content="First half of table.",
            metadata={"filename": "prt.pdf", "page": 4, "chunk_index": 10, "source": "PRT"},
        )
        consolidated, sources = _consolidate_docs_and_sources([d2, d1])
        assert len(consolidated) == 1
        assert len(sources) == 1
        assert consolidated[0].metadata["doc_ref"] == "DOC-1"
        assert consolidated[0].page_content.startswith("First half of table.")
        assert "Second half of table." in consolidated[0].page_content

    def test_evaluate_retrieval_rejects_unmatched_hybrid_chunks(self):
        from navy_rag.chain.graph import evaluate_retrieval

        unmatched_docs = [
            Document(
                page_content="Completely unrelated culinary text.",
                metadata={"bm25_hit": False, "rrf_score": 0.008},
            ),
            Document(
                page_content="Another unrelated baking paragraph.",
                metadata={"bm25_hit": False, "rrf_score": 0.007},
            ),
        ]
        state = {
            "question": "What are the Nuclear Field ASVAB requirements?",
            "retrieved_docs": unmatched_docs,
        }
        assert evaluate_retrieval(state) == {"retrieval_sufficient": False}

    def test_system_specs_retrievable_from_settings(self):
        from navy_rag.config import settings

        specs = settings.get_system_specs()
        assert "model" in specs
        assert "embeddings" in specs
        assert "vector_store" in specs
        assert "retrieval" in specs
        assert "query_engine" in specs
        assert "citations" in specs
        assert "HYBRID RRF" in specs["retrieval"]
