"""Unit tests for the evaluation benchmark suite."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from navy_rag.cli.main import build_parser, main
from navy_rag.evals.evaluator import (
    check_eval_gate,
    evaluate_query,
    evaluate_retriever,
    format_benchmark_report,
    is_document_match,
    load_benchmark_dataset,
)
from navy_rag.evals.models import BenchmarkQuery, BenchmarkSummary, EvalGateThresholds


class TestEvaluationDataset:
    def test_golden_dataset_loads_all_50_queries(self):
        queries = load_benchmark_dataset()
        assert len(queries) == 50

        categories = {q.category for q in queries}
        assert "medical_standards" in categories
        assert "grooming_tattoos" in categories
        assert "moral_legal_waivers" in categories
        assert "physical_readiness" in categories
        assert "asvab_ratings_education" in categories
        assert "prior_service_accessions" in categories

        for q in queries:
            assert q.id.strip() != ""
            assert len(q.query.strip()) > 10
            assert len(q.expected_doc_ids) > 0
            assert len(q.ground_truth_answer.strip()) > 20
            assert len(q.key_facts) > 0


class TestEvaluationMatching:
    def test_is_document_match_by_doc_id(self):
        q = BenchmarkQuery(
            id="T1",
            category="medical",
            query="test query",
            expected_doc_ids=["dodi_6130_03_v1"],
            expected_citations=["DoDI 6130.03 Vol. 1"],
            ground_truth_answer="answer",
            key_facts=["fact"],
        )
        doc = Document(page_content="text", metadata={"doc_id": "dodi_6130_03_v1"})
        assert is_document_match(doc, q) is True

    def test_is_document_match_by_citation_substring(self):
        q = BenchmarkQuery(
            id="T2",
            category="grooming",
            query="test query",
            expected_doc_ids=["navpers_15665j_ch2"],
            expected_citations=["NAVPERS 15665J Ch. 2"],
            ground_truth_answer="answer",
            key_facts=["fact"],
        )
        doc = Document(
            page_content="text",
            metadata={"instruction_number": "NAVPERS 15665J", "source": "Chapter 2 Grooming"},
        )
        assert is_document_match(doc, q) is True

    def test_is_document_match_miss(self):
        q = BenchmarkQuery(
            id="T3",
            category="prt",
            query="test query",
            expected_doc_ids=["opnavinst_6110_1k"],
            expected_citations=["OPNAVINST 6110.1K"],
            ground_truth_answer="answer",
            key_facts=["fact"],
        )
        doc = Document(
            page_content="text",
            metadata={
                "doc_id": "comnavcruitcominst_1130_8",
                "instruction_number": "COMNAVCRUITCOMINST 1130.8",
            },
        )
        assert is_document_match(doc, q) is False


class TestEvaluatorExecution:
    def test_evaluate_query_hit_at_rank_1(self):
        q = BenchmarkQuery(
            id="Q1",
            category="medical",
            query="sample query",
            expected_doc_ids=["target_doc"],
            expected_citations=["Target Doc"],
            ground_truth_answer="answer",
            key_facts=["fact"],
        )
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(page_content="c1", metadata={"doc_id": "target_doc"}),
            Document(page_content="c2", metadata={"doc_id": "other"}),
        ]

        result = evaluate_query(q, mock_retriever, max_k=5)
        assert result.hit_at_3 is True
        assert result.hit_at_5 is True
        assert result.reciprocal_rank == 1.0

    def test_evaluate_query_hit_at_rank_4(self):
        q = BenchmarkQuery(
            id="Q2",
            category="medical",
            query="sample query",
            expected_doc_ids=["target_doc"],
            expected_citations=["Target Doc"],
            ground_truth_answer="answer",
            key_facts=["fact"],
        )
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(page_content="c1", metadata={"doc_id": "other1"}),
            Document(page_content="c2", metadata={"doc_id": "other2"}),
            Document(page_content="c3", metadata={"doc_id": "other3"}),
            Document(page_content="c4", metadata={"doc_id": "target_doc"}),
        ]

        result = evaluate_query(q, mock_retriever, max_k=5)
        assert result.hit_at_3 is False
        assert result.hit_at_5 is True
        assert result.reciprocal_rank == 0.25

    def test_evaluate_retriever_aggregates_metrics(self):
        q1 = BenchmarkQuery(
            id="QA",
            category="cat1",
            query="query a",
            expected_doc_ids=["doc_a"],
            ground_truth_answer="ans",
            key_facts=["f"],
        )
        q2 = BenchmarkQuery(
            id="QB",
            category="cat1",
            query="query b",
            expected_doc_ids=["doc_b"],
            ground_truth_answer="ans",
            key_facts=["f"],
        )
        mock_retriever = MagicMock()
        mock_retriever.invoke.side_effect = [
            [Document(page_content="c", metadata={"doc_id": "doc_a"})],
            [Document(page_content="c", metadata={"doc_id": "nomatch"})],
        ]

        summary = evaluate_retriever(mock_retriever, [q1, q2], max_k=5)
        assert summary.total_queries == 2
        assert summary.overall_hit_rate_at_3 == 0.5
        assert summary.overall_hit_rate_at_5 == 0.5
        assert summary.overall_mrr == 0.5
        assert "cat1" in summary.category_metrics

        report = format_benchmark_report(summary)
        assert "NAVY RAG BENCHMARK EVALUATION REPORT" in report
        assert "Hit@3" in report
        assert "cat1" in report

    def test_evaluate_query_any_hit_with_multiple_expected_docs(self):
        q = BenchmarkQuery(
            id="QMULTI",
            category="medical",
            query="sample query",
            expected_doc_ids=["dodi_6130_03_v1", "manmed_ch15"],
            ground_truth_answer="answer",
            key_facts=["fact"],
        )
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(page_content="c1", metadata={"doc_id": "dodi_6130_03_v1"}),
            Document(page_content="c2", metadata={"doc_id": "unrelated"}),
        ]

        summary = evaluate_retriever(mock_retriever, [q], max_k=5)
        assert summary.query_results[0].hit_at_3 is True
        assert summary.overall_hit_rate_at_3 == 1.0
        assert summary.overall_hit_rate_at_5 == 1.0

    def test_evaluate_query_records_retrieval_exception(self):
        q = BenchmarkQuery(
            id="QERR",
            category="medical",
            query="sample query",
            expected_doc_ids=["target_doc"],
            ground_truth_answer="answer",
            key_facts=["fact"],
        )
        failing_retriever = MagicMock()
        failing_retriever.invoke.side_effect = RuntimeError("chroma down")

        result = evaluate_query(q, failing_retriever, max_k=5)
        assert result.error == "RuntimeError: chroma down"
        assert result.hit_at_3 is False
        assert result.hit_at_5 is False
        assert result.reciprocal_rank == 0.0

    def test_evaluate_retriever_tracks_error_count_and_formats_report(self):
        q1 = BenchmarkQuery(
            id="QA",
            category="cat1",
            query="query a",
            expected_doc_ids=["doc_a"],
            ground_truth_answer="ans",
            key_facts=["f"],
        )
        q2 = BenchmarkQuery(
            id="QB",
            category="cat1",
            query="query b",
            expected_doc_ids=["doc_b"],
            ground_truth_answer="ans",
            key_facts=["f"],
        )
        mock_retriever = MagicMock()
        mock_retriever.invoke.side_effect = [
            [Document(page_content="c", metadata={"doc_id": "doc_a"})],
            RuntimeError("chroma timeout"),
        ]

        summary = evaluate_retriever(mock_retriever, [q1, q2], max_k=5)
        assert summary.error_count == 1
        assert summary.overall_hit_rate_at_5 == 0.5

        report = format_benchmark_report(summary)
        assert "Retrieval Errors:        1" in report
        assert "RuntimeError: chroma timeout" in report


class TestEvaluationGate:
    def _thresholds(self) -> EvalGateThresholds:
        return EvalGateThresholds(
            min_hit_rate_at_3=0.85,
            min_hit_rate_at_5=0.90,
            min_mrr=0.80,
            max_errors=0,
        )

    def test_check_eval_gate_passes_when_thresholds_met(self):
        summary = BenchmarkSummary(
            total_queries=10,
            overall_hit_rate_at_3=0.90,
            overall_hit_rate_at_5=1.00,
            overall_mrr=0.92,
            error_count=0,
            category_metrics={},
            query_results=[],
        )
        gate = check_eval_gate(summary, self._thresholds())
        assert gate.passed is True
        assert gate.failures == []

    def test_check_eval_gate_fails_on_poor_retrieval(self):
        summary = BenchmarkSummary(
            total_queries=10,
            overall_hit_rate_at_3=0.0,
            overall_hit_rate_at_5=0.0,
            overall_mrr=0.0,
            error_count=0,
            category_metrics={},
            query_results=[],
        )
        gate = check_eval_gate(summary, self._thresholds())
        assert gate.passed is False
        joined = " | ".join(gate.failures)
        assert "Hit@3" in joined
        assert "Hit@5" in joined
        assert "MRR" in joined

    def test_check_eval_gate_fails_on_retrieval_errors_despite_high_hit_rate(self):
        summary = BenchmarkSummary(
            total_queries=10,
            overall_hit_rate_at_3=0.90,
            overall_hit_rate_at_5=0.90,
            overall_mrr=0.90,
            error_count=1,
            category_metrics={},
            query_results=[],
        )
        gate = check_eval_gate(summary, self._thresholds())
        assert gate.passed is False
        assert any("Retrieval errors 1 exceeded maximum 0" in f for f in gate.failures)

    def test_check_eval_gate_fails_closed_on_zero_queries(self):
        summary = BenchmarkSummary(
            total_queries=0,
            overall_hit_rate_at_3=0.0,
            overall_hit_rate_at_5=0.0,
            overall_mrr=0.0,
            error_count=0,
            category_metrics={},
            query_results=[],
        )
        gate = check_eval_gate(summary, self._thresholds())
        assert gate.passed is False
        assert "No evaluation queries were executed" in gate.failures


class TestEvalCLI:
    def test_cli_parser_registers_eval(self):
        parser = build_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["eval", "--help"])
        assert exc.value.code == 0

    def test_cli_eval_enforce_gate_blocks_bad_retriever(self, capsys):
        bad_retriever = RunnableLambda(
            lambda _: [Document(page_content="unrelated", metadata={"doc_id": "wrong_doc"})]
        )
        with (
            patch("navy_rag.cli.eval.validate_settings"),
            patch("navy_rag.cli.eval.get_retriever", return_value=bad_retriever),
        ):
            code = main(["eval", "--enforce-gate"])

        captured = capsys.readouterr().out
        assert code == 1
        assert "EVALUATION GATE FAILED:" in captured

    def test_cli_eval_enforce_gate_blocks_all_error_retriever(self, capsys):
        failing_retriever = MagicMock()
        failing_retriever.invoke.side_effect = ConnectionError("backend down")
        with (
            patch("navy_rag.cli.eval.validate_settings"),
            patch("navy_rag.cli.eval.get_retriever", return_value=failing_retriever),
        ):
            code = main(["eval", "--enforce-gate"])

        captured = capsys.readouterr().out
        assert code == 1
        assert "Retrieval Errors:        50" in captured
        assert "EVALUATION GATE FAILED:" in captured

    def test_cli_eval_enforce_gate_passes_healthy_retriever(self, capsys):
        doc_by_query = {q.query: q.expected_doc_ids[0] for q in load_benchmark_dataset()}
        healthy_retriever = RunnableLambda(
            lambda q_text: [
                Document(page_content="match", metadata={"doc_id": doc_by_query[q_text]})
            ]
        )
        with (
            patch("navy_rag.cli.eval.validate_settings"),
            patch("navy_rag.cli.eval.get_retriever", return_value=healthy_retriever),
        ):
            code = main(["eval", "--enforce-gate"])

        captured = capsys.readouterr().out
        assert code == 0
        assert "EVALUATION GATE PASSED." in captured

    def test_cli_eval_reporting_mode_without_gate_returns_zero(self):
        bad_retriever = RunnableLambda(
            lambda _: [Document(page_content="unrelated", metadata={"doc_id": "wrong_doc"})]
        )
        with (
            patch("navy_rag.cli.eval.validate_settings"),
            patch("navy_rag.cli.eval.get_retriever", return_value=bad_retriever),
        ):
            code = main(["eval"])

        assert code == 0

    def test_cli_eval_threshold_override_enforces_gate(self):
        bad_retriever = RunnableLambda(
            lambda _: [Document(page_content="unrelated", metadata={"doc_id": "wrong_doc"})]
        )
        with (
            patch("navy_rag.cli.eval.validate_settings"),
            patch("navy_rag.cli.eval.get_retriever", return_value=bad_retriever),
        ):
            code = main(["eval", "--min-hit-rate-at-5", "0.90"])

        assert code == 1

    def test_policy_sync_workflow_enforces_eval_gate(self):
        workflow_path = (
            Path(__file__).resolve().parents[1] / ".github" / "workflows" / "policy-sync.yml"
        )
        workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        steps = workflow["jobs"]["policy-sync"]["steps"]
        step_names = [s.get("name", "") for s in steps]
        gate_idx = step_names.index("Run Unit Test & Golden Evaluation Gate on Policy Change")
        persist_idx = step_names.index("Persist Updated Corpus and Vector Index to GCS")
        deploy_idx = step_names.index("Trigger Cloud Build Deployment on Policy Change")

        assert gate_idx < persist_idx < deploy_idx
        assert "navy-rag eval --method hybrid --enforce-gate" in steps[gate_idx]["run"]
