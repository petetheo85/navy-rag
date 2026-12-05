"""Data models for RAG evaluation benchmarks."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BenchmarkQuery(BaseModel):
    """A single ground-truth recruiting inquiry."""

    id: str
    category: str
    query: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_citations: list[str] = Field(default_factory=list)
    ground_truth_answer: str
    key_facts: list[str] = Field(default_factory=list)


class QueryEvalResult(BaseModel):
    """Retrieval evaluation result for an individual query."""

    query_id: str
    category: str
    query: str
    expected_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    retrieved_instructions: list[str]
    hit_at_3: bool
    hit_at_5: bool
    reciprocal_rank: float
    error: str | None = None


class CategoryMetrics(BaseModel):
    """Aggregate metrics for a specific domain category."""

    category: str
    total_queries: int
    hit_rate_at_3: float
    hit_rate_at_5: float
    mrr: float


class BenchmarkSummary(BaseModel):
    """Comprehensive evaluation summary across the benchmark dataset."""

    total_queries: int
    overall_hit_rate_at_3: float
    overall_hit_rate_at_5: float
    overall_mrr: float
    error_count: int = 0
    category_metrics: dict[str, CategoryMetrics]
    query_results: list[QueryEvalResult]


class EvalGateThresholds(BaseModel):
    """Minimum quality and error tolerances required to pass the evaluation gate."""

    min_hit_rate_at_3: float = Field(ge=0.0, le=1.0)
    min_hit_rate_at_5: float = Field(ge=0.0, le=1.0)
    min_mrr: float = Field(ge=0.0, le=1.0)
    max_errors: int = Field(default=0, ge=0)


class EvalGateResult(BaseModel):
    """Outcome of checking a benchmark summary against gate thresholds."""

    passed: bool
    thresholds: EvalGateThresholds
    failures: list[str] = Field(default_factory=list)
