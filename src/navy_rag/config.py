"""Application configuration via Pydantic BaseSettings."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_default_base_dir() -> Path:
    """Resolve project base directory with fallback for non-editable package installs."""
    src_root = Path(__file__).resolve().parents[2]
    if (src_root / "data" / "manifests" / "corpus_manifest.yaml").exists():
        return src_root
    cwd = Path.cwd().resolve()
    for directory in (cwd, *cwd.parents):
        if (directory / "data" / "manifests" / "corpus_manifest.yaml").exists():
            return directory
    return src_root


class Settings(BaseSettings):
    """Central configuration for Navy RAG pipelines and services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    base_dir: Path = Field(default_factory=_resolve_default_base_dir)

    @computed_field
    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @computed_field
    @property
    def chroma_db_dir(self) -> Path:
        return self.base_dir / "chroma_db"

    @computed_field
    @property
    def logs_dir(self) -> Path:
        return self.base_dir / "logs"

    @computed_field
    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @computed_field
    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifests" / "corpus_manifest.yaml"

    @computed_field
    @property
    def ingestion_manifest_path(self) -> Path:
        return self.raw_data_dir / "_ingestion_manifest.json"

    @computed_field
    @property
    def sync_report_path(self) -> Path:
        return self.raw_data_dir / "_sync_report.json"

    @computed_field
    @property
    def certs_dir(self) -> Path:
        return self.base_dir / "certs"

    # Listeners bind to 127.0.0.1 and this is not configurable
    api_host: Literal["127.0.0.1"] = "127.0.0.1"
    api_port: int = 8000

    # Bronze layer & DoD PKI settings
    dod_ca_bundle: Path | None = None
    bronze_s3_bucket: str | None = None
    bronze_s3_prefix: str = "bronze/raw"
    download_timeout_seconds: int = Field(default=60, gt=0)
    sync_cadence_days: dict[str, int] = Field(
        default_factory=lambda: {
            "daily": 1,
            "weekly": 7,
            "monthly": 30,
            "quarterly": 90,
        }
    )
    milpersman_sync_cadence: Literal["daily", "weekly", "monthly", "quarterly"] = "quarterly"
    uniform_regs_sync_cadence: Literal["daily", "weekly", "monthly", "quarterly"] = "monthly"

    # Provider API keys
    google_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    # Observability
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "navy-rag"

    # Model configuration
    llm_provider: Literal["google_genai", "openai", "anthropic"] = "google_genai"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = Field(default=0.3, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=2048, gt=0)

    # Embeddings
    embedding_provider: Literal["google", "openai", "huggingface"] = "google"
    embedding_model: str = "gemini-embedding-001"

    # Vector store
    chroma_collection: str = "navy_docs"

    # Retrieval parameters
    retrieval_k: int = Field(default=6, gt=0)
    retrieval_method: Literal["hybrid", "mmr", "similarity"] = "hybrid"
    mmr_fetch_k: int = Field(default=25, gt=0)
    mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)
    hybrid_dense_weight: float = Field(default=0.60, ge=0.0, le=1.0)
    hybrid_bm25_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    hybrid_rrf_k: int = Field(default=60, gt=0)
    max_chunks_per_doc: int = Field(default=3, gt=0)
    query_expansion_enabled: bool = True
    citation_mode: str = "DOC-ID"

    # Evaluation gate thresholds
    eval_min_hit_rate_at_3: float = Field(default=0.85, ge=0.0, le=1.0)
    eval_min_hit_rate_at_5: float = Field(default=0.90, ge=0.0, le=1.0)
    eval_min_mrr: float = Field(default=0.80, ge=0.0, le=1.0)
    eval_max_errors: int = Field(default=0, ge=0)

    # Ingestion chunking
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    allowed_audiences: list[str] = ["public", "internal"]
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    def get_system_specs(self) -> dict[str, str]:
        """Return structured system configuration metadata for status display."""
        if self.retrieval_method == "hybrid":
            w_d = int(round(self.hybrid_dense_weight * 100))
            w_b = int(round(self.hybrid_bm25_weight * 100))
            retrieval_label = f"HYBRID RRF {w_d}/{w_b} (k={self.retrieval_k})"
            store_label = "ChromaDB + BM25"
        else:
            retrieval_label = f"{self.retrieval_method.upper()} (k={self.retrieval_k})"
            store_label = "ChromaDB"

        query_engine = "Lexicon + Rewrite" if self.query_expansion_enabled else "Standard"
        return {
            "model": self.llm_model,
            "embeddings": self.embedding_model,
            "vector_store": store_label,
            "retrieval": retrieval_label,
            "query_engine": query_engine,
            "citations": f"Verified [{self.citation_mode}]",
        }


def configure_pyspark_env() -> None:
    """Set PySpark driver and worker Python to current runtime executable."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def validate_settings(target_settings: Settings | None = None) -> None:
    """Validate runtime credentials at startup, failing fast on missing or placeholder values."""
    resolved = target_settings or settings
    key_map = {
        "google_genai": ("GOOGLE_API_KEY", resolved.google_api_key),
        "openai": ("OPENAI_API_KEY", resolved.openai_api_key),
        "anthropic": ("ANTHROPIC_API_KEY", resolved.anthropic_api_key),
    }

    env_var_name, key_value = key_map.get(resolved.llm_provider, (None, None))
    if not env_var_name:
        raise ValueError(f"Unsupported LLM provider '{resolved.llm_provider}'")

    if not key_value or not key_value.strip():
        raise ValueError(
            f"Missing required environment variable '{env_var_name}' "
            f"for provider '{resolved.llm_provider}'"
        )

    clean_value = key_value.strip()
    placeholder_tokens = ("your_", "placeholder", "xxx", "todo")
    if any(token in clean_value.lower() for token in placeholder_tokens) or len(clean_value) < 16:
        raise ValueError(
            f"Invalid or placeholder secret in environment variable '{env_var_name}'"
        )


settings = Settings()
