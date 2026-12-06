# Navy RAG

[![Live Demo](https://img.shields.io/badge/Demo-Google%20Cloud%20Run-4285F4?logo=googlecloud&logoColor=white)](https://navy-rag-676509381448.us-central1.run.app)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Retrieval-augmented generation system for U.S. Navy recruiting policies, built with Google Gemini, LangGraph, and ChromaDB. Indexes 18 core naval and defense directives (COMNAVCRUITCOMINST, MANMED, DoDI, OPNAVINST, SECNAV, BUPERSINST), 49 MILPERSMAN articles, and 7 NAVPERS 15665J uniform regulation chapters (12,424 chunks) to return grounded answers with page-level citations.

> **Disclaimer:** Unofficial demonstration system. Not affiliated with, endorsed by, or representing the U.S. Navy or the Department of Defense. Verify official policy through authorized recruiting and command channels.

## Quick Demo

Hosted UI: [navy-rag on Cloud Run](https://navy-rag-676509381448.us-central1.run.app)

Three queries to verify citation grounding and scope guardrails:

1. **Citation lookup:** `"What is the Navy tattoo policy?"` — returns policy thresholds grounded in `NAVPERS 15665J Ch. 2`.
2. **Eligibility / waiver lookup:** `"Can a prior-service applicant with an RE-4 code enlist?"` — returns non-waiverable eligibility criteria from `MILPERSMAN 1133-020`.
3. **Scope guardrail:** `"How do I bake sourdough bread?"` — refuses as out of scope without running vector retrieval.

Run locally against the checked-in ChromaDB index:

```bash
# Streamlit web interface
streamlit run app.py

# Read only FastAPI service
uvicorn navy_rag.api.main:app --host 127.0.0.1 --port 8000
```

## Architecture

```
User Inquiry
     │
     ▼
Streamlit Web UI / Read-Only FastAPI (/api/chat, /api/health)
     │
     ▼
LangGraph State Machine
  ├── Scope Classifier        (in_scope_with_docs | in_scope_no_docs | out_of_scope)
  ├── Lexicon & Query Rewrite (military acronyms & conversational follow-up context)
  ├── Hybrid RRF Retrieval    (Dense MMR + BM25 with directive diversity cap)
  ├── Grounding Check         (minimum chunk count & lexical overlap; 1 retry on miss)
  └── Grounded Generation     (fail-closed [DOC-N] citation check -> recruiter referral on miss)
```

All generation paths—including FastAPI `stream=true` requests—execute through the full LangGraph workflow and fail-closed citation filter. Uncited responses or invalid `DOC-N` references return no sources and route to a recruiter referral message rather than falling back to retrieved context.

### Hybrid Retrieval & Corpus Skew

Two occupational manuals (`NAVPERS 18068F` Volumes I and II) make up 50% of the vector index (6,206 of 12,424 chunks). To prevent high-volume manuals from crowding out smaller directives during dense similarity search:

- **Weighted Reciprocal Rank Fusion (RRF):** Combines dense vector search (`0.60` weight) with metadata-enriched BM25 keyword search (`0.40` weight).
- **Directive Diversity Cap:** Restricts the top-3 results to distinct directives and caps total chunks per directive at 3.
- **Lexicon Expansion:** Expands Navy acronyms and designators (e.g., `RE-3`, `MEPS`, `PRT`, `CWT`, `BUMED`) into full directive terminology prior to retrieval.

Evaluated on `data/evals/golden_dataset.yaml` (50 queries) against the checked-in 12,424-chunk corpus (`k=6`, Hybrid RRF 60/40). Metrics report document-level retrieval any-hit rate (`Hit@K`, fraction of queries with at least one expected directive in the top K) and `MRR`, not answer correctness:

| Metric | Dense MMR | Hybrid RRF |
|---|---|---|
| **Hit@3 (any-hit)** | 86.0% | **100.0%** |
| **Hit@5 (any-hit)** | 92.0% | **100.0%** |
| **MRR** | 0.860 | **0.933** |

### Differential Policy Synchronization

`navy-rag sync` keeps the corpus aligned with upstream DoD and MyNavyHR publications without re-embedding unchanged documents:

- **Tiered Cadences & Conditional Probing:** Directives run on `weekly`, `monthly`, and `quarterly` schedules using HTTP `HEAD` (`ETag`, `Last-Modified`, `Content-Length`) and `curl_cffi` TLS impersonation for Akamai-protected `.navy.mil` hosts.
- **Atomic Staged Replacement:** Changed PDFs are hashed (`SHA-256`) and staged under generation-scoped chunk IDs, verified in ChromaDB, and committed before retiring superseded chunk IDs; mid-batch failures roll back staged chunks and leave the prior index intact.
- **Gated CI Pipeline:** `.github/workflows/policy-sync.yml` runs `pytest` and `navy-rag eval --method hybrid --enforce-gate` before persisting updated state to GCS or triggering Cloud Build.

## Setup

```bash
git clone https://github.com/petetheo85/navy-rag.git
cd navy-rag

python -m venv venv && source venv/bin/activate
pip install -c constraints.txt -e ".[dev]"
cp .env.example .env
```

`constraints.txt` pins the tested Python 3.11 dependency graph used by CI and Docker (refresh via `uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 -o constraints.txt`).

Set `GOOGLE_API_KEY` in `.env` (validated at startup; placeholder or missing keys fail fast):

```bash
GOOGLE_API_KEY=your_google_api_key_here
```

Optional CLI sync commands:

```bash
navy-rag sync --respect-cadence   # Probe due directives only
navy-rag sync --all               # Probe all directives and crawlers immediately
navy-rag sync --dry-run           # Check upstream headers without modifying disk or index
```

## Tests & Evaluation

```bash
# Run unit and integration tests
pytest tests/

# Run linter
ruff check src/ tests/ app.py

# Run the 50-query retrieval gate (exits nonzero below thresholds or on retrieval errors)
navy-rag eval --method hybrid --enforce-gate
```

The test suite verifies fail-closed citation parsing and graph routing, FastAPI streaming guardrail parity and threadpool offloading, CLI evaluation gate enforcement, and failure-injection rollback against ChromaDB.

## Known Limitations

- **Buffered API streaming:** `POST /api/chat` with `stream=true` runs the full LangGraph pipeline and citation verification before writing the response; token-level streaming with structured SSE citation events is not implemented.
- **Local CORS configuration:** FastAPI binds to `127.0.0.1` for local development with wildcard CORS (`*`); restrict `allow_origins` before exposing FastAPI directly behind a reverse proxy.
- **Retrieval-only CI gate:** `navy-rag eval --enforce-gate` enforces document-level `Hit@3`, `Hit@5`, `MRR`, and zero retrieval errors; automated answer faithfulness and citation-precision scoring are not yet gated in CI.
- **CLI-only administration:** Ingestion and policy synchronization run exclusively via the CLI and GitHub Actions (`navy-rag ingest`, `navy-rag sync`) with no HTTP admin endpoints.
- **PySpark smoke test dependency:** `tests/test_spark.py` requires a local Java Runtime (`JDK`); run `pytest tests/ --ignore=tests/test_spark.py` in environments without Java.

## Project Structure

```
navy-rag/
├── .github/workflows/
│   └── policy-sync.yml         # Scheduled GitHub Actions sync, eval gate & deployment
├── src/navy_rag/
│   ├── config.py               # Environment & settings configuration
│   ├── llm/provider.py         # LLM client initialization
│   ├── ingestion/
│   │   ├── downloader.py       # Bronze-layer downloader & HTTP conditional probing
│   │   ├── loader.py           # PDF loader, metadata normalization & SHA-256 hashing
│   │   ├── chunker.py          # Token-aware recursive text chunking
│   │   ├── embedder.py         # ChromaDB client & atomic differential chunk updates
│   │   ├── sync.py             # Differential policy sync orchestrator
│   │   └── crawlers/           # MILPERSMAN and NAVPERS 15665J crawlers
│   ├── retrieval/
│   │   ├── retriever.py        # Retriever factory with audience filtering
│   │   ├── hybrid.py           # Weighted RRF & directive diversity enforcement
│   │   └── query_processor.py  # Military acronym expander & query contextualizer
│   ├── chain/
│   │   ├── prompts.py          # System and classification prompts
│   │   ├── rag_chain.py        # LCEL synthesis chain & fail-closed [DOC-N] parser
│   │   └── graph.py            # LangGraph state machine & guardrails
│   ├── evals/                  # Benchmark evaluation harness & threshold gate
│   ├── cli/                    # CLI subcommand adapters
│   └── api/                    # Read-only FastAPI route handlers (/api/chat, /api/health)
├── assets/                     # UI assets and stylesheet
├── data/
│   ├── manifests/              # Declarative corpus manifest (YAML)
│   ├── evals/                  # 50-query golden benchmark dataset
│   └── raw/                    # Source PDFs and crawled sub-corpora
├── app.py                      # Streamlit web interface
└── tests/                      # Pytest suite
```
