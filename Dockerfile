# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies for C-extensions
RUN DEBIAN_FRONTEND=noninteractive apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies into an isolated virtual environment
COPY pyproject.toml constraints.txt ./

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --upgrade pip && \
    mkdir -p src/navy_rag && touch src/navy_rag/__init__.py && \
    /opt/venv/bin/pip install --no-cache-dir -c constraints.txt .

# Copy full application source code and install package without reinstalling dependencies
COPY src/ src/
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps .

# Runtime container
FROM python:3.11-slim AS runner

WORKDIR /app

# Install minimal runtime utilities (curl for container healthchecks)
RUN DEBIAN_FRONTEND=noninteractive apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV PORT=1775

# Create non-root user and writable logs directory before copying large data layers
RUN groupadd -r appuser && useradd -r -g appuser -d /app appuser && \
    mkdir -p logs && chown -R appuser:appuser /app

# Copy static corpus data before /opt/venv and use --chown so code-only edits
# reuse the ~504 MB corpus layers instead of invalidating or duplicating them.
COPY --chown=appuser:appuser data/manifests/ data/manifests/
COPY --chown=appuser:appuser data/raw/ data/raw/
COPY --chown=appuser:appuser chroma_db/ chroma_db/
COPY --chown=appuser:appuser assets/ assets/

# Copy prebuilt virtual environment and Streamlit entrypoint last
COPY --from=builder --chown=appuser:appuser /opt/venv /opt/venv
COPY --chown=appuser:appuser app.py ./

USER appuser

EXPOSE 1775

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl --fail http://127.0.0.1:${PORT}/_stcore/health || exit 1

# Cloud Run injects PORT; Streamlit binds to 0.0.0.0 inside the container
ENTRYPOINT ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
