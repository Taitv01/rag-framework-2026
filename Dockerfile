# syntax=docker/dockerfile:1.7

ARG PYTHON_BASE=python:3.11-slim-trixie
FROM ${PYTHON_BASE} AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface

WORKDIR /app

FROM base AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY requirements.txt ./
RUN pip install --upgrade "pip>=26.3" "setuptools>=78.1.1" "wheel>=0.46.2" \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt \
    && pip check \
    && python -m pip uninstall -y pip

FROM base AS runtime

# Patch the runtime OS and the base interpreter's packaging tools as well as
# the venv. The headless API does not need X11/OpenGL/GLib GUI libraries.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python -m pip install --no-cache-dir --upgrade \
        "pip>=26.3" "setuptools>=78.1.1" "wheel>=0.46.2" \
    && rm -f /usr/local/lib/python3.11/ensurepip/_bundled/*.whl \
    && /usr/local/bin/python -m pip check \
    && /usr/local/bin/python -m pip uninstall -y pip \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser

# Pip is a build-time tool only. Remove the complete installed package in
# both environments (including its vendor BOM), not individual SBOM records.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY src ./src
COPY examples ./examples
COPY README.md pyproject.toml ./

# Runtime code and installed dependencies are root-owned; only data/log/cache
# paths are writable by the application user.
RUN mkdir -p /app/data /app/logs /app/.cache/huggingface \
    && chown -R appuser:appuser /app/data /app/logs /app/.cache/huggingface

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5).read()"

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
