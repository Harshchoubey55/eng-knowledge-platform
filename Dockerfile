# syntax=docker/dockerfile:1
# Engineering Knowledge Platform: API + web UI.
# Behind a TLS-intercepting proxy, pass its CA bundle as an optional build secret (not stored in the image):
#   docker build --secret id=extra_ca,src=/path/to/ca-bundle.crt .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EKP_MODEL_DIR=/app/models
WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml README.md ./
COPY src/ekp/__init__.py src/ekp/__init__.py
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -f /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install hatchling editables ".[postgres]" && pip uninstall -y ekp

COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./
COPY data ./data
COPY eval ./eval
# Editable on purpose: config resolves data/ and eval/ relative to the source tree.
RUN pip install --no-deps --no-build-isolation -e .

# Embedding model, downloaded once at build time and verified against its SHA-256.
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -f /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca; fi; \
    python -c "from ekp.config import Settings; from ekp.embedding.embedders import ensure_minilm; ensure_minilm(Settings().model_dir)"

RUN useradd --create-home --uid 10001 ekp && mkdir -p /app/var && chown -R ekp /app/var /app/eval/reports
USER ekp

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
CMD ["sh", "-c", "ekp db-upgrade && ekp ingest data/corpus --if-empty && ekp serve --host 0.0.0.0 --port 8000"]
