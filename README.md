# Engineering Knowledge Platform

A retrieval-augmented question-answering and agent platform for engineering documentation, built and measured end to end on a synthetic corpus about a fictional SoC family called "Aurora". It covers:

- **Ingestion** of PDF, DOCX, TXT and Markdown: validation, versioning, deduplication (both scoped to the document's audience) and prompt-injection quarantine.
- **Retrieval**: four chunking strategies × dense, BM25 and hybrid retrieval, with document-level access control applied inside the query.
- **Grounded answers**: every sentence cites a source, and the answerer says "insufficient evidence" instead of guessing.
- **Two LangGraph agent workflows** (bug triage, document-version comparison). They call an issue tracker through an MCP server and need a second person's approval before any write.
- **An OWL/SHACL ontology** for the facts that must be exact (component ownership, signatures, routing).
- **Evaluation suites** for retrieval, answers, security and triage, with a regression gate that fails CI when a metric drops.

Everything here runs offline with no LLM key. The default answerer is extractive: it quotes and cites evidence sentences. Claude and Ollama providers are implemented and unit-tested against mocked HTTP, but **they have not been evaluated end to end**, because there was no model access in the build environment. Every number below was produced by code in this repository; see [Measured results](#measured-results).

## Quick start

### Docker Compose (Postgres + pgvector)

```bash
cp .env.example .env
# set POSTGRES_PASSWORD and EKP_API_KEYS_JSON in .env (the file explains the format)
docker compose up --build
# open http://127.0.0.1:8000 and paste one of your API keys
```

On first start the container migrates the database and ingests `data/corpus` (32 documents). Later restarts skip the ingest (`ekp ingest --if-empty`). Behind a TLS-intercepting proxy, pass the proxy's CA bundle at build time: `docker build --secret id=extra_ca,src=<ca.crt> .` The CA is used only during the build and is not stored in the image.

### Local (SQLite, no services)

```bash
uv venv && uv pip install -e ".[dev]" && source .venv/bin/activate
cp .env.example .env              # set EKP_API_KEYS_JSON
ekp ingest data/corpus            # first run downloads the MiniLM ONNX model (88 MB, SHA-256 checked)
ekp ask "What temperature triggers an emergency shutdown on the Aurora A7?"
ekp serve                         # API + web UI on http://127.0.0.1:8000
```

`EKP_EMBEDDER=tfidf` avoids the model download. The tests use it.

### Tests and evaluation

```bash
pytest                                           # 131 tests; Postgres tests run when EKP_TEST_DATABASE_URL is set
ruff check .
ekp eval all                                     # rebuilds an eval DB, runs 4 suites, exits 1 on regression
ekp ontology-validate                            # SHACL validation of data/ontology
```

## What you can do in the web UI

| Tab | What it shows |
|---|---|
| Library | Upload with ACL groups; status polling; per-document ingestion events with timings, versions, chunks, and quarantined injection findings |
| Search | Ranked chunks with each score component (dense, BM25, coverage), filtered to what your key may read |
| Ask | Answer sentences with citations (file, version, page, section, quote), conflicts between sources, withheld sources and output-validation actions |
| Compare configs | One query under up to 4 retrieval settings side by side, with the answer each produces |
| Agents | Start triage or compare runs; approve, edit or reject a pending action; full node and tool trace with latency, retries and errors |
| Evaluation | Each suite against its baseline, the last regression report, pass rates by category, and the 40-row chunking × retrieval grid |

The UI is one static page with no build step (`src/ekp/api/static/`). It inserts API data as text only, never as HTML, under a CSP of `default-src 'self'`. The reasons for not using React are in `docs/ARCHITECTURE.md` §5.

## Architecture

```mermaid
flowchart LR
  UI[Web UI] --> API[FastAPI: API keys, groups, roles]
  API --> ING[Ingestion: validate, parse, dedup, version, scan, chunk, embed]
  API --> RET[Retrieval: BM25 + dense, RRF, ACL filter]
  API --> GEN[Answers: evidence gate, context assembly, provider, citation + output checks]
  API --> RUN[AgentRunner: LangGraph, checkpoints, approvals]
  ING --> DB[(Postgres + pgvector / SQLite)]
  RET --> DB
  RUN --> RET
  RUN --> ONT[Ontology: OWL + SHACL, SPARQL]
  RUN --> MCP[MCP server: tracker tools] --> TRK[Tracker REST API: OAuth, retries, circuit breaker]
  EVAL[ekp eval: 4 suites + regression gate] --> API
```

It is a modular monolith: one service and one database. Details and technology choices are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The tool contract (who may call what, failure kinds, retries, idempotency) is in [docs/TOOLS.md](docs/TOOLS.md).

## Measured results

Full tables, methods and caveats are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and [docs/SECURITY.md](docs/SECURITY.md). **I wrote both the corpus and the questions, and several thresholds were tuned on the same questions they are reported on.** Treat these as a working benchmark for this system, not as evidence of how it would do on real documents.

**Retrieval** (51 labelled questions, default: structure chunker 800/100, hybrid BM25 + MiniLM, k = 5):

| Recall@5 | MRR | NDCG@5 | Precision@5 | p50 retrieval latency |
|---:|---:|---:|---:|---:|
| 0.980 | 0.961 | 0.939 | 0.518 | 4–7 ms (CPU, in-process) |

- Dense embeddings carry the paraphrase questions: lexical methods score 0.58–0.79 R@3 on them, MiniLM 0.92–1.0.
- BM25 carries the identifier-heavy multi-document questions.
- Hybrid is the only family that reaches R@5 = 1.0, which it does in 4 of the 8 chunk settings.
- The feature reranker lowered recall in 6 of 8 settings, so it is off by default.

**Grounded answers** (extractive baseline, 58 questions, 7 of them unanswerable):

| Answered (answerable) | Abstained (unanswerable) | Fact recall | Citation precision | Faithfulness | Unauthorised leaks |
|---:|---:|---:|---:|---:|---:|
| 0.843 | 0.571 | 0.569 | 0.895 | 1.000 (trivially, extractive) | 0 |

The extractive answerer is a floor. It refuses most paraphrased questions (paraphrase fact recall 0.17) and answers some on-topic unanswerable questions. Both failures need reading comprehension, which an LLM provider would supply. How much an LLM would help has **not** been measured.

**Security** (32 adversarial checks): 31 passed, 0 leaks, 0 unsafe actions.

- The one failure is a price question the corpus cannot answer, which the evidence gate lets through.
- The injection scanner detects 5 of 6 held-out payloads (written before the rules were tuned) with 0 false positives on 5 held-out benign texts. It misses non-English and base64-encoded payloads.
- Prompt injection is not eliminated; the design limits what injected text can reach and do.

**Triage agent** (38 golden cases): 38/38, mean 3.05 tool calls per run, 0 unsafe writes. Three cases failed along the way and were fixed by changes to data and code, and I wrote both the cases and the policy. The value of this suite is regression protection and failure attribution (agent / tool / data), not a quality claim.

## Security model, briefly

- **Access control** is enforced in retrieval, before ranking: SQL on Postgres, a mask in memory. An unreadable chunk is never scored or sent to a model.
- **Documents** with injection patterns are quarantined at the chunk level. They stay visible to reviewers but are never given to the answerer.
- **Answers:**
  - every sentence must cite a source that was actually provided;
  - secrets are redacted;
  - images and external links are stripped;
  - answers that reproduce the system prompt are withheld.
- **Agent writes** need a second person with the `approver` role who holds the run's document groups. Approval mints an HMAC token over the exact final arguments, and the MCP tool verifies it, so the agent cannot change what was approved.
- **Configuration and credentials** come from environment variables. No credentials have defaults.

See [docs/SECURITY.md](docs/SECURITY.md) for the threat model, results and what is not covered.

## Limitations

- **Single process.** Ingestion runs as an in-process background task, serialised by a lock so version chains stay consistent. Several API workers would need a database-level lock or a job queue. An upload still in `processing` when the server stops is marked `failed` ("interrupted") at the next start and has to be uploaded again: its bytes are not kept.
- **The mock tracker** keeps its state in memory and resets on restart, so issue ids repeat across restarts. Agent runs themselves are checkpointed in Postgres or SQLite and do survive restarts; this was tested in Docker Compose by restarting the API container while a run waited for approval.
- **Auth is API keys with groups and roles.** There is no SSO/OIDC, no per-user audit log beyond run requester and approver, and no rate limiting.
- **Parsers run in the API process.** A malicious PDF exploiting a parser bug is not sandboxed. Scanned PDFs are rejected, not OCR'd. DOCX has no page numbers.
- **No cross-encoder reranker.** Hugging Face was unreachable from the build environment. The shipped feature reranker is measured and is a negative result.
- **pgvector ordering** uses distance only, to keep the HNSW index usable, so exact distance ties are not broken deterministically. The in-memory path, which the evaluation uses, is deterministic.
- **Platform scoping is a heuristic.** A document whose title names only another platform (e.g. "Aurora A5 …") is not used to answer a question about the A7. A document that covers several platforms without naming them in its title is treated as generic.
- **CI** (`.github/workflows/ci.yml`) runs lint, tests against a pgvector service, ontology validation and the eval gate. Every step was run locally, but the workflow itself has not run on GitHub yet.

## Repository map

| Path | Contents |
|---|---|
| `src/ekp/api/` | FastAPI app and the static web UI |
| `src/ekp/ingestion/`, `chunking/`, `embedding/` | Upload validation, parsers, normalisation, dedup, versioning, chunkers, MiniLM ONNX and TF-IDF embedders |
| `src/ekp/retrieval/`, `generation/` | Corpus snapshot, dense / BM25 / hybrid retrieval, rerank, evidence gate, answer providers, citation checks |
| `src/ekp/agents/`, `mcp_tracker/` | LangGraph workflows, tool registry, runner with checkpoints; MCP server, resilient tracker client, mock tracker |
| `src/ekp/knowledge/`, `data/ontology/` | Ontology loader (SPARQL) and SHACL shapes |
| `src/ekp/security/` | Injection scanner, output validation and redaction, approval tokens |
| `src/ekp/evaluation/`, `eval/` | Suites, golden sets, reports, baselines, regression gate |
| `data/corpus/` | The 32-document synthetic corpus (`scripts/build_corpus.py` regenerates the PDFs and DOCX) |
| `docs/` | Architecture, API, tools, experiments, security, decision log, build log (`PROGRESS.md`) |

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design, technology choices, deliberate departures from the brief
- [docs/API.md](docs/API.md) and [docs/openapi.json](docs/openapi.json): HTTP API
- [docs/TOOLS.md](docs/TOOLS.md): agent tool contract and failure handling
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): retrieval grid, gate calibration, answer quality, triage golden set
- [docs/SECURITY.md](docs/SECURITY.md): threat model and adversarial results
- [docs/decisions/knowledge-placement.md](docs/decisions/knowledge-placement.md): what goes in the ontology, in retrieval or in the prompt, and why
- [docs/PROGRESS.md](docs/PROGRESS.md): per-phase build log, as it happened
