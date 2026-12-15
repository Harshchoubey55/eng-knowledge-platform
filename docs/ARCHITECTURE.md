# Architecture

This document is the Phase 1 plan: the engineering problems, the technology choices and why, the component
boundaries, the data flow, and the roadmap. It also records where I deliberately departed from the original brief.

## 1. What the system has to get right

An enterprise RAG + agent platform is mostly a data-quality and control problem, not a model problem. The hard parts are:

| Problem | Why it is hard | Where it is handled |
|---|---|---|
| Heterogeneous input | PDFs lose structure, DOCX has styles not headings, scanned files have no text | `ingestion/parsers.py` normalises every format to `ParsedDocument` (pages + sections) |
| Re-ingestion and versions | The same manual is uploaded twice, or a new revision replaces an old one | `ingestion/pipeline.py`: content hash dedup, (title, source) version chain |
| Chunk boundaries | A fact split across chunks is unretrievable; a chunk without its heading is ambiguous | `chunking/`: four strategies, compared on the same eval set |
| Vocabulary mismatch | Users say "camera crashes", docs say `ISP_TIMEOUT` | Hybrid retrieval: BM25 for identifiers, dense for paraphrase, fused with RRF |
| Grounding | LLMs answer fluently without evidence | `generation/`: evidence-only prompt, citation validation, explicit insufficient-evidence result |
| Access control | Retrieval that ignores ACLs leaks documents through answers | ACL filter applied *inside* retrieval, before ranking, never by asking the LLM |
| Untrusted content | Uploaded documents can contain instructions ("ignore previous instructions...") | `security/`: ingestion-time injection scanning, evidence fencing, output validation |
| Agent control | Open-ended tool loops are expensive and unpredictable | `agents/`: LangGraph state machines with fixed tools per workflow, validated inputs, step limits, approval interrupts |
| Knowing it works | "The vector search returned something" is not evidence of quality | `evaluation/`: retrieval metrics, answer metrics, adversarial suite, regression baseline in CI |

## 2. Shape: a modular monolith

One Python service (FastAPI) and one database (PostgreSQL + pgvector). No message queue and no microservices. The
corpus sizes this targets (thousands of documents) do not need them, and every extra process adds deployment and
failure modes. Each layer is a package with a narrow interface, so a layer can be replaced (e.g. moving ingestion to
a worker) without touching the others.

```mermaid
flowchart LR
  UI[Static web UI] --> API
  CLI[CLI / CI] --> SVC
  subgraph Service [FastAPI modular monolith]
    API[api/ app: routes, schemas, API-key auth, roles] --> SVC[platform.py composition root]
    SVC --> ING[ingestion/ validate, parse, normalise, dedup, classify, version]
    ING --> CH[chunking/ fixed, recursive, sentence, structure]
    CH --> EMB[embedding/ MiniLM ONNX, TF-IDF]
    EMB --> IDX[(storage/ Postgres + pgvector or SQLite + numpy)]
    SVC --> RET[retrieval/ dense, BM25, hybrid RRF, rerank, ACL filter]
    RET --> IDX
    SVC --> GEN[generation/ grounded answers, citations, providers]
    GEN --> LLM{{LLM provider: extractive / Ollama / Claude}}
    SVC --> AG[agents/ LangGraph workflows]
    AG --> RET
    AG --> GEN
    AG --> MCP[mcp_tracker/ MCP server for issue tracker]
    AG --> ONT[knowledge/ OWL ontology + SHACL]
    SEC[security/ scanning, ACL, output validation] -.-> ING
    SEC -.-> RET
    SEC -.-> GEN
    EVAL[evaluation/ metrics, adversarial suite, baselines] --> SVC
  end
```

### Request flow: question answering

1. `POST /api/ask` → auth resolves the API key to a principal with groups and roles.
2. Request validation: length limits and types (Pydantic). Queries are **not** scanned for injection; the
   controls are on the documents and on the output (see `docs/SECURITY.md`).
3. Retriever runs BM25 and dense search **restricted to documents the principal may read and to the latest
   version unless asked otherwise**, fuses with reciprocal rank fusion, optionally reranks.
4. Evidence gate: if the best dense similarity and query coverage are both low, answer `insufficient_evidence`
   without calling a model.
5. Context assembly drops quarantined chunks and chunks from documents about another platform, then the provider
   (extractive, Ollama or Claude) gets every chunk fenced as untrusted data and returns sentences with source ids.
6. Output validation drops citations to sources that were not given, removes uncited sentences, redacts secrets,
   strips images and external links, and withholds answers that reproduce the system prompt.
7. The response carries answer, citations (document, version, page, section, quote), conflicts, latency and token
   usage.

### Ingestion flow

`upload → validate (size, extension, magic bytes) → [202 returned] → parse → normalise → sha256 → exact-duplicate
check → version link → near-duplicate check → classify → injection scan → chunk → embed → index → status=indexed`.
The request validates and registers the document; the rest runs as a background task. Each step writes an
`ingestion_events` row and updates `documents.status`, so failures are visible (`failed` + error message) instead of
silently missing documents. Processing is serialised by a lock, because version linking and duplicate checks read
then write: this is correct for one API process, not for several (see Limitations in the README).

Dedup, version links and near-duplicate warnings only connect documents with compatible ACLs
(`acl_covers` in `ingestion/pipeline.py`): an upload is a duplicate only of a document all its readers can already
read, and it supersedes only a document with the same audience. Without this, anyone could upload a file whose title
(or front-matter `source_key`) matches another group's document and mark that document stale, or learn its id and
title from the duplicate warning. At startup the API marks documents still in `processing` as `failed`
("interrupted"): their bytes were only held in memory, so they must be uploaded again.

## 3. Technology choices

Every dependency has one job. Anything not listed here is not used.

| Need | Choice | Why this and not the alternative |
|---|---|---|
| API | FastAPI + Pydantic v2 | Typed request/response validation and OpenAPI docs for free |
| Metadata, ACLs, versions, vectors | PostgreSQL 16 + pgvector | One transactional store: ACL and version filters run in the same SQL as the vector search. A separate vector DB would need its own copy of ACLs kept in sync |
| ORM + migrations | SQLAlchemy 2 + Alembic | Standard, supports both Postgres and SQLite |
| Local/test store | SQLite + numpy brute-force index | Tests and quick start run with no services. Same `VectorIndex` interface; pgvector path covered by integration tests |
| Embeddings | all-MiniLM-L6-v2 via ONNX Runtime | Same model as the Sentence-Transformers default, without PyTorch (≈80 MB instead of ≈2 GB). Model archive is fetched once and verified by SHA-256 |
| Offline embedding baseline | TF-IDF (numpy) | Zero downloads, deterministic, used in unit tests; also a useful baseline in the benchmark |
| Keyword retrieval | In-process BM25 (Okapi) | Postgres `ts_rank` is not BM25; at this corpus size an in-memory index rebuilt on ingest is simpler and exact |
| PDF / DOCX | pypdf / python-docx | Pure Python, page numbers from pypdf, heading styles from python-docx. No OCR (see limitations) |
| LLM | Provider interface: `extractive` (no model), `ollama` (local), `anthropic` (Claude) | The platform must be useful without a paid API; the extractive provider answers by quoting evidence sentences |
| Agent workflows | LangGraph | Used for what it is good at: explicit state, conditional edges, recursion limit as a hard step cap, `interrupt()` for human approval with a checkpointer. A hand-written loop would reimplement exactly these |
| Enterprise tool integration | MCP (Model Context Protocol) server for the issue tracker | Tools are served behind a protocol boundary with typed schemas, so the agent does not import tracker code; retry, auth and circuit breaking live in the wrapper |
| Structured domain knowledge | OWL ontology (rdflib) + SHACL (pyshacl) | Component ownership and dependencies are graph facts that must be exact; they are queried with SPARQL, not retrieved by similarity |
| UI | Static HTML + vanilla JS served by FastAPI | See §5 |
| Packaging | uv / pip, Docker Compose (app + Postgres) | |

**Not used:** LangChain (nothing here needs its abstractions; the retrieval and prompting code is short and explicit),
Celery/Redis (background tasks in-process are enough for the target scale), a separate vector database.

## 4. Component responsibilities

| Package | Responsibility | Key interface |
|---|---|---|
| `api/` | HTTP, API-key auth and roles, request/response schemas, error mapping, static UI | `create_app()` |
| `ingestion/` | Validation, parsing, normalisation, dedup, classification, versioning, status | `IngestionPipeline.register()` / `.process()` / `.ingest()` |
| `chunking/` | Four chunking strategies with size/overlap | `Chunker.split(ParsedDocument) -> list[Chunk]` |
| `embedding/` | Embedding models | `Embedder.embed(texts) -> ndarray` |
| `storage/` | ORM models, migrations, sessions | `Database` |
| `retrieval/` | Corpus snapshot, dense (in-memory or pgvector), BM25, hybrid RRF, rerank, ACL/version filters | `Retriever.retrieve(query, AccessFilter, k, mode) -> RetrievalResult` |
| `generation/` | Evidence gate, context assembly, providers, citation and output validation | `Answerer.answer(question, RetrievalResult) -> Answer` |
| `agents/` | Tool registry, LangGraph workflows, traces, approvals, checkpoints | `AgentRunner.start()` / `.decide()` |
| `mcp_tracker/` | Mock enterprise tracker API + MCP server wrapping it | MCP tools `search_issues`, `get_issue`, `get_oncall`, `create_issue` |
| `knowledge/` | Ontology loading, SPARQL, SHACL validation | `Ontology` |
| `security/` | Injection scanner, ACL policy, output validator, redaction | pure functions, unit tested |
| `evaluation/` | Datasets, retrieval + answer metrics, adversarial suite, baselines | `ekp eval ...` CLI |

## 5. Deliberate departures from the brief

- **No React/Next.js.** A static page with vanilla JS calling the JSON API shows every backend capability (upload,
  status, search, ask with citations, workflow traces with approval, eval dashboard) without adding a Node toolchain,
  a build step and a second dependency tree. If the UI grew, moving to React would not change the API.
- **ONNX MiniLM instead of the `sentence-transformers` package.** Same model family, a fraction of the image size,
  and it can be downloaded in this environment (Hugging Face is not reachable here; the ONNX export is served from
  a public S3 bucket). Parity with the PyTorch model is assumed, not measured here.
- **No cross-encoder reranker benchmarked.** Cross-encoders need a second model download from Hugging Face. The
  reranker interface exists and ships a lexical-overlap + MMR reranker that *is* measured; a cross-encoder is listed
  as future work rather than shipped untested.
- **In-process background ingestion instead of a job queue.** Status is persisted, but a crash mid-ingest leaves the
  document in `processing` until retried. Acceptable for a single-node deployment; documented as a limitation.
- **API-key auth with group membership instead of OAuth/SSO.** Enough to demonstrate document-level access control;
  identity federation is out of scope.

## 6. Agent workflows

Both are LangGraph `StateGraph`s with a fixed tool set per workflow, Pydantic-validated tool inputs, a step budget,
a trace record per node, and termination states. Neither is a free-form "decide which tool to call next" loop: the
graph decides control flow; the LLM (when present) only fills structured fields inside a node.

1. **Bug triage** (`agents/triage.py`): intake → classify component (ontology) → retrieve runbooks (RAG) → search
   tracker for duplicates (MCP) → assess severity (rules) → route owner (ontology + MCP on-call) → **human approval**
   → create tracker issue (MCP, consequential) → done. Short-circuits to `needs_info` or `duplicate`.
2. **Document version comparison report** (`agents/compare.py`): resolve two documents/versions → align sections →
   diff each aligned pair → extract changed facts (numbers, versions, thresholds) → flag conflicts → compose a cited
   report → **human approval** to publish the report into the knowledge base.

## 7. Evaluation strategy

- **Retrieval:** Precision@K, Recall@K, MRR, NDCG@K and p50/p95 latency on a labelled question set, for every
  chunking × retriever combination, all on the same corpus and questions.
- **Answers:** faithfulness (fraction of answer sentences supported by cited evidence, lexical entailment heuristic),
  citation correctness (cited documents ⊆ relevant documents), answer relevance (coverage of expected key facts),
  context relevance, and abstention accuracy on unanswerable questions. These are deterministic heuristics,
  documented as such, so they run in CI. No LLM judge is implemented.
- **Adversarial:** prompt injection in uploaded docs, malicious queries, cross-tenant access attempts, system prompt
  extraction, unsupported questions, malformed tool arguments, runaway agents. Pass/fail per case, reported as is.
- **Regression:** results are written to `eval/reports/*.json`; CI compares against `eval/baselines/` and fails on
  drops beyond tolerance.

## 8. Roadmap

| Phase | Scope | Exit criterion |
|---|---|---|
| 1 | Architecture, repo, config, logging | This document; package installs; lint passes |
| 2 | Ingestion: validation, parsers, dedup, versions, status; storage + migrations | Unit tests per parser; ingest the corpus into SQLite and Postgres |
| 3 | Chunkers, embedders, vector indexes | Chunker tests; MiniLM embeddings indexed in pgvector |
| 4 | Retrieval (dense, BM25, hybrid, rerank, ACL) and grounded generation | Answers with valid citations; insufficient-evidence path tested |
| 5 | Retrieval evaluation and the configuration grid | Benchmark table generated from a script, committed |
| 6 | Agent workflows + MCP tracker | Both workflows run end to end with approval interrupts; tests |
| 7 | Security safeguards, answer eval, adversarial suite, regression gate | Suite results committed with failures listed |
| 8 | FastAPI + UI | API tests; UI exercised end to end |
| 9 | Docker Compose, CI, README | `docker compose up` verified; CI workflow runs tests + eval gate |
