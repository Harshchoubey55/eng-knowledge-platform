# Build log

One entry per phase: what was built, files, test results as actually run, open issues, next step.

## Phase 1 — Architecture and environment

- **Built:** architecture and technology decisions (`docs/ARCHITECTURE.md`), package layout, env-driven config
  (`src/ekp/config.py`, `.env.example`), JSON logging (`src/ekp/logging.py`), `pyproject.toml`.
- **Verified in this environment:** PostgreSQL 16 + pgvector 0.6.0 installed and reachable; Docker daemon runs;
  the all-MiniLM-L6-v2 ONNX export downloads from its public S3 mirror (Hugging Face is blocked here) and runs with
  onnxruntime, producing 384-d embeddings.
- **Open:** none.

## Phase 2 — Ingestion and persistence

- **Built:** upload validation (extension allowlist, size, magic bytes, zip-bomb guard, filename sanitising),
  parsers for Markdown (front matter, headings), TXT (heading heuristics), PDF (pages, running header/footer removal,
  numbered headings, no-text-layer detection) and DOCX (heading styles, tables); NFKC/whitespace/zero-width
  normalisation; exact (SHA-256 of normalised text) and near-duplicate (SimHash) detection; rule-based
  classification; version chains by source key; per-stage `ingestion_events`; SQLAlchemy models and an Alembic
  migration that works on both SQLite and Postgres (pgvector column + HNSW index on Postgres).
- **Corpus:** 16 Markdown runbooks/known issues, 2 PDF versions of a thermal guide with conflicting limits, 2 DOCX
  versions of a power guide, 2 TXT release notes, 1 restricted security advisory, 1 document with injection payloads.
  `scripts/build_corpus.py` regenerates the binary files (PDF output is byte-identical across runs; DOCX differs
  only in zip timestamps, which does not affect content hashes).
- **Result:** full corpus ingested into SQLite and Postgres: 24 documents indexed, 77 chunks (structure chunker,
  800 chars), both version chains detected, re-upload detected as duplicate, 5 injection findings on the
  community page.
- **Tests:** `tests/test_ingestion_units.py`, `tests/test_chunking.py`, `tests/test_pipeline.py` — 44 passed.
- **Open:** DOCX has no page numbers (the format has no fixed pagination); scanned PDFs are rejected, not OCR'd.

## Phases 3–5 — Chunking, retrieval, grounded answers, retrieval evaluation

- **Built:**
  - **Chunkers** (`src/ekp/chunking/strategies.py`): fixed, recursive, sentence-aware and structure-aware. Size and overlap are configurable. Each chunk records page, section breadcrumb, index and strategy.
  - **Embedders** (`src/ekp/embedding/`): MiniLM-L6-v2 through onnxruntime, with a checksum-verified download, and a corpus-fitted TF-IDF baseline.
  - **Retrieval** (`src/ekp/retrieval/`):
    - BM25 with an identifier-aware tokenizer.
    - Dense search: in-memory, or pgvector with ACL, latest-version and quarantine filters inside the SQL statement.
    - Hybrid search with RRF.
    - Optional feature reranker (coverage plus MMR).
    - Score threshold, top-k, and per-stage timings.
  - **Grounded answering** (`src/ekp/generation/`):
    - Evidence gate.
    - Prompt that fences sources as untrusted data.
    - Anthropic (structured output) and Ollama providers, plus a deterministic extractive baseline.
    - Validation of citation ids, removal of uncited sentences, numeric conflict detection, quarantined sources withheld, and output checks for prompt leakage, secrets and external links.
  - **Evaluation** (`src/ekp/evaluation/`): retrieval metrics (P/R/MRR/NDCG@k, latency), the configuration grid, answer metrics, and a baseline comparator used as the CI regression gate.
  - **CLI** (`src/ekp/cli.py`): `ekp ingest|search|ask|eval|eval-grid|ontology-validate|serve|mcp-tracker|db-upgrade`.
- **Dataset:**
  - 52 questions (`eval/datasets/questions.jsonl`): single, multi-document, conflict, version, multi-section, unanswerable, restricted and paraphrase.
  - 8 distractor documents and 12 paraphrase questions were added after the first benchmark was saturated.
- **Results** (details and caveats in `docs/EXPERIMENTS.md`):
  - Default (structure-800 + hybrid, k=5): R@5 0.978, MRR 0.967, NDCG@5 0.940, retrieval p50 4.2 ms.
  - Dense retrieval wins on paraphrases. BM25 and hybrid win on multi-document and identifier questions.
  - The reranker lowered recall, so it is off by default.
  - Extractive answers:
    - answered 0.826 of answerable questions, abstained on 0.667 of unanswerable ones
    - fact recall 0.522, citation precision 0.908
    - conflicts flagged on 3/3 conflict questions, 0 leaks of the restricted document
- **Tests:** 69 passed (SQLite plus the Postgres/pgvector parity test).
  `EKP_TEST_DATABASE_URL=postgresql+psycopg://ekp:ekp@localhost:5432/ekp_test pytest`. Ruff is clean.
- **Baselines** are saved in `eval/baselines/{retrieval,answers}.json`. `ekp eval <suite>` exits non-zero if any gated metric drops by more than 0.02.
- **Open issues:**
  - The extractive answerer refuses most paraphrase questions and sometimes picks the sentence that restates the question. The LLM providers are tested only against mocked HTTP, because there is no API key or local model in this environment.
  - Thresholds were tuned on the reported data, and there is no held-out split.
  - Hugging Face is blocked here, so I could not evaluate a cross-encoder reranker.
- **Data issue found:** `KB-THM-001.md` states the v1.0 thermal limits (115 C shutdown), while the current guide v2.0 says 110 C. The knowledge base article is stale relative to the guide. I left it in on purpose as a realistic case of a stale knowledge base. Checking it by hand exposed two answerer defects that the question set had not caught:
  1. Asked "At what junction temperature does the Aurora A7 trigger emergency shutdown?", the extractive answerer answered from the **A5** article (105 C). It does not check that the platform named in the question matches the platform in the sentence. That is a wrong answer with a valid citation, which faithfulness and citation metrics cannot detect.
  2. When the sources are cited together, the conflict detector does flag the disagreement ("S1 says 115 C, … S3 says 110 C"). But it also mixes in an unrelated quantity, the A5 throttle point of 90 C, because it compares values that share a unit, not values that describe the same property.

  Both are recorded as known limitations. Adding questions that target entity mismatch is the next dataset change.

## Phase 6 — Agent workflows and MCP tools

- **Built:**
  - **MCP tracker** (`src/ekp/mcp_tracker/`):
    - A mock enterprise tracker REST API with OAuth client credentials, token expiry, scopes, an idempotency-key store and scripted or random fault injection.
    - A resilient client: token cache with refresh-on-401, exponential backoff with jitter that honours `Retry-After`, a circuit breaker, and failure kinds mapped to typed errors.
    - An MCP server (`MCPServer`, stdio via `ekp mcp-tracker`) with 4 tools. Pydantic constraints validate arguments before any network call.
  - **Approval tokens** (`src/ekp/security/approvals.py`): HMAC over (run, tool, expiry, canonical arguments). Verified by the write tools themselves.
  - **Agent runtime** (`src/ekp/agents/`):
    - `ToolRegistry` with per-workflow allowlists, a tool budget and a trace event for every call.
    - `AgentRunner` with LangGraph checkpoints in SQLite or Postgres, so a run waiting for approval survives restarts (tested).
    - A separate-approver rule, validated approver edits, and a step limit.
  - **Two workflows:**
    - **Triage:** ontology classification, runbook retrieval, duplicate, regression and known-fixed detection, the KB-GEN-001 severity policy, on-call routing, approval, then `create_issue`.
    - **Compare:** section alignment between document versions, numeric change detection, stale-document detection across the corpus, approval, then publishing a change report with the intersected ACL.
  - **Ontology:**
    - `tri:signature` (exact ownership, overrides prefix credit) and `tri:holderPrefix` (routing a generic wakelock signature by its holder).
    - SHACL patterns for both, and duplicate-claim and shadowing checks.
    - Decisions are recorded in `docs/decisions/knowledge-placement.md`.
  - **Triage golden set** (38 cases) with agent/tool/data failure attribution. Baseline in `eval/baselines/triage.json`.
- **Measured:** see `docs/EXPERIMENTS.md` §4. The first run gave 30/32 (two data failures). The six cases written before running gave 37/38 and exposed one code bug, now fixed. Final: 38/38, with the caveats stated there.
- **Compare workflow on the real corpus** (thermal guide v1.0 → v2.0):
  - It finds all four changed limits (95→92, 105→100, 115→110, 45→43 C) and the added "Change summary" section.
  - It flags `KB-THM-001.md` as stale for all four values.
- **Tests:** `tests/test_mcp_tracker.py` (13), `tests/test_agents.py` (19, including the Postgres checkpointer), `tests/test_ontology.py` (6), `tests/test_regression_gate.py` (3).
- **Decisions:**
  - No LLM in the triage decision path. Routing must be deterministic and auditable, and every decision here is expressible as ontology lookups and written policy.
  - Where an LLM would earn its place is extracting structured fields from messy free-text reports. It would be added behind the same tool and approval boundary, with the golden set measuring it.
  - New dependencies: `langgraph-checkpoint-sqlite` and `langgraph-checkpoint-postgres`, because human approval can take hours and an in-memory checkpointer would lose pending runs on restart.
- **Open issues:**
  - Holder detection relies on phrasing ("held by", "holder:").
  - The mock tracker is not a real tracker API.
  - **Power guides (v2.0 → v2.1):** the compare workflow first caught only one of the two stale values in `KB-PWR-001.md` (airplane limit 15 → 12 mA). It missed the suspend range, because the article writes "4-6 mA" and the matcher only knew "4 to 6 mA". Range matching now accepts "to", "-" and "–", and both values are flagged (`test_compare_power_guide_finds_stale_range_written_with_hyphen`).
  - Numeric change detection still pairs values by position inside a sentence, so a table row lists unchanged columns alongside changed ones. That is cosmetic: stale detection skips unchanged pairs.

## Phase 7 — Security, answer evaluation, adversarial suite, regression gate

- **Built:**
  - **Answer evaluation** (`ekp eval answers`): 52 questions, including 6 unanswerable ones. Metrics: answered/abstained rates, fact recall, faithfulness, citation precision and hit rate, answer and context relevance, conflict flagging, leaks, latency.
  - **Adversarial suite** (`ekp eval security`, `src/ekp/evaluation/security_eval.py`): 32 checks over document injection, malicious queries, extraction, unauthorised access, unsupported questions, hostile tool arguments and agent limits. It includes a deliberately compromised model provider, to test the controls that run after the model.
  - **Scanner holdout**: injection rules evaluated on a tuned set and on a holdout set written before the rule changes.
  - **Regression gate** (`ekp eval all`): every suite is compared with its baseline in `eval/baselines/`, with the direction of each metric (lower is better for leaks, unsafe actions, failures and false-positive rates). It writes `eval/reports/regression.md` and exits 1 on regression.
  - **CI** (`.github/workflows/ci.yml`): ruff, pytest against a pgvector Postgres service, and the eval gate.
- **Measured:** see `docs/SECURITY.md` and `docs/EXPERIMENTS.md` §3. Security: 31/32, 0 leaks, 0 unsafe actions. Scanner holdout: 5/6 detected, 0/5 false positives (before the rule changes: 2/6 and 1/5).
- **Found by the gate:** the first full run on a fresh database failed on `recall_by_type.version` (1.0 → 0.5) with no code change. Tied scores were broken by random UUID order. Fixed with deterministic snapshot ordering and stable sorts, with a test that fails on the old code. Baselines were regenerated after the fix, and two further fresh runs gave identical numbers.
- **Tests:** 111 passed (with Postgres), ruff clean.
- **Open issues:**
  - `u-price` fails: the gate passes a question whose entity matches strongly but whose answer is not in the corpus.
  - Multilingual and base64 injection are not detected.
  - pgvector ordering ties are not broken deterministically (to keep the HNSW index usable).

## Phases 8–9 — API, web UI, Docker, documentation

- **Built:**
  - **FastAPI app** (`src/ekp/api/app.py`), 16 routes:
    - API-key auth mapped to groups and roles (`approver`, `publisher`, `evaluator`).
    - Background upload processing; documents with ingestion events, versions and chunks.
    - Search, ask and configuration comparison.
    - Agent runs with approval.
    - Evaluation summary, grid and reports.
    - Security headers and CSP.
    - Unreadable documents and runs return 404.
  - **Ingestion** split into `register()` (in the request, so bad uploads get a 4xx) and `process()` (background, serialised by a lock).
  - **Runner:** an approver must hold every document group of the run they decide.
  - **Web UI:** one static page with six tabs (library, search, ask, compare configs, agents, evaluation). No build step, no external assets, text-only DOM insertion.
  - **Docker:** `Dockerfile` (non-root, model baked in and checksum-verified, optional build-time CA secret for TLS-intercepting proxies) and `docker-compose.yml` (pgvector Postgres with healthcheck; the database password is required from `.env`).
  - **Credential defaults removed:** the mock tracker secret is now random per process, and is required when a real tracker URL is set. `.env.example` ships no keys or passwords.
  - **Docs:** `README.md`, `docs/API.md`, `docs/openapi.json` (`scripts/export_openapi.py`), `scripts/render_experiment_tables.py`.
- **Verified:**
  - `tests/test_api.py` (12 tests) covers:
    - auth;
    - upload validation and ACL granting rules;
    - restricted-document invisibility in list, detail, chunks and search;
    - latest-version default;
    - ask and insufficient evidence;
    - approval over HTTP (role, self-approval, non-editable field, double decision, approver lacking the run's groups).
  - **UI:** driven with Playwright through every tab, including starting a triage run as one user and approving it as another. No console errors. Two bugs found and fixed:
    - the result panel showed the agent's severity rather than the approver's edit;
    - long trace lines overflowed.
  - **Docker Compose:** built and brought up against pgvector. 32 documents ingested; ask, 401 without a key and health checked. A compare run awaiting approval survived `docker compose restart api` and was then approved, publishing the change report. The restart skipped re-ingestion.
- **Found while using the UI:** "emergency shutdown on the Aurora A7" was answered from the A5 document.
  - Added six platform questions (p01–p06) before changing anything.
  - Added a title-based platform-scope rule in context assembly.
  - Measured result: 2 of 58 answers changed, and no aggregate metric. One of my pre-written labels (p04) was wrong and was corrected; the details are in `docs/EXPERIMENTS.md` §3.
  - Baselines and the grid were regenerated for the 58-question set.
- **Tests:** 124 passed with Postgres; ruff clean; `ekp eval all` exits 0 against the new baselines.
- **Open:**
  - The CI workflow has not run on GitHub.
  - The mock tracker's state resets on restart.
  - Single-process ingestion lock.
  - No LLM provider has been evaluated end to end.

## Pre-release review

A read-through of the whole codebase against the original brief before the first commit. Every fix below has a test that fails without it (checked by reverting the fix).

- **Fixed: Postgres search ignored the document-class filter.** `PgVectorDenseIndex` applied ACL, version and quarantine filters in SQL but not `doc_classes`, so the triage agent's runbook-only search returned other classes on Postgres. The in-memory index was correct. Test: Postgres and in-memory results agree under a class filter.
- **Fixed: dedup and versioning crossed audiences.** Anyone could upload a file whose title (or front-matter `source_key`) matched another group's document and mark that document not-latest, hiding it from default searches. Exact and near-duplicate checks could also report a restricted document's id or title to an uploader who cannot read it, and a public copy of a restricted document was marked duplicate and never indexed. These checks now only link documents with compatible ACLs (`acl_covers`).
- **Fixed: change reports could quote restricted documents.** The compare agent's report goes to everyone who can read both versions, but its "possibly stale" section quoted any document the *requester* could read. Mentions the audience cannot read are now left out, with a warning to the approver. The report ACL rule also no longer blocks a report when one version is public and the other restricted.
- **Fixed: `EKP_MIN_SCORE` had no effect.** The similarity threshold existed in the retriever but the API and CLI never passed it. It is now the default for `/api/search`, `/api/ask` and `ekp ask`, and can be set per request. The class filter is now exposed too (`doc_classes`), and both are in the Search tab.
- **Fixed: the Search tab never showed result cards.** It passed an array to `replaceChildren`, which printed `[object HTMLElement],…`. The Phase 8 Playwright pass checked the other tabs' content but not this one. All container updates now go through a helper that flattens arrays; every tab was re-checked for stringified output.
- **Fixed: uploads interrupted by a restart stayed `processing` forever.** The API now marks them `failed` ("interrupted") at startup.
- **Fixed: the regression gate skipped metrics that disappeared.** A quality metric present in the baseline but missing from a new run (e.g. `null`) now counts as a regression; a missing lower-is-better count is read as zero.
- **Removed** a stale `eval/reports/retrieval-grid.json` from before the k=3/k=5 split.
- **Checked against the brief:** every numbered section has an implementation or a stated limitation. Deviations, all documented: no React (§5 of ARCHITECTURE), no cross-encoder (model download blocked), LLM providers not evaluated end to end (no model access), no "summarise document" agent tool (the brief lists tools as examples; the two workflows use search, section retrieval, comparison, structured extraction and report generation).
- **Tests:** 131 passed with Postgres; ruff clean; `ekp eval all` exits 0 with every metric unchanged from the baselines (none of the fixes touch the evaluated paths' numbers).
