# HTTP API

The machine-readable spec is `docs/openapi.json` (regenerate with `python scripts/export_openapi.py`). A running server also serves interactive docs at `/docs`.

## Authentication and authorisation

Every `/api` route needs an `X-API-Key` header. `EKP_API_KEYS_JSON` maps each key to a principal:

```json
{"<key>": {"user": "lee", "groups": ["engineering"], "roles": ["approver", "evaluator"]}}
```

- **Groups** decide which documents a request can reach. A document is readable if its ACL contains `all` or one of the caller's groups. The filter runs inside retrieval, before ranking, so unreadable chunks are never scored, returned or sent to a model.
- **Roles** gate actions:

  | Role | Allows |
  |---|---|
  | `approver` | Deciding agent runs that await approval. Never your own run, and only runs whose document groups you hold. |
  | `publisher` | Uploading documents with ACL `all`. |
  | `evaluator` | Reading per-question evaluation reports, which quote restricted documents. |

- A document or run the caller cannot read returns **404**, the same as one that does not exist.
- Keys are compared in constant time against every configured key. Keys shorter than 8 characters are rejected at startup.

## Errors

| Status | Meaning |
|---|---|
| 401 | Missing or unknown API key |
| 403 | Authenticated, but the role or group is missing |
| 404 | Not found, or not readable by the caller |
| 409 | Run is not awaiting approval, or a decision on it is already in progress |
| 413 | Upload larger than `EKP_MAX_UPLOAD_MB` |
| 415 | File extension not allowed |
| 400 | Upload rejected by content validation (magic bytes, corrupt archive) |
| 422 | Request body failed validation (`detail` lists the fields) |

## Endpoints

### Meta

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | No auth. Database kind and indexed document count. |
| GET | `/api/me` | The caller's user, groups and roles. |
| GET | `/api/config` | Non-secret settings: chunker, embedder, retriever, provider, agent limits. |

### Documents

| Method | Path | Notes |
|---|---|---|
| POST | `/api/documents` | Multipart: `file`, optional `acl` (comma-separated). Default ACL: the caller's groups. You can only grant groups you belong to; `all` needs `publisher`. Returns **202** with `document_id`. Parsing, chunking and embedding run in a background task. |
| GET | `/api/documents` | Readable documents. `latest_only` (default true) hides superseded versions; `status` filters. |
| GET | `/api/documents/{id}` | Metadata, ingestion events with timings, readable versions of the same source, injection findings, quarantined chunk count. |
| GET | `/api/documents/{id}/chunks` | Chunk text with section, pages, strategy and flags. |

Upload, then poll until `status` is `indexed`, `duplicate` or `failed`:

```bash
curl -s -H "X-API-Key: $KEY" -F file=@runbook.md -F acl=engineering localhost:8000/api/documents
curl -s -H "X-API-Key: $KEY" localhost:8000/api/documents/<document_id>
```

### Retrieval and answers

| Method | Path | Body |
|---|---|---|
| POST | `/api/search` | `query` (2–1000 chars), optional `k` (1–20), `mode` (`dense`/`bm25`/`hybrid`), `rerank`, `min_score` (0–1; default `EKP_MIN_SCORE`), `doc_classes` (e.g. `["runbook"]`), `all_versions`. The response includes `filtered_below_threshold`. |
| POST | `/api/ask` | `question`, optional `k` (1–10), `mode`, `rerank`, `min_score`, `doc_classes` |
| POST | `/api/compare-configs` | `query`, `configs` (1–6 of `{mode, k, rerank, min_score}`), `answer` (bool) |

`/api/ask` returns:

```json
{
  "status": "answered | insufficient_evidence | refused",
  "answer": "An emergency shutdown with THERM_TRIP is triggered at 110 C junction temperature. [S1] ...",
  "sentences": [{"text": "...", "citations": ["S1"]}],
  "citations": [{"source_id": "S1", "filename": "thermal-design-guide-v2.0.pdf", "version": 2,
                 "page_start": 1, "section": "Aurora Thermal Design Guide v2.0 > 2 Thermal limits", "quote": "..."}],
  "conflicts": ["Sources disagree: S1 says 110 C, S3 says 115 C."],
  "withheld_sources": 0,
  "security_issues": [],
  "provider": "extractive",
  "latency_ms": {"retrieval": 7.0, "generation": 156.0}
}
```

- `insufficient_evidence` means the evidence gate stopped the question, or no answer sentence survived citation checks.
- `withheld_sources` counts quarantined chunks that were retrieved but not given to the answerer.
- `security_issues` lists what output validation changed, for example `redacted:aws_access_key` or `removed_1_uncited_sentences`.

### Agents

| Method | Path | Notes |
|---|---|---|
| GET | `/api/agents/workflows` | Input JSON schema and approval-editable fields of each workflow. |
| POST | `/api/agents/runs` | `{"workflow": "triage" \| "compare", "input": {...}}`. Returns **201** with the run, usually `awaiting_approval`. |
| GET | `/api/agents/runs` | Runs you created, or whose document groups you hold. |
| GET | `/api/agents/runs/{id}` | Status, output, pending approval (action and exact proposal) and the full trace. |
| POST | `/api/agents/runs/{id}/decision` | `approver` role. `{"approved": bool, "comment": str, "edits": {field: value}}`. Editable fields: triage `severity`, `component`; compare `title`. |

Triage input:

```json
{"title": "Camera app crashes when recording 4K60 HDR video",
 "description": "Camera HAL restarts recording 4K at 60 fps HDR. Kernel log shows ISP_TIMEOUT.",
 "reported_on": "cam_isp 3.4.1", "customer_reported": true}
```

Compare input: `{"filename": "thermal-design-guide-v2.0.pdf"}` (the base defaults to the previous version).

Approval mints an HMAC token bound to the run, the tool and the exact final arguments. The write tool verifies the token itself, so a changed argument is rejected. Tokens never appear in run output or traces (`[redacted]`).

### Evaluation

| Method | Path | Notes |
|---|---|---|
| GET | `/api/eval/summary` | Summary of each suite, its baseline, and the last regression report (markdown). |
| GET | `/api/eval/grid?k=5` | Chunker × retrieval grid, aggregate rows only. `k` is 3 or 5. |
| GET | `/api/eval/reports/{name}` | `evaluator` role. Full report with per-question rows. `name` is one of `retrieval`, `answers`, `security`, `triage`, `retrieval-grid-k3`, `retrieval-grid-k5` or `triage-before-ontology-fix`. |

## Response headers

Every response carries `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` and `X-Frame-Options: DENY`. Responses also carry a `Content-Security-Policy` of `default-src 'self'` with no inline scripts or styles, except `/docs`, whose Swagger UI loads assets from a CDN.
