"""HTTP API and web UI.

Auth: every /api route needs an `X-API-Key` header. EKP_API_KEYS_JSON maps each key to
{"user": str, "groups": [str], "roles": [str]}. Groups decide which documents a request can
reach (the filter runs inside retrieval, before ranking). Roles gate actions:

- approver   decide on agent runs awaiting approval (never their own run)
- publisher  upload documents readable by everyone (acl "all")
- evaluator  read per-question evaluation reports (they quote restricted documents)

Uploads are validated in the request and processed in a background task; poll
GET /api/documents/{id} for status and ingestion events.
"""


import asyncio
import hmac
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from ekp.config import ROOT, Settings, get_settings
from ekp.ingestion.pipeline import PUBLIC
from ekp.ingestion.validation import ValidationError
from ekp.logging import get_logger
from ekp.storage.models import Chunk, Document, IngestionEvent

log = get_logger(__name__)

STATIC = Path(__file__).parent / "static"
REPORTS = ROOT / "eval" / "reports"
BASELINES = ROOT / "eval" / "baselines"
SUITES = ("retrieval", "answers", "security", "triage")
DETAIL_REPORTS = (*SUITES, "retrieval-grid-k3", "retrieval-grid-k5", "triage-before-ontology-fix")
ROLES = {"approver", "publisher", "evaluator"}


# ----- auth -----------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    user: str
    groups: frozenset[str]
    roles: frozenset[str]

    def can_read(self, acl: list[str] | tuple[str, ...]) -> bool:
        return PUBLIC in acl or bool(self.groups.intersection(acl))


def load_principals(settings: Settings) -> list[tuple[bytes, Principal]]:
    out = []
    for key, entry in settings.api_keys().items():
        if not isinstance(entry, dict) or not isinstance(entry.get("user"), str):
            raise ValueError("each EKP_API_KEYS_JSON entry needs a 'user' string")
        if len(key) < 8:
            raise ValueError(f"API key for {entry['user']} is shorter than 8 characters")
        groups = entry.get("groups", [])
        roles = set(entry.get("roles", []))
        if not isinstance(groups, list) or roles - ROLES:
            raise ValueError(f"bad groups or unknown roles for {entry['user']}: {sorted(roles - ROLES)}")
        out.append((key.encode(), Principal(entry["user"], frozenset(map(str, groups)), frozenset(roles))))
    return out


# ----- request models ----------------------------------------------------------------

Mode = Literal["dense", "bm25", "hybrid"]


DocClass = Annotated[str, Field(pattern=r"^[a-z_]{1,40}$", description="e.g. runbook, known_issue, specification")]
MinScore = Field(default=None, ge=0.0, le=1.0,
                 description="drop candidates whose dense similarity (BM25 mode: query-term coverage) is lower; "
                             "default EKP_MIN_SCORE")
DocClasses = Field(default=None, max_length=10, description="only search documents of these classes")


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    k: int | None = Field(default=None, ge=1, le=20)
    mode: Mode | None = None
    rerank: bool | None = None
    min_score: float | None = MinScore
    doc_classes: list[DocClass] | None = DocClasses
    all_versions: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    k: int | None = Field(default=None, ge=1, le=10)
    mode: Mode | None = None
    rerank: bool | None = None
    min_score: float | None = MinScore
    doc_classes: list[DocClass] | None = DocClasses


class RetrievalConfig(BaseModel):
    mode: Mode = "hybrid"
    rerank: bool = False
    k: int = Field(default=5, ge=1, le=10)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class CompareConfigsRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    configs: list[RetrievalConfig] = Field(min_length=1, max_length=6)
    answer: bool = True


class StartRunRequest(BaseModel):
    workflow: Literal["triage", "compare"]
    input: dict[str, Any]


class DecisionRequest(BaseModel):
    approved: bool
    comment: str = Field(default="", max_length=500)
    edits: dict[str, str] = Field(default_factory=dict)


# ----- helpers -------------------------------------------------------------------------


def _chunk_view(rank: int, sc) -> dict:
    c = sc.chunk
    return {"rank": rank, "chunk_id": c.id, "document_id": c.document_id, "filename": c.filename, "title": c.title,
            "version": c.version, "is_latest": c.is_latest, "section": c.section, "page_start": c.page_start,
            "page_end": c.page_end, "score": round(sc.score, 5),
            "scores": {k: round(v, 4) for k, v in sc.scores.items()}, "quarantined": c.quarantined,
            "text": c.text}


def _doc_view(d: Document, chunks: int | None = None) -> dict:
    return {"id": d.id, "filename": d.filename, "title": d.title, "version": d.version, "is_latest": d.is_latest,
            "status": d.status, "doc_class": d.doc_class, "acl_groups": d.acl_groups, "media_type": d.media_type,
            "size_bytes": d.size_bytes, "page_count": d.page_count, "source_key": d.source_key,
            "duplicate_of": d.duplicate_of_id, "near_duplicate_of": d.near_duplicate_of_id,
            "previous_version_id": d.previous_version_id, "security_flags": d.security_flags, "error": d.error,
            "chunk_strategy": d.chunk_strategy, "uploaded_by": d.uploaded_by, "chunks": chunks,
            "created_at": d.created_at.isoformat() if d.created_at else None}


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


# ----- app factory -------------------------------------------------------------------------


def create_app(settings: Settings | None = None, platform=None, runner=None) -> FastAPI:
    settings = settings or get_settings()
    principals = load_principals(settings)
    state: dict[str, Any] = {"platform": platform, "runner": runner}
    run_locks: dict[str, asyncio.Lock] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["platform"] is None:
            from ekp.platform import Platform

            state["platform"] = Platform(settings)
        if state["runner"] is None:
            from ekp.agents.runner import AgentRunner
            from ekp.mcp_tracker.server import build_server_from_settings
            from ekp.security.approvals import ApprovalSigner

            signer = ApprovalSigner(settings.approval_secret)
            state["runner"] = AgentRunner(state["platform"], build_server_from_settings(settings, signer), signer)
        state["platform"].pipeline.fail_interrupted()
        if not principals:
            log.warning("EKP_API_KEYS_JSON defines no keys: every /api request will be rejected with 401")
        log.info("api ready", extra={"database": "postgresql" if state["platform"].db.is_postgres else "sqlite",
                                     "api_keys": len(principals)})
        yield
        await state["runner"].aclose()

    app = FastAPI(title="Engineering Knowledge Platform", version="0.1.0", lifespan=lifespan,
                  description=__doc__)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger UI loads its assets from a CDN
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
                "frame-ancestors 'none'")
        return response

    def principal(request: Request) -> Principal:
        supplied = request.headers.get("x-api-key", "").encode()
        found = None
        for key, p in principals:  # compare against every key so timing does not reveal which one matched
            if hmac.compare_digest(key, supplied):
                found = p
        if not supplied or found is None:
            raise HTTPException(401, "missing or invalid X-API-Key", headers={"WWW-Authenticate": "ApiKey"})
        return found

    User = Annotated[Principal, Depends(principal)]

    def P():
        return state["platform"]

    def need_role(user: Principal, role: str) -> None:
        if role not in user.roles:
            raise HTTPException(403, f"requires role '{role}'")

    # ----- meta -----------------------------------------------------------------------------

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        with P().db.session() as s:
            n = s.scalar(select(func.count()).select_from(Document).where(Document.status == "indexed"))
        return {"status": "ok", "database": "postgresql" if P().db.is_postgres else "sqlite",
                "documents_indexed": n}

    @app.get("/api/me", tags=["meta"])
    def me(user: User) -> dict:
        return {"user": user.user, "groups": sorted(user.groups), "roles": sorted(user.roles)}

    @app.get("/api/config", tags=["meta"])
    def config(user: User) -> dict:
        s = settings
        return {"chunker": s.chunker, "chunk_size": s.chunk_size, "chunk_overlap": s.chunk_overlap,
                "embedder": s.embedder, "retriever": s.retriever, "rerank": s.rerank, "top_k": s.top_k,
                "min_score": s.min_score,
                "llm_provider": s.llm_provider, "max_upload_mb": s.max_upload_mb,
                "allowed_extensions": list(s.allowed_extensions), "agent_max_steps": s.agent_max_steps,
                "agent_max_tool_calls": s.agent_max_tool_calls,
                "tracker": s.tracker_url or "in-process mock tracker"}

    # ----- documents ---------------------------------------------------------------------------

    @app.post("/api/documents", status_code=202, tags=["documents"])
    async def upload(user: User, background: BackgroundTasks, file: Annotated[UploadFile, File()],
                     acl: Annotated[str, Form(description="comma-separated groups; default: your groups")] = ""):
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"file exceeds {settings.max_upload_mb} MB")
        groups = sorted({g.strip() for g in acl.split(",") if g.strip()}) or sorted(user.groups)
        if not groups:
            raise HTTPException(422, "no ACL groups: give acl, or use a key that has groups")
        not_mine = [g for g in groups if g != PUBLIC and g not in user.groups]
        if not_mine:
            raise HTTPException(403, f"you cannot grant access to groups you are not in: {not_mine}")
        if PUBLIC in groups:
            need_role(user, "publisher")
        try:
            doc_id, clean = P().pipeline.register(data, file.filename or "", acl_groups=groups,
                                                  uploaded_by=user.user)
        except ValidationError as exc:
            raise HTTPException(415 if "not allowed" in str(exc) else 400, str(exc)) from exc
        background.add_task(P().pipeline.process, doc_id, data, clean, acl_groups=groups)
        return {"document_id": doc_id, "filename": clean, "status": "processing", "acl_groups": groups}

    @app.get("/api/documents", tags=["documents"])
    def list_documents(user: User, latest_only: bool = True, status: str | None = None,
                       limit: Annotated[int, Query(ge=1, le=500)] = 200) -> list[dict]:
        with P().db.session() as s:
            q = select(Document).order_by(Document.created_at.desc())
            if status:
                q = q.where(Document.status == status)
            counts = dict(s.execute(select(Chunk.document_id, func.count()).group_by(Chunk.document_id)).all())
            out = []
            for d in s.scalars(q):
                if not user.can_read(d.acl_groups):
                    continue
                if latest_only and d.status == "indexed" and not d.is_latest:
                    continue
                out.append(_doc_view(d, counts.get(d.id, 0)))
                if len(out) >= limit:
                    break
            return out

    def _readable_doc(s, doc_id: str, user: Principal) -> Document:
        d = s.get(Document, doc_id)
        if d is None or not user.can_read(d.acl_groups):
            raise HTTPException(404, "document not found")  # same answer whether it exists or not
        return d

    @app.get("/api/documents/{doc_id}", tags=["documents"])
    def get_document(doc_id: str, user: User) -> dict:
        with P().db.session() as s:
            d = _readable_doc(s, doc_id, user)
            n = s.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == doc_id))
            quarantined = sum(1 for (f,) in s.execute(select(Chunk.flags).where(Chunk.document_id == doc_id))
                              if "prompt_injection_suspected" in (f or []))
            events = s.scalars(select(IngestionEvent).where(IngestionEvent.document_id == doc_id)
                               .order_by(IngestionEvent.id)).all()
            versions = [{"id": v.id, "version": v.version, "filename": v.filename, "is_latest": v.is_latest}
                        for v in s.scalars(select(Document).where(Document.source_key == d.source_key,
                                                                  Document.status == "indexed")
                                           .order_by(Document.version))
                        if user.can_read(v.acl_groups)]
            return {**_doc_view(d, n), "quarantined_chunks": quarantined, "versions": versions,
                    "events": [{"stage": e.stage, "status": e.status, "message": e.message,
                                "duration_ms": e.duration_ms, "at": e.created_at.isoformat()} for e in events]}

    @app.get("/api/documents/{doc_id}/chunks", tags=["documents"])
    def get_chunks(doc_id: str, user: User, limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict]:
        with P().db.session() as s:
            _readable_doc(s, doc_id, user)
            rows = s.scalars(select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.chunk_index)
                             .limit(limit)).all()
            return [{"chunk_id": c.id, "index": c.chunk_index, "section": c.section, "page_start": c.page_start,
                     "page_end": c.page_end, "chars": c.char_count, "strategy": c.strategy, "flags": c.flags,
                     "text": c.text} for c in rows]

    # ----- retrieval and answers ----------------------------------------------------------------

    def _retrieve(user: Principal, query: str, k: int | None, mode: str | None, rerank: bool | None,
                  min_score: float | None = None, doc_classes: list[str] | None = None, all_versions: bool = False):
        p = P()
        access = p.access(user.groups, latest_only=not all_versions,
                          doc_classes=frozenset(doc_classes) if doc_classes else None)
        return p.retriever().retrieve(query, access, k=k or settings.top_k, mode=mode or settings.retriever,
                                      rerank=settings.rerank if rerank is None else rerank,
                                      min_score=settings.min_score if min_score is None else min_score)

    @app.post("/api/search", tags=["retrieval"])
    def search(req: SearchRequest, user: User) -> dict:
        res = _retrieve(user, req.query, req.k, req.mode, req.rerank, req.min_score, req.doc_classes,
                        req.all_versions)
        return {"query": res.query, "mode": res.mode, "timings_ms": res.timings_ms, "candidates": res.candidates,
                "filtered_below_threshold": res.filtered_below_threshold,
                "results": [_chunk_view(i, c) for i, c in enumerate(res.chunks, 1)]}

    @app.post("/api/ask", tags=["retrieval"])
    def ask(req: AskRequest, user: User) -> dict:
        res = _retrieve(user, req.question, req.k, req.mode, req.rerank, req.min_score, req.doc_classes)
        return P().answerer().answer(req.question, res).model_dump()

    @app.post("/api/compare-configs", tags=["retrieval"])
    def compare_configs(req: CompareConfigsRequest, user: User) -> dict:
        """Run one query under several retrieval settings. The chunker is fixed by the index;
        chunker comparisons come from the offline grid (GET /api/eval/reports/retrieval-grid-k5)."""
        out = []
        for cfg in req.configs:
            t0 = time.perf_counter()
            res = _retrieve(user, req.query, cfg.k, cfg.mode, cfg.rerank, cfg.min_score)
            row: dict[str, Any] = {"config": cfg.model_dump(), "timings_ms": res.timings_ms,
                                   "filtered_below_threshold": res.filtered_below_threshold,
                                   "results": [{"rank": i, "filename": c.chunk.filename, "version": c.chunk.version,
                                                "section": c.chunk.section, "score": round(c.score, 5),
                                                "chunk_id": c.chunk.id}
                                               for i, c in enumerate(res.chunks, 1)]}
            if req.answer:
                ans = P().answerer().answer(req.query, res)
                row["answer"] = {"status": ans.status, "answer": ans.answer,
                                 "citations": [f"{c.filename} v{c.version}" for c in ans.citations]}
            row["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            out.append(row)
        return {"query": req.query, "chunker": settings.chunker, "rows": out}

    # ----- agents ------------------------------------------------------------------------------

    def runner():
        return state["runner"]

    def _visible(run: dict, user: Principal) -> bool:
        return run["created_by"] == user.user or set(run["input"].get("_groups", [])) <= user.groups

    async def _call(coro):
        from ekp.agents.runner import RunError

        try:
            return await coro
        except RunError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    @app.get("/api/agents/workflows", tags=["agents"])
    def workflows(user: User) -> dict:
        from ekp.agents.runner import EDITABLE, WORKFLOWS

        return {name: {"input_schema": model.model_json_schema(), "editable_at_approval": sorted(EDITABLE[name])}
                for name, model in WORKFLOWS.items()}

    @app.post("/api/agents/runs", status_code=201, tags=["agents"])
    async def start_run(req: StartRunRequest, user: User) -> dict:
        return await _call(runner().start(req.workflow, req.input, user.user, user.groups))

    @app.get("/api/agents/runs", tags=["agents"])
    def list_runs(user: User, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> list[dict]:
        out = []
        for r in runner().list(limit=500):
            full = runner().get(r["id"])
            if _visible(full, user):
                out.append({**r, "awaiting_approval": full["status"] == "awaiting_approval"})
            if len(out) >= limit:
                break
        return out

    def _get_run(run_id: str, user: Principal) -> dict:
        from ekp.agents.runner import RunError

        try:
            run = runner().get(run_id)
        except RunError as exc:
            raise HTTPException(404, "run not found") from exc
        if not _visible(run, user):
            raise HTTPException(404, "run not found")
        return run

    @app.get("/api/agents/runs/{run_id}", tags=["agents"])
    def get_run(run_id: str, user: User) -> dict:
        return _get_run(run_id, user)

    @app.post("/api/agents/runs/{run_id}/decision", tags=["agents"])
    async def decide(run_id: str, req: DecisionRequest, user: User) -> dict:
        need_role(user, "approver")
        _get_run(run_id, user)
        lock = run_locks.setdefault(run_id, asyncio.Lock())
        if lock.locked():
            raise HTTPException(409, "a decision on this run is already being processed")
        async with lock:
            return await _call(runner().decide(run_id, user.user, req.approved, req.comment, req.edits or None,
                                               approver_groups=user.groups))

    # ----- evaluation dashboard ------------------------------------------------------------------

    @app.get("/api/eval/summary", tags=["evaluation"])
    def eval_summary(user: User) -> dict:
        suites = {}
        for name in SUITES:
            report, base = _read_json(REPORTS / f"{name}.json"), _read_json(BASELINES / f"{name}.json")
            path = REPORTS / f"{name}.json"
            suites[name] = {"summary": (report or {}).get("summary"), "baseline": (base or {}).get("summary"),
                            "config": (report or {}).get("config"),
                            "updated": path.stat().st_mtime if path.exists() else None}
        reg = REPORTS / "regression.md"
        return {"suites": suites, "regression_markdown": reg.read_text() if reg.exists() else None}

    @app.get("/api/eval/grid", tags=["evaluation"])
    def eval_grid(user: User, k: Annotated[int, Query(ge=3, le=5)] = 5) -> dict:
        """Chunker × retrieval grid: aggregate metrics only (per-question rows need the evaluator role)."""
        if k not in (3, 5):
            raise HTTPException(422, "k must be 3 or 5")
        report = _read_json(REPORTS / f"retrieval-grid-k{k}.json")
        if report is None:
            raise HTTPException(404, "grid report not found; run `ekp eval-grid`")
        return {"k": report["k"], "questions": report["questions"],
                "rows": [{key: v for key, v in r.items() if key != "per_question"} for r in report["rows"]]}

    @app.get("/api/eval/reports/{name}", tags=["evaluation"])
    def eval_report(name: str, user: User) -> dict:
        need_role(user, "evaluator")
        if name not in DETAIL_REPORTS:
            raise HTTPException(404, "unknown report")
        report = _read_json(REPORTS / f"{name}.json")
        if report is None:
            raise HTTPException(404, "report not generated yet")
        return report

    # ----- web UI ----------------------------------------------------------------------------------

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app
