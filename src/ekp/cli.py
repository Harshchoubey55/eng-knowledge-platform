"""Command-line interface: ingestion, search, ask, evaluation suites, regression gate, servers."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ekp.config import ROOT, Settings, get_settings
from ekp.logging import configure_logging

REPORTS = ROOT / "eval" / "reports"
BASELINES = ROOT / "eval" / "baselines"
CORPUS = ROOT / "data" / "corpus"


def _platform(settings: Settings | None = None):
    from ekp.platform import Platform

    return Platform(settings or get_settings())


def eval_platform(fresh: bool = True):
    """A dedicated SQLite database built from the committed corpus, so evaluations are reproducible."""
    from ekp.platform import Platform

    base = get_settings()
    db_path = base.var_dir / "eval.db"
    if fresh:
        db_path.unlink(missing_ok=True)
    settings = base.model_copy(update={"database_url": f"sqlite:///{db_path}", "embedder": "minilm"})
    p = Platform(settings)
    if fresh or len(p.snapshots.get()) == 0:
        p.ingest_directory(CORPUS)
    return p


def _write(name: str, data: dict) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=1, default=str))
    return path


# ----- commands ----------------------------------------------------------------


def cmd_ingest(args) -> int:
    p = _platform()
    if args.if_empty:
        from sqlalchemy import func, select

        from ekp.storage.models import Document

        with p.db.session() as session:
            n = session.scalar(select(func.count()).select_from(Document).where(Document.status == "indexed"))
        if n:
            print(f"skipped: {n} documents already indexed (--if-empty)")
            return 0
    acl = args.acl.split(",") if args.acl else None
    paths = []
    for raw in args.paths:
        path = Path(raw)
        paths += sorted(path.iterdir()) if path.is_dir() else [path]
    failed = 0
    for path in paths:
        if path.suffix.lower() not in p.settings.allowed_extensions:
            continue
        from ekp.ingestion.validation import ValidationError

        try:
            r = p.pipeline.ingest(path.read_bytes(), path.name, acl_groups=acl, uploaded_by="cli",
                                  chunker=args.chunker)
        except ValidationError as exc:
            print(f"REJECTED {path.name}: {exc}")
            failed += 1
            continue
        failed += r.status == "failed"
        extra = f" v{r.version}" + (f" dup of {r.duplicate_of}" if r.duplicate_of else "")
        print(f"{r.status:9} {path.name} chunks={r.chunks}{extra} {'; '.join(r.warnings)} {r.error or ''}")
    return 1 if failed else 0


def cmd_search(args) -> int:
    p = _platform()
    res = p.retriever().retrieve(args.query, p.access(args.groups.split(","), latest_only=not args.all_versions),
                                 k=args.k, mode=args.mode, rerank=args.rerank)
    for i, c in enumerate(res.chunks, 1):
        ch = c.chunk
        print(f"{i}. [{c.score:.3f}] {ch.filename} v{ch.version} p{ch.page_start or '-'} {ch.section or ''}")
        print("   " + ch.text[:200].replace("\n", " "))
    print(f"timings_ms={res.timings_ms}")
    return 0


def cmd_ask(args) -> int:
    p = _platform()
    res = p.retriever().retrieve(args.question, p.access(args.groups.split(",")), k=p.settings.top_k,
                                 mode=p.settings.retriever, rerank=p.settings.rerank, min_score=p.settings.min_score)
    ans = p.answerer().answer(args.question, res)
    if args.json:
        print(ans.model_dump_json(indent=1))
        return 0
    print(f"[{ans.status}] {ans.answer}\n")
    for c in ans.citations:
        print(f"  {c.source_id}: {c.filename} v{c.version} page {c.page_start or '-'} — {c.section}")
    return 0


def cmd_eval_grid(args) -> int:
    from ekp.evaluation.retrieval_eval import render_markdown, run_grid

    s = get_settings()
    report = run_grid(s.model_dir, k=args.k)
    _write(f"retrieval-grid-k{args.k}", report)
    md = render_markdown(report)
    print(md)
    return 0


def run_retrieval_suite(platform) -> dict:
    from ekp.evaluation.dataset import load_questions
    from ekp.evaluation.retrieval_eval import evaluate

    s = platform.settings
    result = evaluate(platform.retriever(), load_questions(), s.top_k, s.retriever, s.rerank)
    summary = {k: v for k, v in result.items() if k != "per_question"}
    return {"summary": summary, "config": {"chunker": s.chunker, "chunk_size": s.chunk_size, "retriever": s.retriever,
                                           "rerank": s.rerank, "top_k": s.top_k, "embedder": s.embedder},
            "per_question": result["per_question"]}


def run_answer_suite(platform) -> dict:
    from ekp.evaluation.answer_eval import run_answer_eval

    s = platform.settings
    return run_answer_eval(platform.retriever(), platform.answerer(), k=s.top_k, mode=s.retriever, rerank=s.rerank)


def run_security_suite(platform) -> dict:
    from ekp.evaluation.security_eval import run_security_suite as run

    return run(platform)


def run_triage_suite(platform) -> dict:
    from ekp.evaluation.triage_eval import run_triage_eval

    return run_triage_eval(platform)


SUITES = {
    "retrieval": run_retrieval_suite,
    "answers": run_answer_suite,
    "security": run_security_suite,
    "triage": run_triage_suite,
}


def cmd_eval(args) -> int:
    from ekp.evaluation.regression import compare, render

    names = list(SUITES) if args.suite == "all" else [args.suite]
    platform = eval_platform(fresh=not args.reuse)
    failed = False
    md: list[str] = []
    for name in names:
        report = SUITES[name](platform)
        label = name if platform.settings.llm_provider == "extractive" else f"{name}-{platform.settings.llm_provider}"
        path = _write(label, report)
        print(f"== {label}: {json.dumps(report['summary'])}")
        print(f"   report: {path.relative_to(ROOT)}")
        baseline = BASELINES / f"{label}.json"
        if args.update_baseline:
            BASELINES.mkdir(parents=True, exist_ok=True)
            baseline.write_text(json.dumps({"summary": report["summary"]}, indent=1))
            print(f"   baseline updated: {baseline.relative_to(ROOT)}")
        elif baseline.exists():
            deltas, regressions = compare(json.loads(baseline.read_text())["summary"], report["summary"],
                                          args.tolerance)
            md.append(render(label, deltas, regressions, args.tolerance))
            if regressions:
                failed = True
                for d in regressions:
                    print(f"   REGRESSION {d.metric}: {d.baseline:.4f} -> {d.current:.4f}")
    if md:
        out = REPORTS / "regression.md"
        out.write_text("\n\n".join(md) + "\n")
        print(f"regression report: {out.relative_to(ROOT)}")
    return 1 if failed else 0


def cmd_ontology(args) -> int:
    from ekp.knowledge.ontology import Ontology

    report = Ontology().validate()
    print(report.render())
    return 0 if report.conforms else 1


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("ekp.api.app:create_app", factory=True, host=args.host, port=args.port, log_config=None)
    return 0


def cmd_mcp(args) -> int:
    from ekp.mcp_tracker.server import build_server_from_settings

    build_server_from_settings(get_settings()).run("stdio")
    return 0


def cmd_db(args) -> int:
    from ekp.storage.db import Database

    Database(get_settings().database_url).migrate()
    print("database migrated to head")
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging("WARNING")
    parser = argparse.ArgumentParser(prog="ekp", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("db-upgrade", help="apply database migrations").set_defaults(fn=cmd_db)

    p = sub.add_parser("ingest", help="ingest files or directories")
    p.add_argument("paths", nargs="+")
    p.add_argument("--acl", help="comma-separated groups (default: front matter or 'all')")
    p.add_argument("--chunker", choices=["fixed", "recursive", "sentence", "structure"])
    p.add_argument("--if-empty", action="store_true", help="do nothing if any document is already indexed")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("search", help="retrieve chunks")
    p.add_argument("query")
    p.add_argument("--groups", default="engineering")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--all-versions", action="store_true")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("ask", help="grounded answer with citations")
    p.add_argument("question")
    p.add_argument("--groups", default="engineering")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("eval", help="run evaluation suites and compare with baselines")
    p.add_argument("suite", choices=[*SUITES, "all"])
    p.add_argument("--update-baseline", action="store_true")
    p.add_argument("--tolerance", type=float, default=0.02)
    p.add_argument("--reuse", action="store_true", help="reuse var/eval.db instead of rebuilding it")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("eval-grid", help="chunking x retrieval benchmark grid")
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(fn=cmd_eval_grid)

    sub.add_parser("ontology-validate", help="SHACL-validate the ontology").set_defaults(fn=cmd_ontology)

    p = sub.add_parser("serve", help="run the API and web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)

    sub.add_parser("mcp-tracker", help="run the issue-tracker MCP server on stdio").set_defaults(fn=cmd_mcp)

    args = parser.parse_args(argv)
    logging.getLogger("ekp").setLevel(logging.WARNING)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
