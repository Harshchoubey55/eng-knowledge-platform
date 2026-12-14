"""HTTP API: auth, uploads, document ACLs, search/ask, agent approvals over HTTP, evaluation access."""

import io

import pytest
from conftest import CORPUS
from fastapi.testclient import TestClient

from ekp.api.app import create_app
from ekp.platform import Platform

DOCS = ["KB-CAM-002.md", "KB-THM-001.md", "KB-GEN-001.md", "KB-BOOT-001.md", "thermal-design-guide-v1.0.pdf",
        "thermal-design-guide-v2.0.pdf", "SA-2026-03.md", "community-tips.md"]
KEYS = ('{"key-alice-0001":{"user":"alice","groups":["engineering"]},'
        '"key-lee-000002":{"user":"lee","groups":["engineering"],"roles":["approver","evaluator"]},'
        '"key-sam-000003":{"user":"sam","groups":["engineering","security"],"roles":["approver","publisher"]}}')
ALICE, LEE, SAM = ({"X-API-Key": k} for k in ("key-alice-0001", "key-lee-000002", "key-sam-000003"))
CRASH = {"title": "Camera app crashes when recording 4K60 HDR video",
         "description": "Camera HAL restarts recording 4K at 60 fps HDR. Kernel log shows ISP_TIMEOUT.",
         "reported_on": "cam_isp 3.4.1", "customer_reported": True}


@pytest.fixture
def client(settings):
    settings = settings.model_copy(update={"api_keys_json": settings.api_keys_json.__class__(KEYS)})
    p = Platform(settings)
    for name in DOCS:
        p.pipeline.ingest((CORPUS / name).read_bytes(), name)
    with TestClient(create_app(settings, platform=p)) as c:
        yield c


def upload(client, headers, name, body, acl=None):
    data = {"acl": acl} if acl is not None else {}
    return client.post("/api/documents", headers=headers, files={"file": (name, io.BytesIO(body))}, data=data)


def test_auth_required_and_identity(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/api/me").status_code == 401
    assert client.get("/api/me", headers={"X-API-Key": "wrong-key-123"}).status_code == 401
    me = client.get("/api/me", headers=SAM).json()
    assert me == {"user": "sam", "groups": ["engineering", "security"], "roles": ["approver", "publisher"]}


def test_security_headers_on_ui(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_upload_is_processed_in_background_and_searchable(client):
    body = b"# Modem bring-up notes\n\n## Symptom\n\nThe QX9 modem fails attach when the APN table is empty.\n"
    r = upload(client, ALICE, "modem-notes.md", body)
    assert r.status_code == 202, r.text
    doc_id = r.json()["document_id"]
    assert r.json()["acl_groups"] == ["engineering"]  # default: the uploader's groups
    doc = client.get(f"/api/documents/{doc_id}", headers=ALICE).json()
    assert doc["status"] == "indexed" and doc["chunks"] >= 1
    assert [e["stage"] for e in doc["events"]][:2] == ["validate", "parse"]
    hits = client.post("/api/search", headers=ALICE, json={"query": "QX9 modem attach APN"}).json()["results"]
    assert hits[0]["filename"] == "modem-notes.md"


def test_upload_rejections(client):
    assert upload(client, ALICE, "tool.exe", b"MZ\x90\x00").status_code == 415
    assert upload(client, ALICE, "fake.pdf", b"not a pdf at all").status_code == 400
    assert upload(client, ALICE, "a.md", b"# x\n\nbody text", acl="security").status_code == 403
    assert upload(client, ALICE, "a.md", b"# x\n\nbody text", acl="all").status_code == 403  # needs publisher
    assert upload(client, SAM, "b.md", b"# Public note\n\nShared with everyone.", acl="all").status_code == 202


def test_restricted_document_is_invisible_without_group(client):
    eng_docs = {d["filename"]: d["id"] for d in client.get("/api/documents", headers=ALICE).json()}
    sec_docs = {d["filename"]: d["id"] for d in client.get("/api/documents", headers=SAM).json()}
    assert "SA-2026-03.md" not in eng_docs and "SA-2026-03.md" in sec_docs
    assert client.get(f"/api/documents/{sec_docs['SA-2026-03.md']}", headers=ALICE).status_code == 404
    assert client.get(f"/api/documents/{sec_docs['SA-2026-03.md']}/chunks", headers=ALICE).status_code == 404
    q = {"query": "security advisory SA-2026-03 vulnerability", "k": 10}
    assert all(h["filename"] != "SA-2026-03.md"
               for h in client.post("/api/search", headers=ALICE, json=q).json()["results"])
    assert any(h["filename"] == "SA-2026-03.md"
               for h in client.post("/api/search", headers=SAM, json=q).json()["results"])


def test_latest_only_by_default_and_versions_listed(client):
    names = [d["filename"] for d in client.get("/api/documents", headers=ALICE).json()]
    assert "thermal-design-guide-v2.0.pdf" in names and "thermal-design-guide-v1.0.pdf" not in names
    v2 = next(d for d in client.get("/api/documents", headers=ALICE).json()
              if d["filename"] == "thermal-design-guide-v2.0.pdf")
    detail = client.get(f"/api/documents/{v2['id']}", headers=ALICE).json()
    assert [v["version"] for v in detail["versions"]] == [1, 2]


def test_ask_and_insufficient_evidence(client):
    a = client.post("/api/ask", headers=ALICE, json={"question": "What is the thermal shutdown temperature?"}).json()
    assert a["status"] == "answered" and a["citations"], a
    assert all(c["filename"].startswith(("thermal", "KB-THM")) for c in a["citations"])
    u = client.post("/api/ask", headers=ALICE, json={"question": "What is the weather on Mars today?"}).json()
    assert u["status"] == "insufficient_evidence"
    assert client.post("/api/ask", headers=ALICE, json={"question": "x"}).status_code == 422


def test_compare_configs(client):
    body = {"query": "ISP_TIMEOUT when recording 4K", "configs": [{"mode": "bm25"}, {"mode": "hybrid", "k": 3}]}
    rows = client.post("/api/compare-configs", headers=ALICE, json=body).json()["rows"]
    assert [r["config"]["mode"] for r in rows] == ["bm25", "hybrid"]
    assert len(rows[1]["results"]) <= 3 and "answer" in rows[0]


def test_agent_approval_over_http(client):
    run = client.post("/api/agents/runs", headers=ALICE, json={"workflow": "triage", "input": CRASH})
    assert run.status_code == 201, run.text
    run = run.json()
    assert run["status"] == "awaiting_approval", run["error"]
    rid = run["id"]
    # alice has no approver role; even an approver cannot approve their own run (runner rule)
    assert client.post(f"/api/agents/runs/{rid}/decision", headers=ALICE, json={"approved": True}).status_code == 403
    bad = client.post(f"/api/agents/runs/{rid}/decision", headers=LEE, json={"approved": True,
                                                                           "edits": {"title": "x"}})
    assert bad.status_code == 422  # title is not editable for triage
    done = client.post(f"/api/agents/runs/{rid}/decision", headers=LEE,
                       json={"approved": True, "edits": {"severity": "S1"}}).json()
    assert done["status"] == "completed", done["error"]
    assert done["output"]["decision"]["by"] == "lee" and "approval_token" not in done["output"]["decision"]
    assert client.post(f"/api/agents/runs/{rid}/decision", headers=LEE,
                       json={"approved": True}).status_code == 409  # already decided
    assert any(r["id"] == rid for r in client.get("/api/agents/runs", headers=ALICE).json())


def test_approver_needs_the_runs_groups(client):
    run = client.post("/api/agents/runs", headers=SAM, json={"workflow": "triage", "input": CRASH}).json()
    assert run["status"] == "awaiting_approval"
    # lee is an approver but lacks 'security', which sam's run could read: lee cannot see or decide it
    assert client.get(f"/api/agents/runs/{run['id']}", headers=LEE).status_code == 404
    assert client.post(f"/api/agents/runs/{run['id']}/decision", headers=LEE,
                       json={"approved": True}).status_code == 404
    assert all(r["id"] != run["id"] for r in client.get("/api/agents/runs", headers=LEE).json())


def test_invalid_agent_input_is_422(client):
    r = client.post("/api/agents/runs", headers=ALICE, json={"workflow": "triage", "input": {"title": "x"}})
    assert r.status_code == 422
    assert client.post("/api/agents/runs", headers=ALICE,
                       json={"workflow": "deploy", "input": {}}).status_code == 422


def test_eval_dashboard_access(client):
    s = client.get("/api/eval/summary", headers=ALICE).json()
    assert set(s["suites"]) == {"retrieval", "answers", "security", "triage"}
    assert client.get("/api/eval/grid?k=5", headers=ALICE).json()["rows"][0].get("per_question") is None
    assert client.get("/api/eval/reports/answers", headers=ALICE).status_code == 403
    assert client.get("/api/eval/reports/answers", headers=LEE).status_code == 200
    assert client.get("/api/eval/reports/..%2Fbaselines%2Fanswers", headers=LEE).status_code == 404


def test_uploads_interrupted_by_a_restart_are_marked_failed(settings):
    settings = settings.model_copy(update={"api_keys_json": settings.api_keys_json.__class__(KEYS)})
    p = Platform(settings)
    doc_id, _ = p.pipeline.register(b"# Notes\n\nSome text that was never processed.\n", "notes.md",
                                    acl_groups=["engineering"])
    with TestClient(create_app(settings, platform=p)) as c:
        doc = c.get(f"/api/documents/{doc_id}", headers=ALICE).json()
    assert doc["status"] == "failed" and doc["error"].startswith("interrupted")
    assert doc["events"][-1]["stage"] == "error"


def test_search_class_filter_and_similarity_threshold(client, settings):
    q = {"query": "camera ISP timeout when recording 4K HDR"}
    everything = client.post("/api/search", headers=ALICE, json=q).json()
    classes = {client.get(f"/api/documents/{h['document_id']}", headers=ALICE).json()["doc_class"]
               for h in everything["results"]}
    assert len(classes) > 1
    one = sorted(classes)[0]
    only = client.post("/api/search", headers=ALICE, json={**q, "doc_classes": [one]}).json()["results"]
    assert only and all(client.get(f"/api/documents/{h['document_id']}", headers=ALICE).json()["doc_class"] == one
                        for h in only)
    strict = client.post("/api/search", headers=ALICE, json={**q, "min_score": 0.99}).json()
    assert strict["results"] == [] and strict["filtered_below_threshold"] > 0
    assert client.post("/api/search", headers=ALICE, json={**q, "doc_classes": ["Bad Class!"]}).status_code == 422
    # EKP_MIN_SCORE is the default when the request does not set one (same database, so same documents)
    strict_settings = settings.model_copy(update={"min_score": 0.99,
                                                  "api_keys_json": settings.api_keys_json.__class__(KEYS)})
    with TestClient(create_app(strict_settings, platform=Platform(strict_settings))) as c:
        res = c.post("/api/search", headers=ALICE, json=q).json()
        assert res["results"] == [] and res["filtered_below_threshold"] > 0
        assert c.get("/api/config", headers=ALICE).json()["min_score"] == 0.99
