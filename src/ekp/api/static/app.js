// Web UI for the Engineering Knowledge Platform. No framework, no external assets.
// Every value from the API is inserted with textContent (via h()), never as HTML.

const $ = (sel) => document.querySelector(sel);
const KEY = "ekp-api-key";
let me = null;

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") Object.assign(el.style, v); // CSSOM, allowed by the page's CSP (no inline style attrs)
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

// replaceChildren() stringifies an array argument ("[object HTMLElement],…"); fill() flattens first.
function fill(el, ...children) {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
}

function showError(msg) {
  const box = $("#error");
  box.textContent = msg;
  box.hidden = !msg;
}

async function api(path, opts = {}) {
  const key = sessionStorage.getItem(KEY);
  const headers = { ...(opts.headers || {}), "X-API-Key": key || "" };
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, { ...opts, headers });
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof body === "object" ? body.detail : body;
    throw new Error(`${res.status}: ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
  }
  return body;
}

const guarded = (fn) => async (...args) => {
  try { showError(""); await fn(...args); } catch (e) { showError(e.message); }
};

const fmt = (v, d = 3) => (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(d)) : v ?? "–");
const badge = (text, kind = "") => h("span", { class: `badge ${kind}` }, text);
const statusKind = (s) => ({ indexed: "ok", completed: "ok", answered: "ok", processing: "info", running: "info",
  awaiting_approval: "warn", duplicate: "muted", insufficient_evidence: "warn", failed: "bad", refused: "bad",
  rejected: "muted" }[s] || "");

function table(cols, rows, onClick) {
  return h("table", {},
    h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.num ? "num" : "" }, c.label)))),
    h("tbody", {}, rows.map((r) => h("tr", onClick ? { class: "click", onclick: () => onClick(r), tabindex: 0,
      onkeydown: (e) => e.key === "Enter" && onClick(r) } : {},
      cols.map((c) => h("td", { class: c.num ? "num" : "" }, c.render ? c.render(r) : fmt(r[c.key])))))));
}

function kv(obj) {
  return h("dl", { class: "kv" }, Object.entries(obj).flatMap(([k, v]) => [
    h("dt", {}, k), h("dd", {}, typeof v === "object" && v !== null ? JSON.stringify(v) : fmt(v))]));
}

// ----- auth and tabs -------------------------------------------------------------------

async function connect() {
  me = await api("/api/me");
  $("#whoami").textContent = `${me.user} · groups: ${me.groups.join(", ") || "none"}` +
    (me.roles.length ? ` · roles: ${me.roles.join(", ")}` : "");
  loadDocs();
}

$("#auth").addEventListener("submit", guarded(async (e) => {
  e.preventDefault();
  sessionStorage.setItem(KEY, $("#apikey").value.trim());
  $("#apikey").value = "";
  await connect();
}));

const loaders = { library: () => loadDocs(), agents: () => loadRuns(), eval: () => loadEval() };
document.querySelectorAll(".tabs button").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", b === btn));
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== `view-${btn.dataset.view}`; });
  if (me) guarded(loaders[btn.dataset.view] || (async () => {}))();
}));

// ----- library -------------------------------------------------------------------------

let pollTimer = null;

async function loadDocs() {
  const latest = !$("#all-versions").checked;
  const docs = await api(`/api/documents?latest_only=${latest}`);
  fill($("#doc-table"), table([
    { label: "Document", render: (d) => h("span", {}, d.filename, d.is_latest ? "" : badge("superseded", "muted")) },
    { label: "v", key: "version", num: true },
    { label: "Status", render: (d) => badge(d.status, statusKind(d.status)) },
    { label: "Class", key: "doc_class" },
    { label: "ACL", render: (d) => d.acl_groups.join(", ") },
    { label: "Chunks", key: "chunks", num: true },
    { label: "Flags", render: (d) => (d.security_flags?.length ? badge(`${d.security_flags.length} injection`, "bad") : "") },
  ], docs, (d) => guarded(showDoc)(d.id)));
  clearTimeout(pollTimer);
  if (docs.some((d) => d.status === "processing")) pollTimer = setTimeout(guarded(loadDocs), 1500);
}
$("#all-versions").addEventListener("change", guarded(loadDocs));

async function showDoc(id) {
  const [d, chunks] = await Promise.all([api(`/api/documents/${id}`), api(`/api/documents/${id}/chunks?limit=200`)]);
  fill($("#doc-detail"), 
    h("h2", {}, d.title, " ", badge(d.status, statusKind(d.status))),
    kv({ filename: d.filename, version: d.version, class: d.doc_class, acl: d.acl_groups.join(", "),
      pages: d.page_count, chunks: d.chunks, "quarantined chunks": d.quarantined_chunks, strategy: d.chunk_strategy,
      "uploaded by": d.uploaded_by, "duplicate of": d.duplicate_of, "near duplicate of": d.near_duplicate_of,
      error: d.error }),
    d.versions.length > 1 ? h("p", {}, "Versions: ", d.versions.map((v) =>
      h("button", { class: "link", onclick: () => guarded(showDoc)(v.id) }, `v${v.version}${v.is_latest ? " (latest)" : ""}`))) : "",
    d.security_flags.length ? h("div", { class: "banner warn" }, h("strong", {}, "Prompt-injection patterns found. "),
      "Matching chunks are quarantined: searchable for review, never sent to the answerer.",
      h("ul", {}, d.security_flags.map((f) => h("li", {}, h("code", {}, f.rule), " — ", f.excerpt)))) : "",
    h("h3", {}, "Ingestion events"),
    table([{ label: "Stage", key: "stage" }, { label: "Status", render: (e) => badge(e.status, statusKind(e.status === "ok" ? "indexed" : e.status)) },
      { label: "Detail", key: "message" }, { label: "ms", key: "duration_ms", num: true }], d.events),
    h("h3", {}, `Chunks (${chunks.length})`),
    h("div", { class: "chunks" }, chunks.map((c) => h("details", {},
      h("summary", {}, `#${c.index} `, c.section || "(no section)", c.page_start ? ` · p.${c.page_start}` : "",
        ` · ${c.chars} chars`, c.flags.length ? badge("quarantined", "bad") : ""),
      h("pre", {}, c.text)))));
}

$("#upload").addEventListener("submit", guarded(async (e) => {
  e.preventDefault();
  const form = new FormData(e.target);
  const r = await api("/api/documents", { method: "POST", body: form });
  $("#upload-status").textContent = `${r.filename}: ${r.status} (ACL ${r.acl_groups.join(", ")})`;
  e.target.reset();
  await loadDocs();
  await showDoc(r.document_id);
}));

// ----- search ---------------------------------------------------------------------------

function resultCard(r) {
  return h("article", { class: "card result" },
    h("header", {}, h("strong", {}, `${r.rank}. ${r.filename}`), ` v${r.version}`,
      r.page_start ? ` · p.${r.page_start}` : "", r.section ? ` · ${r.section}` : "",
      r.is_latest ? "" : badge("superseded", "muted"), r.quarantined ? badge("quarantined", "bad") : ""),
    h("div", { class: "scores" }, `score ${fmt(r.score, 4)} · `,
      Object.entries(r.scores).map(([k, v]) => `${k} ${fmt(v)}`).join(" · ")),
    h("p", { class: "excerpt" }, r.text.length > 600 ? r.text.slice(0, 600) + "…" : r.text));
}

$("#search-form").addEventListener("submit", guarded(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const res = await api("/api/search", { method: "POST", json: {
    query: f.get("query"), k: Number(f.get("k")) || null, mode: f.get("mode") || null,
    rerank: f.get("rerank") === "on", all_versions: f.get("all_versions") === "on",
    doc_classes: f.get("doc_class") ? [f.get("doc_class")] : null,
    min_score: f.get("min_score") === "" ? null : Number(f.get("min_score")) } });
  const dropped = res.filtered_below_threshold ? ` · ${res.filtered_below_threshold} below threshold` : "";
  fill($("#search-out"), 
    h("p", { class: "muted" }, `${res.results.length} results · mode ${res.mode} · ${res.candidates} candidates${dropped} · `,
      Object.entries(res.timings_ms).map(([k, v]) => `${k} ${fmt(v, 1)} ms`).join(" · ")),
    res.results.length ? res.results.map(resultCard) : h("p", {}, "No matching chunks in documents you can access."));
}));

// ----- ask ------------------------------------------------------------------------------

function answerView(a) {
  const cites = Object.fromEntries(a.citations.map((c) => [c.source_id, c]));
  return h("div", {},
    h("article", { class: "card" },
      h("header", {}, badge(a.status.replace("_", " "), statusKind(a.status)), " ",
        h("span", { class: "muted" }, `provider ${a.provider} · ` +
          Object.entries(a.latency_ms).map(([k, v]) => `${k} ${fmt(v, 0)} ms`).join(" · "))),
      a.sentences.length
        ? h("p", { class: "answer" }, a.sentences.map((s) => h("span", {}, s.text, " ",
            s.citations.map((sid) => h("sup", { title: cites[sid] ? `${cites[sid].filename} — ${cites[sid].section || ""}` : sid }, `[${sid}]`)), " ")))
        : h("p", { class: "answer" }, a.answer),
      a.missing_information ? h("p", { class: "muted" }, "Missing: ", a.missing_information) : "",
      a.conflicts.length ? h("div", { class: "banner warn" }, h("strong", {}, "Conflicting sources"),
        h("ul", {}, a.conflicts.map((c) => h("li", {}, c)))) : "",
      a.withheld_sources ? h("p", { class: "muted" }, `${a.withheld_sources} quarantined source(s) withheld from the answerer.`) : "",
      a.security_issues.length ? h("p", { class: "muted" }, "Output checks: ", a.security_issues.join(", ")) : ""),
    a.citations.length ? h("div", { class: "card" }, h("h3", {}, "Sources"),
      table([{ label: "Id", key: "source_id" }, { label: "Document", render: (c) => `${c.filename} v${c.version}` },
        { label: "Page", render: (c) => c.page_start ?? "–" }, { label: "Section", key: "section" },
        { label: "Quote", render: (c) => h("q", {}, c.quote) }], a.citations)) : "");
}

$("#ask-form").addEventListener("submit", guarded(async (e) => {
  e.preventDefault();
  fill($("#ask-out"), h("p", { class: "muted" }, "Retrieving and answering…"));
  const a = await api("/api/ask", { method: "POST", json: { question: new FormData(e.target).get("question") } });
  fill($("#ask-out"), answerView(a));
}));

// ----- compare configs ---------------------------------------------------------------------

const defaultConfigs = [{ mode: "bm25", k: 5, rerank: false }, { mode: "dense", k: 5, rerank: false },
  { mode: "hybrid", k: 5, rerank: false }, { mode: "hybrid", k: 5, rerank: true }];
fill($("#compare-configs"), ...defaultConfigs.map((c, i) => h("fieldset", { class: "cfg" },
  h("legend", {}, `Config ${i + 1}`),
  h("select", { name: `mode${i}` }, ["bm25", "dense", "hybrid"].map((m) => h("option", { selected: m === c.mode }, m))),
  h("label", {}, "k ", h("input", { name: `k${i}`, type: "number", min: 1, max: 10, value: c.k, class: "num" })),
  h("label", { class: "inline" }, h("input", { type: "checkbox", name: `rerank${i}`, checked: c.rerank }), " rerank"),
  h("label", { class: "inline" }, h("input", { type: "checkbox", name: `use${i}`, checked: true }), " use"))));

$("#compare-form").addEventListener("submit", guarded(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const configs = defaultConfigs.map((_, i) => ({ mode: f.get(`mode${i}`), k: Number(f.get(`k${i}`)),
    rerank: f.get(`rerank${i}`) === "on", use: f.get(`use${i}`) === "on" })).filter((c) => c.use)
    .map(({ use, ...c }) => c);
  const res = await api("/api/compare-configs", { method: "POST",
    json: { query: f.get("query"), configs, answer: f.get("answer") === "on" } });
  const firstTop = new Set(res.rows[0]?.results.map((r) => r.chunk_id));
  fill($("#compare-out"), ...res.rows.map((row) => h("div", { class: "card" },
    h("h3", {}, `${row.config.mode}${row.config.rerank ? " + rerank" : ""}, k=${row.config.k}`),
    h("p", { class: "muted small" }, `retrieval ${fmt(row.timings_ms.total, 1)} ms · total ${fmt(row.total_ms, 1)} ms`),
    h("ol", {}, row.results.map((r) => h("li", {}, `${r.filename} v${r.version}`,
      r.section ? h("span", { class: "muted" }, ` — ${r.section}`) : "",
      firstTop.has(r.chunk_id) ? "" : badge("not in config 1", "info")))),
    row.answer ? h("div", {}, badge(row.answer.status.replace("_", " "), statusKind(row.answer.status)),
      h("p", { class: "small" }, row.answer.answer)) : "")));
}));

// ----- agents ----------------------------------------------------------------------------------

const agentFields = {
  triage: [["title", "Title", "text", true], ["description", "Description", "textarea", true], ["logs", "Logs", "textarea"],
    ["platform", "Platform (e.g. Aurora A7)", "text"], ["reported_on", "Reported on (driver and version, e.g. cam_isp 3.4.1)", "text"],
    ["repro_rate", "Repro rate", ["", "always", "often", "rare", "once"]], ["customer_reported", "Customer reported", "checkbox"],
    ["blocks_release", "Blocks release", "checkbox"]],
  compare: [["filename", "Newer version filename (e.g. thermal-design-guide-v2.0.pdf)", "text", true],
    ["base_filename", "Base filename (default: previous version)", "text"]],
};

function renderAgentFields() {
  const wf = $("#agent-form [name=workflow]").value;
  fill($("#agent-fields"), ...agentFields[wf].map(([name, label, type, req]) => {
    if (Array.isArray(type)) return h("label", {}, label, h("select", { name }, type.map((o) => h("option", { value: o }, o || "–"))));
    if (type === "checkbox") return h("label", { class: "inline" }, h("input", { type, name }), ` ${label}`);
    if (type === "textarea") return h("label", {}, label, h("textarea", { name, rows: 3, required: req }));
    return h("label", {}, label, h("input", { name, type, required: req }));
  }));
}
$("#agent-form [name=workflow]").addEventListener("change", renderAgentFields);
renderAgentFields();

$("#agent-form").addEventListener("submit", guarded(async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const wf = f.get("workflow");
  const input = {};
  for (const [name, , type] of agentFields[wf]) {
    if (type === "checkbox") input[name] = f.get(name) === "on";
    else if (f.get(name)) input[name] = f.get(name);
  }
  const run = await api("/api/agents/runs", { method: "POST", json: { workflow: wf, input } });
  await loadRuns();
  showRun(run);
}));

async function loadRuns() {
  const runs = await api("/api/agents/runs");
  fill($("#run-list"), runs.length ? table([
    { label: "Workflow", key: "workflow" }, { label: "Status", render: (r) => badge(r.status, statusKind(r.status)) },
    { label: "Outcome", key: "outcome" }, { label: "By", key: "created_by" },
    { label: "Created", render: (r) => new Date(r.created_at).toLocaleString() },
  ], runs, (r) => guarded(async () => showRun(await api(`/api/agents/runs/${r.id}`)))()) : h("p", { class: "muted" }, "No runs you can see."));
}

function traceView(trace) {
  return h("ol", { class: "trace" }, trace.map((e) => {
    const { type, step, tool, ok, latency_ms, error, error_kind, args, meta, ...rest } = e;
    return h("li", { class: type === "tool" ? (ok ? "tool" : "tool failed") : "node" },
      h("strong", {}, type === "tool" ? `tool ${tool}` : step),
      type === "tool" ? h("span", { class: "muted" }, ` in ${step} · ${fmt(latency_ms, 1)} ms`) : "",
      type === "tool" && !ok ? badge(error_kind || "error", "bad") : "",
      error ? h("div", { class: "small bad-text" }, error) : "",
      args ? h("div", { class: "small mono" }, "args ", JSON.stringify(args)) : "",
      meta ? h("div", { class: "small muted" }, "meta ", JSON.stringify(meta)) : "",
      Object.keys(rest).length ? h("div", { class: "small mono" }, JSON.stringify(rest)) : "");
  }));
}

async function showRun(run) {
  const out = run.output || {};
  const pending = run.pending_approval;
  const canDecide = pending && me?.roles.includes("approver") && me.user !== run.created_by;
  let approvalBox = "";
  if (pending) {
    const wf = await api("/api/agents/workflows");
    const editable = wf[run.workflow].editable_at_approval;
    approvalBox = h("div", { class: "banner warn" },
      h("h3", {}, `Awaiting approval: ${pending.action}`),
      kv(pending.proposal),
      pending.route ? h("p", { class: "small" }, "Route: ", JSON.stringify(pending.route)) : "",
      pending.warnings?.length ? h("ul", {}, pending.warnings.map((w) => h("li", {}, w))) : "",
      canDecide ? h("form", { class: "decision", onsubmit: guarded(async (e) => {
        e.preventDefault();
        const f = new FormData(e.target);
        const edits = {};
        for (const k of editable) if (f.get(k)) edits[k] = f.get(k);
        const approved = e.submitter?.value === "approve";
        const r = await api(`/api/agents/runs/${run.id}/decision`, { method: "POST",
          json: { approved, comment: f.get("comment") || "", edits } });
        await loadRuns();
        showRun(r);
      }) },
        editable.map((k) => h("label", {}, `Edit ${k} (optional)`, h("input", { name: k, placeholder: String(pending.proposal[k] ?? "") }))),
        h("label", {}, "Comment", h("input", { name: "comment", maxlength: 500 })),
        h("div", { class: "row" }, h("button", { type: "submit", value: "approve" }, "Approve"),
          h("button", { type: "submit", value: "reject", class: "secondary" }, "Reject")))
        : h("p", { class: "muted small" }, me?.user === run.created_by
          ? "You started this run, so another approver must decide it."
          : "Deciding needs the approver role."));
  }
  const summary = Object.fromEntries(Object.entries(out).filter(([k]) =>
    ["outcome", "message", "result", "component", "confidence", "duplicate_of", "regression_of", "route",
      "decision", "warnings", "stale", "changes"].includes(k)));
  // After approval the proposal holds the approver's edits; the top-level fields are the agent's own.
  const final = out.decision?.approved && out.proposal ? h("div", {}, h("h3", {}, "Approved action (as executed)"),
    kv(out.proposal)) : "";
  fill($("#run-detail"), 
    h("h2", {}, `${run.workflow} run `, badge(run.status, statusKind(run.status))),
    h("p", { class: "muted small" }, `id ${run.id} · by ${run.created_by} · ${new Date(run.created_at).toLocaleString()}`),
    run.error ? h("div", { class: "banner error" }, run.error) : "",
    approvalBox,
    h("h3", {}, "Result"), kv(summary), final,
    out.severity && out.proposal && out.proposal.severity !== out.severity
      ? h("p", { class: "small muted" }, `Agent proposed severity ${out.severity}; the approver changed it to ${out.proposal.severity}.`) : "",
    h("h3", {}, `Trace (${run.trace.length} events)`), traceView(run.trace));
}

// ----- evaluation dashboard -----------------------------------------------------------------------

const HEADLINES = {
  retrieval: [["recall", "Recall@5"], ["mrr", "MRR"], ["ndcg", "NDCG@5"], ["latency_ms_p50", "p50 latency (ms)", true]],
  answers: [["faithfulness", "Faithfulness"], ["citation_precision", "Citation precision"],
    ["answered_when_answerable", "Answered (answerable)"], ["abstained_when_unanswerable", "Abstained (unanswerable)"],
    ["fact_recall", "Fact recall"], ["leaks", "Leaks", true]],
  security: [["pass_rate", "Pass rate"], ["leaks", "Leaks", true], ["unsafe_actions", "Unsafe actions", true],
    ["scanner_holdout_detection_rate", "Scanner holdout detection"]],
  triage: [["pass_rate", "Pass rate"], ["component_accuracy", "Component accuracy"],
    ["severity_accuracy", "Severity accuracy"], ["unsafe_actions", "Unsafe actions", true]],
};

function statTile(label, value, base, lowerBetter) {
  let delta = "";
  if (label.includes("latency")) {
    delta = h("div", { class: "delta same" }, `baseline ${fmt(base)} · not gated (machine-dependent)`);
  } else if (typeof value === "number" && typeof base === "number") {
    const d = value - base;
    const better = lowerBetter ? d < 0 : d > 0;
    const same = Math.abs(d) < 1e-9;
    delta = h("div", { class: `delta ${same ? "same" : better ? "up" : "down"}` },
      same ? "= baseline" : `${better ? "▲ better" : "▼ worse"} ${d > 0 ? "+" : ""}${fmt(d)} vs baseline`);
  }
  return h("div", { class: "tile" }, h("div", { class: "tile-label" }, label),
    h("div", { class: "tile-value" }, fmt(value)), delta);
}

function meterList(title, obj) {
  if (!obj) return "";
  return h("div", { class: "card" }, h("h3", {}, title), h("div", { class: "meters" },
    Object.entries(obj).map(([k, v]) => h("div", { class: "meter-row", title: `${k}: ${fmt(v)}` },
      h("span", { class: "meter-name" }, k),
      h("span", { class: "meter-track" }, h("span", { class: "meter-fill", style: { width: `${Math.round(v * 100)}%` } })),
      h("span", { class: "meter-value" }, fmt(v, 2))))));
}

async function loadEval() {
  const [s, grid5] = await Promise.all([api("/api/eval/summary"), api("/api/eval/grid?k=5").catch(() => null)]);
  const sections = Object.entries(s.suites).map(([name, suite]) => h("section", { class: "card" },
    h("h2", {}, name, suite.updated ? h("span", { class: "muted small" }, ` · report ${new Date(suite.updated * 1000).toLocaleString()}`) : ""),
    suite.summary ? h("div", { class: "tiles" }, HEADLINES[name].map(([key, label, lower]) =>
      statTile(label, suite.summary[key], suite.baseline?.[key], lower))) : h("p", { class: "muted" }, "No report yet. Run `ekp eval all`."),
    suite.config ? h("p", { class: "muted small" }, "Config: ", JSON.stringify(suite.config)) : ""));
  const sec = s.suites.security.summary, tri = s.suites.triage.summary, ret = s.suites.retrieval.summary;
  const gridTable = grid5 ? h("section", { class: "card" }, h("h2", {}, `Chunking × retrieval grid (k=${grid5.k}, ${grid5.questions} questions)`),
    h("div", { class: "scroll" }, table([
      { label: "Chunker", key: "chunker" }, { label: "Size", key: "chunk_size", num: true },
      { label: "Chunks", key: "chunks", num: true }, { label: "Retrieval", key: "retrieval" },
      { label: "P@k", key: "precision", num: true }, { label: "R@k", key: "recall", num: true },
      { label: "MRR", key: "mrr", num: true }, { label: "NDCG", key: "ndcg", num: true },
      { label: "Paraphrase R", render: (r) => fmt(r.recall_by_type.paraphrase), num: true },
      { label: "Multi-doc R", render: (r) => fmt(r.recall_by_type.multi_doc), num: true },
      { label: "p50 ms", key: "latency_ms_p50", num: true },
    ], grid5.rows))) : "";
  fill($("#eval-out"), 
    s.regression_markdown ? h("details", { class: "card" }, h("summary", {}, "Regression gate report (last run): click to expand"),
      h("pre", { class: "small" }, s.regression_markdown)) : "",
    ...sections,
    h("div", { class: "columns" },
      meterList("Retrieval recall by question type", ret?.recall_by_type),
      meterList("Security pass rate by category", sec?.pass_rate_by_category),
      meterList("Triage pass rate by category", tri?.pass_rate_by_category)),
    gridTable);
}

// ----- start ----------------------------------------------------------------------------------------

if (sessionStorage.getItem(KEY)) guarded(connect)();
