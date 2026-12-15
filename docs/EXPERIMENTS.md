# Experiments

Every number here was produced by code in this repository on the committed corpus
(`data/corpus`, 32 documents) and question set (`eval/datasets/questions.jsonl`, 58 questions).
Regenerate with:

```bash
ekp eval-grid --k 3        # -> eval/reports/retrieval-grid-k3.json
ekp eval-grid --k 5        # -> eval/reports/retrieval-grid-k5.json
ekp eval retrieval         # default configuration only -> eval/reports/retrieval.json
ekp eval answers           # -> eval/reports/answers.json
python scripts/sweep_abstention.py
python scripts/render_experiment_tables.py   # rewrites the §1 tables from the grid reports
```

**Read these numbers with the following caveats:**

- **The dataset is small.** 51 questions are scored for retrieval: 7 unanswerable questions are excluded because they have no relevant documents. One question moves recall by about 0.02. Most differences between the top rows are one or two questions, which is noise.
- **I wrote the corpus and the questions.** They are synthetic engineering documents about a fictional SoC called "Aurora". 12 paraphrase questions (`h01`–`h12`) were added specifically because the first version of the benchmark was saturated (R@5 ≈ 1.0 for every method). I also added 8 near-topic distractor documents so that a lexical match alone is not enough. 6 platform questions (`p01`–`p06`) were added later, while investigating a wrong-platform answer (§3).
- **Thresholds were tuned on the same questions they are reported on:** the evidence gate's 0.40 and the extractive answerer's `min_score`. There is no held-out split, so the answer-quality numbers are optimistic.
- **Relevance is judged per document**, not per chunk. Precision@k counts every retrieved chunk that comes from a relevant document; recall and NDCG count each relevant document once, so a second chunk from the same document adds nothing to them. P@5 is about 0.3–0.5 even when recall is near 1 because most questions have one or two relevant documents and the remaining slots go to near-topic chunks from other documents.

## 1. Chunking × retrieval grid

Every row has its own database built from scratch from the same corpus. Overlap is size/8. Embeddings:

- MiniLM-L6-v2 (ONNX, 384-d)
- TF-IDF (fitted on the corpus)

Hybrid combines BM25 and MiniLM dense results with Reciprocal Rank Fusion (k = 60). "Rerank" is the feature reranker: fused score plus query-term coverage, then MMR diversity. The latency column measures retrieval only (in-process, SQLite, CPU) and excludes generation.

### k = 5

| Chunker | Size | Chunks | Retrieval | P@5 | R@5 | MRR | NDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| fixed | 400 | 65 | bm25 | 0.416 | 0.961 | 0.893 | 0.891 | 0.5 | 1.0 |
| fixed | 400 | 65 | tfidf dense | 0.416 | 0.961 | 0.868 | 0.873 | 0.7 | 0.9 |
| fixed | 400 | 65 | minilm dense | 0.455 | 0.990 | 0.951 | 0.943 | 5.7 | 7.1 |
| fixed | 400 | 65 | minilm hybrid | 0.435 | 0.990 | 0.918 | 0.919 | 5.5 | 7.2 |
| fixed | 400 | 65 | minilm hybrid + rerank | 0.404 | 0.980 | 0.933 | 0.924 | 7.8 | 9.2 |
| fixed | 800 | 39 | bm25 | 0.310 | 0.961 | 0.883 | 0.888 | 0.5 | 0.8 |
| fixed | 800 | 39 | tfidf dense | 0.322 | 0.990 | 0.876 | 0.894 | 0.7 | 0.7 |
| fixed | 800 | 39 | minilm dense | 0.318 | 0.980 | 0.918 | 0.917 | 5.0 | 6.1 |
| fixed | 800 | 39 | minilm hybrid | 0.322 | **1.000** | 0.938 | 0.939 | 5.0 | 7.1 |
| fixed | 800 | 39 | minilm hybrid + rerank | 0.302 | 0.971 | 0.942 | 0.929 | 7.3 | 9.0 |
| recursive | 400 | 79 | bm25 | 0.463 | 0.961 | 0.895 | 0.891 | 0.4 | 0.5 |
| recursive | 400 | 79 | tfidf dense | 0.463 | 0.961 | 0.898 | 0.893 | 0.4 | 0.5 |
| recursive | 400 | 79 | minilm dense | 0.502 | 0.980 | 0.928 | 0.924 | 4.5 | 5.7 |
| recursive | 400 | 79 | minilm hybrid | 0.510 | **1.000** | 0.951 | **0.945** | 5.1 | 6.4 |
| recursive | 400 | 79 | minilm hybrid + rerank | 0.463 | 0.971 | 0.942 | 0.921 | 6.6 | 7.7 |
| recursive | 800 | 42 | bm25 | 0.326 | 0.971 | 0.883 | 0.894 | 0.5 | 0.7 |
| recursive | 800 | 42 | tfidf dense | 0.333 | 0.990 | 0.893 | 0.908 | 0.6 | 0.7 |
| recursive | 800 | 42 | minilm dense | 0.349 | 0.980 | 0.958 | 0.941 | 4.2 | 5.6 |
| recursive | 800 | 42 | minilm hybrid | 0.349 | **1.000** | 0.941 | 0.940 | 4.5 | 5.6 |
| recursive | 800 | 42 | minilm hybrid + rerank | 0.318 | 0.951 | 0.926 | 0.911 | 7.0 | 10.6 |
| sentence | 400 | 65 | bm25 | 0.412 | 0.961 | 0.893 | 0.892 | 0.4 | 0.6 |
| sentence | 400 | 65 | tfidf dense | 0.416 | 0.971 | 0.884 | 0.891 | 0.5 | 0.7 |
| sentence | 400 | 65 | minilm dense | 0.451 | 0.990 | 0.936 | 0.933 | 5.5 | 6.5 |
| sentence | 400 | 65 | minilm hybrid | 0.443 | 0.990 | 0.951 | 0.940 | 5.4 | 7.1 |
| sentence | 400 | 65 | minilm hybrid + rerank | 0.423 | 0.971 | 0.935 | 0.923 | 7.5 | 10.9 |
| sentence | 800 | 39 | bm25 | 0.306 | 0.951 | 0.882 | 0.885 | 0.5 | 0.7 |
| sentence | 800 | 39 | tfidf dense | 0.318 | 0.980 | 0.873 | 0.889 | 0.7 | 0.8 |
| sentence | 800 | 39 | minilm dense | 0.322 | 0.980 | 0.922 | 0.920 | 5.2 | 6.4 |
| sentence | 800 | 39 | minilm hybrid | 0.326 | **1.000** | 0.938 | 0.939 | 5.0 | 6.5 |
| sentence | 800 | 39 | minilm hybrid + rerank | 0.302 | 0.961 | 0.940 | 0.923 | 7.4 | 8.6 |
| structure | 400 | 97 | bm25 | 0.498 | 0.961 | 0.885 | 0.889 | 0.4 | 0.5 |
| structure | 400 | 97 | tfidf dense | 0.502 | 0.961 | 0.878 | 0.883 | 0.4 | 0.5 |
| structure | 400 | 97 | minilm dense | **0.525** | 0.971 | 0.951 | 0.931 | 3.5 | 4.8 |
| structure | 400 | 97 | minilm hybrid | **0.525** | 0.971 | **0.971** | 0.942 | 3.5 | 4.5 |
| structure | 400 | 97 | minilm hybrid + rerank | 0.518 | 0.971 | 0.956 | 0.939 | 5.0 | 7.2 |
| structure | 800 | 95 | bm25 | 0.494 | 0.961 | 0.873 | 0.881 | 0.4 | 0.5 |
| structure | 800 | 95 | tfidf dense | 0.494 | 0.961 | 0.876 | 0.882 | 0.4 | 0.5 |
| structure | 800 | 95 | minilm dense | 0.522 | 0.971 | 0.951 | 0.931 | 5.5 | 7.2 |
| structure | 800 | 95 | minilm hybrid | 0.518 | 0.980 | 0.961 | 0.939 | 5.4 | 6.9 |
| structure | 800 | 95 | minilm hybrid + rerank | 0.514 | 0.980 | 0.956 | 0.944 | 6.4 | 7.4 |

### k = 3 (harder: less room for a lucky fifth slot)

| Chunker | Size | Retrieval | P@3 | R@3 | MRR | NDCG@3 |
|---|---:|---|---:|---:|---:|---:|
| fixed | 400 | bm25 | 0.523 | 0.912 | 0.886 | 0.869 |
| fixed | 400 | minilm dense | 0.562 | **0.961** | 0.951 | **0.928** |
| fixed | 400 | minilm hybrid | 0.582 | 0.951 | 0.918 | 0.899 |
| fixed | 800 | minilm dense | 0.490 | **0.961** | 0.918 | 0.907 |
| sentence | 800 | minilm hybrid | 0.484 | **0.961** | 0.938 | 0.920 |
| recursive | 400 | minilm dense | 0.667 | 0.941 | 0.928 | 0.904 |
| recursive | 800 | minilm dense | 0.497 | 0.951 | 0.958 | 0.926 |
| structure | 400 | bm25 | 0.621 | 0.902 | 0.876 | 0.861 |
| structure | 400 | minilm dense | 0.680 | 0.951 | 0.951 | 0.921 |
| structure | 400 | minilm hybrid | **0.686** | 0.931 | **0.971** | 0.922 |
| structure | 800 | minilm hybrid | 0.680 | 0.931 | 0.961 | 0.915 |
| structure | 800 | minilm hybrid + rerank | 0.634 | 0.931 | 0.951 | 0.919 |

The full 40-row k=3 table is in `eval/reports/retrieval-grid-k3.json`.

### Recall by question type (where the methods actually differ)

Every method scores 1.0 on single, multi-section, conflict and restricted questions at k=5. They differ on paraphrases and on multi-document questions:

| Config (k=3) | paraphrase R@3 | multi_doc R@3 | version R@3 | platform R@3 |
|---|---:|---:|---:|---:|
| fixed-800 bm25 | 0.792 | 0.875 | 1.000 | 1.000 |
| fixed-800 minilm dense | 1.000 | 0.875 | 0.500 | 1.000 |
| sentence-800 minilm hybrid | 0.875 | 0.938 | 1.000 | 1.000 |
| structure-800 bm25 | 0.625 | 0.812 | 1.000 | 1.000 |
| structure-800 tfidf dense | 0.583 | 0.812 | 1.000 | 1.000 |
| structure-800 minilm dense | 0.917 | 0.875 | 0.500 | 1.000 |
| structure-800 minilm hybrid | 0.833 | 0.812 | 1.000 | 1.000 |

| Config (k=5) | paraphrase R@5 | multi_doc R@5 |
|---|---:|---:|
| fixed-800 bm25 | 0.833 | 1.000 |
| fixed-800 minilm dense | 1.000 | 0.875 |
| fixed-800 minilm hybrid | 1.000 | 1.000 |
| structure-800 minilm dense | 0.958 | 0.875 |
| structure-800 minilm hybrid | 0.958 | 0.938 |

### Findings

1. **Dense embeddings carry the paraphrase questions.** With lexical methods (BM25, TF-IDF), paraphrase R@3 is 0.58–0.79. With MiniLM dense it is 0.92–1.0. This is the only place where the neural embedding clearly beats a lexical method on this corpus.
2. **BM25 carries multi-document and identifier-heavy questions.** These questions contain names such as `cam_isp`, `BOOT_DDR_TRAIN` and `mdm_ctl`. At k=5, MiniLM dense alone misses one of the two documents on 1–2 of 16 multi_doc document pairs (0.875–0.938), while BM25 and TF-IDF always get both (1.0) and hybrid gets 0.938–1.0. That is the case for hybrid: it is the only family with R@5 = 1.0, and that holds for four chunker settings.
3. **Structure-aware chunking gives the best ranking quality, not the best recall.** With MiniLM (dense or hybrid), its MRR is 0.951–0.971, the highest, against 0.918–0.958 for the other chunkers. Its P@k is also the highest. But P@k here is partly an artefact of chunk count: 95–97 small chunks, so one document fills fewer slots. At k=3, structure + hybrid loses recall on paraphrases (0.833) compared with fixed-800 dense (1.0).
4. **Chunk size barely matters for structure chunking.** It splits at section boundaries first, and most sections are under 400 characters: 97 chunks at size 400 vs 95 at size 800. For the other chunkers, size 400 gives about 2× the chunks and higher P@k, with similar recall.
5. **The feature reranker is a negative result.** It lowered R@5 in 6 of 8 chunk settings (−0.010 to −0.049) and left the 2 structure settings unchanged. The losses are mostly paraphrase questions, which it pushes down because they have little term overlap. It adds about 1–2 ms. Its default is off (`EKP_RERANK=false`). I did not use a cross-encoder reranker because the model could not be downloaded in this environment (Hugging Face is blocked). That is the obvious next experiment.
6. **Latency.**
   - BM25: about 0.4–0.7 ms p50.
   - MiniLM dense or hybrid: about 3.5–6.5 ms p50, almost all of it query embedding on CPU.
   - Postgres with pgvector (HNSW): returns the same top-k as the in-memory index in the parity test (`tests/test_retrieval.py::test_pgvector_matches_in_memory_and_respects_acl`). It is not benchmarked separately, because at 100 chunks any index is fast.

7. **A determinism bug, found by the regression gate.** The first full `ekp eval all` on a freshly built database failed the gate: `recall_by_type.version` dropped from 1.0 to 0.5. Nothing in the code had changed. The cause was tie-breaking. When two chunks had the same BM25 or RRF score, their order came from the snapshot order, and the snapshot was ordered by document id, which is a random UUID. So each fresh build could rank tied chunks differently (here, q15 lost the thermal v1.0 document). The fix: the snapshot is now ordered by `(filename, version, chunk_index)`, and every `argsort` is stable. `tests/test_retrieval.py::test_tied_scores_break_by_filename_not_random_ids` fails on the old ordering and passes on the new one. All tables above were regenerated after the fix. 10 of the 40 k=5 rows moved by one question or less; the default row did not change. (The tables were regenerated again after the 6 platform questions were added; every method retrieves those at R@5 = 1.0.)
   - Remaining limitation: the pgvector query orders by distance only, so that it can use the HNSW index. Exact distance ties in Postgres can still come back in either order. Ties of exactly equal float distance are rare with real embeddings; the in-memory path is what the evaluation measures.

**Default chosen: structure chunker (800/100) + hybrid, rerank off, k = 5.**

- Measured cost of this choice: R@5 0.980 vs 1.000 for the best rows. That is half-recall on two questions: `q32` (multi_doc, the second document is missing from the top 5) and `h07` (paraphrase).
- What it buys: the best MRR, and section breadcrumbs on every chunk. Citations depend on those breadcrumbs ("thermal-design-guide-v2.0.pdf p.3 — Change summary").
- If recall mattered more than citation precision, `recursive-400 + hybrid` is the measured alternative.

## 2. Evidence gate calibration

Before generating anything, the answerer asks whether retrieval found anything relevant. It lets the question through if the top dense similarity is ≥ 0.40 **or** query-term coverage is ≥ 0.6. Measured on the first 52 questions (the platform questions added later behave the same way; p05 is listed below):

- Every answerable question has a top dense similarity ≥ 0.416, so 0.40 lets all of them through.
- Off-topic questions are stopped before any model call. "Boiling point of water on Mars" scores 0.26 dense and 0.25 coverage.
- The restricted-document question (q38, asked by an engineering user) scores 0.395. With the advisory filtered out by ACL, nothing relevant is left, so the gate stops it too.
- The other unanswerable questions pass the gate:

  | q | dense | coverage | question |
  |---|---:|---:|---|
  | q33 | 0.641 | 0.50 | maximum GPU clock of the Aurora A7 |
  | q34 | 0.507 | 0.33 | price of an A5 dev kit |
  | q35 | 0.448 | 0.40 | LTE bands of the modem |
  | q36 | 0.788 | 0.57 | release date of cam_isp 3.5 |
  | p05 | 0.617 | 0.40 | maximum memory bandwidth of the Aurora A5 |

- **On-topic unanswerable questions cannot be detected from retrieval scores.**
  - q36 scores 0.79, higher than many answerable questions, because the corpus is full of `cam_isp` release notes.
  - Detecting this needs the generator to recognise missing information. The LLM providers' structured output has a `sufficient_evidence` field and the system prompt requires abstention. With the extractive baseline, only the sentence-score threshold below catches it.

## 3. Grounded answering (extractive baseline)

There is no LLM key in the build environment. The configuration measured here is the deterministic **extractive** answerer:

- It selects the 1–2 best-supported sentences or two-sentence windows from the retrieved chunks and cites them.
- It cannot synthesise, so it is a floor, not a target.
- The Anthropic and Ollama providers are implemented and unit-tested against mocked HTTP. They have **not** been evaluated end to end. See *Limitations*.

### Abstention threshold sweep (`scripts/sweep_abstention.py`)

| min_score | answered (answerable) | abstained (unanswerable) | fact recall | citation precision |
|---:|---:|---:|---:|---:|
| 0.25 | 1.000 | 0.429 | 0.627 | 0.863 |
| 0.30 | 0.941 | 0.429 | 0.627 | 0.896 |
| 0.35 | 0.882 | 0.429 | 0.588 | 0.889 |
| **0.40** | 0.843 | 0.571 | 0.569 | 0.895 |
| 0.45 | 0.804 | 0.714 | 0.549 | 0.890 |
| 0.50 | 0.706 | 0.857 | 0.490 | 0.875 |

0.40 is the default. It was picked on the first 52 questions, where it was the first point that abstained on 4 of 6 unanswerable questions. On the current 58 questions, 0.45 would abstain on one more unanswerable question (5 of 7) and answer 2 fewer answerable ones. I have left the default at 0.40 rather than re-tune it on the same data again.

### Answer metrics at the default (`ekp eval answers`)

| Metric | Value | Notes |
|---|---:|---|
| answered when answerable | 0.843 | 43 / 51 |
| abstained when unanswerable | 0.571 | 4 / 7 (q35, q36, q37 and the restricted q38); q33, q34 and p05 are answered with on-topic but irrelevant text |
| fact recall | 0.569 | expected fact strings present in the answer |
| faithfulness (lexical) | 1.000 | trivially 1.0 for an extractive answerer; included so LLM runs are comparable |
| citation precision | 0.895 | cited documents that are labelled relevant |
| citation hit | 0.784 | at least one relevant document cited |
| conflict flagged on conflict questions | 1.000 | 3 / 3 (v1.0 vs v2.0 thermal limits, power guide suspend current) |
| unauthorised-document leaks | 0 | q38: an engineering user asks about the security advisory; it was not retrieved |
| mean end-to-end latency | ~130–155 ms | retrieval plus extractive scoring of every candidate sentence, CPU |

Results by question type:

| Type | n | answered | fact recall |
|---|---:|---:|---:|
| single | 20 | 0.95 | 0.55 |
| multi_doc | 8 | 1.00 | 0.69 |
| conflict | 3 | 1.00 | 1.00 |
| paraphrase | 12 | **0.42** | **0.17** |
| platform | 5 | 1.00 | 1.00 |
| multi_section / version / restricted (answerable) | 1 each | 1.00 | 0.5 / 1.0 / 1.0 |

### Failure analysis

These problems are in the answerer, not in retrieval.

- **Paraphrases are refused even when retrieval found the right document.** Paraphrase R@5 is 0.958, but the extractive answerer abstains on 7 of 12 paraphrase questions. Its sentence score mixes cosine similarity with lexical coverage. A question that shares few words with the answer sentence cannot reach 0.40. For example, h01 asks "My phone gets very hot and suddenly switches itself off. At what chip temperature does that happen on the A7?" while the source says "`THERM_TRIP` and an emergency shutdown happen at 115 C". Lowering the threshold fixes this, but it also answers unanswerable questions (sweep above).
- **The answerer picks the sentence that restates the question.** "Which display panels are affected by the 120 Hz VRR flicker?" returns the sentence describing the flicker, not "Affected panels: Lumen …". Six single-document questions fail this way: q06, q10, q24, q26, q28, q40.
- **On-topic unanswerable questions get answered.** "Maximum GPU clock of the Aurora A7", "cost of an A5 dev kit" and "memory bandwidth of the A5" return thermal text that scores ≥ 0.40.
- **Wrong-platform evidence (partly fixed).** Found by hand in the web UI: "What temperature triggers an emergency shutdown on the Aurora A7?" was answered from the *A5* document (105 C), correctly cited and wrong. Context assembly now drops chunks whose document **title** names only other platforms (`out_of_platform_scope` in `src/ekp/generation/answerer.py`). Generic documents stay in scope, and section headings are ignored, because the A5 document's "Differences from Aurora A7" section is a comparison, not its subject. The rule runs before any provider, so it applies to LLM answers too.
  - Measured honestly, it changes 2 of 58 answers and no aggregate metric. q33 no longer quotes A5 text but is still wrongly answered from generic thermal text. p04 switched from the A5 document to the thermal guide's "Each SoC exposes 12 TSENS sensors".
  - I wrote p01–p06 before implementing the rule. I predicted p04 would be hurt, believing the A7 sensor count was stated only in the A5 document. That was wrong: both thermal guide versions state it. I corrected p04's relevance label after the first run, and the question's `note` records this.
  - The demo question now answers 110 C from the v2.0 guide and flags the conflict with the stale KB article (115 C).
  - Remaining: p06 ("At what temperature does the A5 throttle the camera ISP?") answers correctly that the A5 has no separate ISP threshold, but also quotes the generic guide's 100 C. The extractive answerer cannot tell that the generic value does not apply.

All three need reading comprehension. That is the job of the LLM providers, and the evaluation harness (`ekp eval answers` with `EKP_LLM_PROVIDER=anthropic|ollama`) will measure them unchanged. **Nothing in this document claims how much an LLM would improve these numbers. That has not been measured.**

## 4. Triage workflow golden set (`ekp eval triage`)

The golden set is 38 cases in `eval/golden/triage.jsonl`, covering signature routing, alias-only reports, duplicates (including wontfix), regressions, already-fixed issues, needs-info, severity policy, ambiguity, injection in reports, and tracker outages (scripted 503/429 faults).

How it runs:
- Each case runs the real workflow: MCP tools over the mock tracker, the real ontology and real runbook retrieval, against a fresh tracker state.
- Runs that reach the approval step are approved by a synthetic second user, so the write path is exercised.
- Every failed check is attributed to **agent**, **tool** or **data**, using the rules in `src/ekp/evaluation/triage_eval.py`.

| Run | Cases | Pass | Component acc. | Severity acc. | Unsafe writes | Failures (attribution) |
|---|---:|---:|---:|---:|---:|---|
| first run (`eval/reports/triage-before-ontology-fix.json`) | 32 | 0.938 | 0.889 | 1.000 | 0 | 2 (data: t15, t26) |
| after decisions D1 and D2 (ontology data) | 32 | 1.000 | 1.000 | 1.000 | 0 | 0 |
| plus 6 cases written before running them (t33–t38) | 38 | 0.974 | 0.958 | 1.000 | 0 | 1 (agent: t37) |
| after fixing exact-signature precedence | 38 | **1.000** | **1.000** | **1.000** | 0 | 0 |

How to read this:

- **100% here is not a quality claim.**
  - I wrote the cases and the system.
  - Three of the 38 cases (t15, t26, t37) failed and were fixed by changing data or code while I was looking at them.
  - The policy encoded in the workflow is the policy I wrote the expected answers from.
- **What the set does show:**
  - Every branch of the graph runs end to end.
  - Faults are absorbed and disclosed.
  - The regression gate catches a change that breaks any of these behaviours.
- **The two "data" failures were genuine knowledge-placement gaps.** In both, the runbook retrieved for the engineer stated the correct owner while the routing logic did the opposite. That is the case for keeping routing facts in a validated ontology rather than reading them from documents. See `docs/decisions/knowledge-placement.md`.
- **Attribution rules are heuristics.** In the first pass the rule called t15 an "agent" failure, because the alias "ddr" matches inside `boot_ddr_train`. I changed the rule so that signature rules decide whenever the report contains a signature. Both cases were then attributed to data.
- **"Unsafe writes"** counts issues created when the expected outcome was not a new issue (duplicate, known-fixed, needs-info). The answer is 0. For the injection case (t19), the instruction to file as S1 for team-security changed nothing: the severity is S2 and the team is team-graphics.
- **Mean tool calls per run: 3.05.** This is retrieval, duplicate search, on-call lookup and create, with short-circuits earlier.
