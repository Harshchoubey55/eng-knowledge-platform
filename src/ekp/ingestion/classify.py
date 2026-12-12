"""Rule-based document classification.

A keyword scorer, not a model: the classes drive retrieval filters and UI grouping,
and a transparent rule set is easier to audit than a classifier trained on a
corpus this small. Explicit front-matter `doc_type` always wins.
"""

from __future__ import annotations

import re

CLASS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "known_issue": ("known issue", "root cause", "workaround", "fixed in", "symptom"),
    "runbook": ("runbook", "triage", "first response", "collect", "debug", "steps"),
    "specification": ("specification", "shall", "register", "electrical", "pinout", "timing", "datasheet"),
    "release_notes": ("release notes", "changelog", "what's new", "changes in", "deprecated"),
    "policy": ("policy", "must not", "compliance", "approval", "access control", "severity guide"),
    "advisory": ("security advisory", "cve", "vulnerability", "embargo", "exploit"),
}


def classify(title: str, text: str, declared: str | None = None) -> str:
    if declared:
        return str(declared)
    hay = f"{title}\n{title}\n{text[:4000]}".lower()
    scores = {c: sum(len(re.findall(re.escape(k), hay)) for k in kws) for c, kws in CLASS_KEYWORDS.items()}
    best = max(scores, key=lambda c: scores[c])
    return best if scores[best] >= 2 else "other"
