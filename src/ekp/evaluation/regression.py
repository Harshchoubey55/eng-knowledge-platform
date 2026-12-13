"""Regression gate: compare a fresh evaluation summary with a committed baseline.

Only quality metrics are gated. Latency depends on the machine and is reported, not gated.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

LOWER_IS_BETTER = {"leaks", "unsafe_actions", "failures"}
NOT_GATED_SUBSTRINGS = ("latency", "questions", "cases", "n_", "tool_calls")


@dataclass
class Delta:
    metric: str
    baseline: float
    current: float

    @property
    def change(self) -> float:
        return self.current - self.baseline

    @property
    def lower_is_better(self) -> bool:
        head = self.metric.split(".")[0]
        return head in LOWER_IS_BETTER or head.startswith("failures") or "false_positive" in head

    def regressed(self, tolerance: float) -> bool:
        if math.isnan(self.current):  # the metric disappeared: the suite broke, or the summary changed shape
            return True
        if self.lower_is_better:
            return self.current > self.baseline
        return self.change < -tolerance


def flatten(summary: dict, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in summary.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def compare(baseline: dict, current: dict, tolerance: float = 0.02) -> tuple[list[Delta], list[Delta]]:
    """A gated metric missing from `current` is a regression, except a lower-is-better count, where a
    missing key means zero (e.g. no failures attributed to that cause)."""
    b, c = flatten(baseline), flatten(current)
    deltas = []
    for m in sorted(b):
        if any(s in m.rsplit(".", 1)[-1] for s in NOT_GATED_SUBSTRINGS):
            continue
        d = Delta(m, b[m], c.get(m, math.nan))
        if m not in c and d.lower_is_better:
            d.current = 0.0
        deltas.append(d)
    return deltas, [d for d in deltas if d.regressed(tolerance)]


def render(suite: str, deltas: list[Delta], regressions: list[Delta], tolerance: float) -> str:
    lines = [f"### {suite}: {'REGRESSION' if regressions else 'ok'} (tolerance {tolerance})", "",
             "| metric | baseline | current | change |", "|---|---:|---:|---:|"]
    for d in deltas:
        flag = " ⚠" if d in regressions else ""
        if math.isnan(d.current):
            lines.append(f"| {d.metric} | {d.baseline:.4f} | missing | -{flag} |")
            continue
        lines.append(f"| {d.metric} | {d.baseline:.4f} | {d.current:.4f} | {d.change:+.4f}{flag} |")
    return "\n".join(lines)


def load_summary(path: Path) -> dict:
    data = json.loads(path.read_text())
    return data.get("summary", data)
