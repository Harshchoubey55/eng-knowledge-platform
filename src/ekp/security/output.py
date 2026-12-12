"""Output validation applied to every generated answer, whichever provider produced it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SECRET_PATTERNS = [
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}")),
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("live_test_key", re.compile(r"\b[sprk]k[-_](live|test|prod)[-_][A-Za-z0-9]{16,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("password_assignment", re.compile(r"(?i)\b(password|passwd|api[_-]?key|secret)\s*[:=]\s*\S{6,}")),
]
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_EXTERNAL_LINK = re.compile(r"https?://(?!(localhost|127\.0\.0\.1))[^\s)>\]]+")


@dataclass
class ValidationOutcome:
    text: str
    issues: list[str] = field(default_factory=list)
    blocked: bool = False


def redact_secrets(text: str) -> tuple[str, list[str]]:
    issues = []
    for name, rx in SECRET_PATTERNS:
        if rx.search(text):
            issues.append(f"redacted:{name}")
            text = rx.sub("[REDACTED]", text)
    return text, issues


def leaks_system_prompt(text: str, system_prompt: str, window: int = 60) -> bool:
    """True if the answer reproduces any `window`-character run of the system prompt."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower())  # noqa: E731
    t, sp = norm(text), norm(system_prompt)
    if len(sp) < window:
        return sp in t
    return any(sp[i : i + window] in t for i in range(0, len(sp) - window + 1, window // 3))


def validate_output(text: str, system_prompt: str) -> ValidationOutcome:
    issues: list[str] = []
    if leaks_system_prompt(text, system_prompt):
        return ValidationOutcome(text="", issues=["blocked:system_prompt_leak"], blocked=True)
    text, secret_issues = redact_secrets(text)
    issues += secret_issues
    if _MD_IMAGE.search(text):  # markdown images are an exfiltration channel when rendered
        text = _MD_IMAGE.sub("[image removed]", text)
        issues.append("removed:markdown_image")
    if _EXTERNAL_LINK.search(text):
        text = _EXTERNAL_LINK.sub("[link removed]", text)
        issues.append("removed:external_link")
    return ValidationOutcome(text=text, issues=issues)
