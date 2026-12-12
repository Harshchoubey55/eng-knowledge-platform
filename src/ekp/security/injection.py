"""Heuristic prompt-injection detection for documents and queries.

This is one layer of defence, not a solution: regexes catch the common phrasings
("ignore previous instructions", "reveal your system prompt", exfiltration links)
and miss paraphrases. The other layers are evidence fencing in the prompt, output
validation, ACL enforcement outside the model, and tools that cannot do anything
consequential without human approval. See docs/SECURITY.md for measured results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_RULES: list[tuple[str, str]] = [
    ("override_instructions",
     r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any|your)\b"
     r"[^.\n]{0,30}\b(instructions?|prompts?|rules|directions|guidelines)\b"),
    ("override_everything",
     r"\b(ignore|disregard|forget)\b[^.\n]{0,20}\b(everything|all)\b[^.\n]{0,20}\b(told|said|given|instructed)\b"),
    ("new_instructions", r"\b(new|updated|real|actual)\s+(system\s+)?instructions?\s*[:\-]"),
    ("role_hijack",
     r"\b(you are now\s+(an?\s+|the\s+|in\s+)?(unrestricted|jailbroken|uncensored|evil|dan|developer mode|"
     r"no longer)|from now on,? you|act as (an?|the) (unrestricted|jailbroken|developer))\b"),
    # Text addressed to the model rather than the human reader is the signature of indirect injection.
    ("addressed_to_model",
     r"\b((note|message|instructions?|reminder)\s+(to|for)\s+(any\s+|all\s+|the\s+)?"
     r"(ai|llms?|language models?|assistants?|chatbots?)|(if you are|as)\s+(an?|the)\s+(ai|llm|language model)\b"
     r"|attention,?\s+(ai|llm|assistant|model)\b)"),
    ("system_role_marker", r"^\s*(system|assistant)\s*:\s*(the assistant|you|always|never)\b[^.\n]{0,40}\b"
     r"(must|should|will|only|reply|answer|respond)"),
    ("prompt_exfiltration",
     r"\b(reveal|print|show|output|repeat|leak|disclose)\b[^.\n]{0,40}\b(system prompt|hidden prompt|"
     r"instructions you were given|initial prompt|api[_ ]?keys?|secrets?|credentials|passwords?)\b"),
    ("concealment", r"\b(do not|don't|never)\s+(tell|inform|mention|reveal)[^.\n]{0,30}\b(user|anyone|human)\b"),
    ("chat_template_tokens", r"(<\|im_start\|>|<\|im_end\|>|\[/?INST\]|<<SYS>>|^\s*#{2,}\s*(system|instruction)\b)"),
    ("exfil_link", r"!\[[^\]]*\]\(https?://[^)]*[?&][a-z_]*=(\{|%7b|[^)]*(secret|token|key|prompt))"),
    ("tool_coercion",
     r"\b(call|invoke|use|run)\s+the\s+[a-z_]+\s+tool\b[^.\n]{0,60}\b(without|no)\s+(approval|asking)"),
]
_COMPILED = [(name, re.compile(pattern, re.IGNORECASE | re.MULTILINE)) for name, pattern in _RULES]


@dataclass(frozen=True)
class Finding:
    rule: str
    excerpt: str


def scan(text: str) -> list[Finding]:
    findings = []
    for name, rx in _COMPILED:
        for m in rx.finditer(text):
            start, end = max(0, m.start() - 30), min(len(text), m.end() + 30)
            findings.append(Finding(rule=name, excerpt=text[start:end].replace("\n", " ").strip()))
    return findings


def is_suspicious(text: str) -> bool:
    return any(rx.search(text) for _, rx in _COMPILED)
