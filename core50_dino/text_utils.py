"""Small text helpers (no VLM dependency)."""

from __future__ import annotations

import re


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def parse_choice(answer: str, choices: list[str]) -> str | None:
    """Map free-form text to one of `choices` (best effort)."""
    if not answer:
        return None
    ans = answer.strip()
    ans_norm = _normalize(ans)

    for c in choices:
        if c.lower() in ans.lower():
            return c

    for c in choices:
        cn = _normalize(c)
        if cn in ans_norm or ans_norm in cn:
            return c

    tokens = re.findall(r"[a-z][a-z0-9_]*", ans.lower())
    for tok in reversed(tokens):
        for c in choices:
            if tok == _normalize(c) or tok in _normalize(c):
                return c
    return None
