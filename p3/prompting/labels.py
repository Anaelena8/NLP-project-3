"""How the 20 emojis are shown to the model, and how a generated answer is parsed back to a label.

Label formats (the "framing" question of step 1):
    letter  multiple choice A-T, as in common.INSTRUCTION (the shared default)   e.g. "C"
    emoji   the model answers with the emoji itself                              e.g. "😂"
    name    the model answers with the emoji's name                              e.g. "face with tears of joy"

Only free generation needs parsing (score mode ranks the 20 answers directly). The parser is
lenient: an answer counts if any surface form of a label appears (emoji, name, or in the letter
format the letter); the earliest match wins, ties go to the longest (so "camera with flash" beats
"camera"). Nothing found -> -1 (unparseable), counted as wrong.

Why not common.parse_letter: it takes the first character, so "I think it's (E)" parses as (I)
and "😂" as unparseable. This parser handles both; tests/test_prompting.py has the cases.
"""
from __future__ import annotations

import re

from p3 import common as C

FORMATS = ("letter", "emoji", "name")
LETTERS = C.LETTERS
NUM_LABELS = len(C.EMOJIS)
UNPARSEABLE = -1


def answer_string(label: int, fmt: str) -> str:
    """What the model should output for `label` (used for demos and for label scoring)."""
    if fmt == "letter":
        return LETTERS[label]
    if fmt == "emoji":
        return C.EMOJIS[label]
    if fmt == "name":
        return C.NAMES[label]
    raise ValueError(f"unknown label format {fmt!r}")


def options_block(fmt: str) -> str:
    if fmt == "letter":  # identical to the option list in common.INSTRUCTION
        return "\n".join(f"({l}) {e} {n}" for l, e, n in zip(LETTERS, C.EMOJIS, C.NAMES))
    if fmt == "emoji":
        return "\n".join(f"{e} ({n})" for e, n in zip(C.EMOJIS, C.NAMES))
    if fmt == "name":
        return "\n".join(f"{n} ({e})" for e, n in zip(C.EMOJIS, C.NAMES))
    raise ValueError(f"unknown label format {fmt!r}")


def answer_hint(fmt: str) -> str:
    return {
        "letter": "Just respond with the letter of the emoji (A-T).",  # as in common.INSTRUCTION
        "emoji": "Just respond with the emoji.",
        "name": "Just respond with the name of the emoji, exactly as written in the list.",
    }[fmt]


def _surface_forms(fmt: str) -> list[tuple[re.Pattern, int]]:
    forms: list[tuple[re.Pattern, int]] = []
    for i, (emoji, name) in enumerate(zip(C.EMOJIS, C.NAMES)):
        forms.append((re.compile(re.escape(emoji)), i))
        pat = re.escape(name).replace(r"\-", "[- ]?").replace(r"\ ", r"[\s_-]+")
        forms.append((re.compile(rf"(?<![a-z]){pat}(?![a-z])", re.I), i))
        if emoji == "🇺🇸":  # "US flag", "American flag", ...
            forms.append((re.compile(r"\b(?:US|USA|American)\s+flag\b", re.I), i))
    if fmt == "letter":
        for i, x in enumerate(LETTERS):
            # "C" alone, or "C)", "C.", "C:", "(C)" at the start, "(C)" anywhere, or "answer is C".
            # Any other capital letter is ignored: "I think..." must not parse as option (I).
            forms.append((re.compile(rf"^\s*\(?{x}(?:[).:]|\s*$|\s*\n)"), i))
            forms.append((re.compile(rf"\({x}\)"), i))
            forms.append((re.compile(rf"answer(?:\s+is)?\s*[:\-]?\s*\(?{x}(?![A-Za-z])", re.I), i))
    return forms


_FORMS = {fmt: _surface_forms(fmt) for fmt in FORMATS}


def parse_answer(text: str, fmt: str) -> int:
    text = text.replace("️", "")
    best = None  # (start, -length, label)
    for pattern, label in _FORMS[fmt]:
        m = pattern.search(text)
        if m:
            key = (m.start(), -(m.end() - m.start()), label)
            if best is None or key < best:
                best = key
    return best[2] if best else UNPARSEABLE
