"""Every number written in README.md and docs/dmaic/*.md must come from a committed results/*.json file.

Rules:
* fenced code blocks, inline code, URLs / link targets and HTML comments are ignored;
* text between ``<!-- numbers:off -->`` and ``<!-- numbers:on -->`` (citations, licence text) is ignored;
* a number written with d decimals matches a JSON value x if round(x, d) equals it; a number followed by
  ``%`` also matches round(100 * x, d); thousands separators are allowed.
Structural numbers (rule numbers, step numbers, factor counts) are written in inline code, so they are
skipped by design rather than through an allow-list.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = [REPO / "README.md", *sorted((REPO / "docs" / "dmaic").glob("*.md"))]
NUM = re.compile(r"(?<![\w.\-/^])(-?\d{1,3}(?:,\d{3})+|-?\d+)(\.\d+)?(\s?%)?(?![\w/])")


def numeric_leaves(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            numeric_leaves(v, out)
            try:  # numeric dict keys such as die counts
                out.add(float(k))
            except ValueError:
                pass
    elif isinstance(obj, list):
        for v in obj:
            numeric_leaves(v, out)


def result_values() -> set[float]:
    vals: set[float] = set()
    for p in (REPO / "results").glob("*.json"):
        numeric_leaves(json.loads(p.read_text()), vals)
    return vals


def strip(text: str) -> str:
    text = re.sub(r"<!-- numbers:off -->.*?<!-- numbers:on -->", " ", text, flags=re.S)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"https?://\S+", " ", text)
    return text


def numbers(text: str):
    for m in NUM.finditer(strip(text)):
        whole, frac, pct = m.group(1), m.group(2) or "", m.group(3)
        yield m.group(0).strip(), float(whole.replace(",", "") + frac), len(frac) - 1 if frac else 0, bool(pct)


def matches(value: float, decimals: int, pct: bool, vals: set[float]) -> bool:
    for x in vals:
        if round(x, decimals) == value or round(-x, decimals) == value:
            return True
        if pct and round(100 * x, decimals) == value:
            return True
    return False


VALS = result_values()


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_number_comes_from_results(doc):
    assert doc.exists(), doc
    bad = [tok for tok, v, d, pct in numbers(doc.read_text()) if not matches(v, d, pct, VALS)]
    assert not bad, f"{doc.name}: numbers not found in results/*.json: {bad}"


def test_parser_sanity():
    toks = [t[0] for t in numbers("yield 93.28% over 811,457 wafers; WM-811K `2^3` see [x](a1.png) D0 0.113")]
    assert toks == ["93.28%", "811,457", "0.113"]
