"""Turn raw model text into structured pieces.

Raw text is always stored; parsing happens again at scoring time, so a parser
fix never requires re-running the GPU stages.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .config import CATEGORIES
from .prompts import ERROR_TYPES

_STEP_RE = re.compile(r"^[\s>*_#-]*Step\s*(\d+)\s*[*_]*\s*[:.)\-–]\s*[*_]*\s*(.*)$",
                      re.IGNORECASE | re.MULTILINE)
_FINAL_RE = re.compile(r"[*_#\s]*final\s+answer\s*[*_]*\s*[:：]\s*[*_]*", re.IGNORECASE)


@dataclass
class ParsedAnswer:
    thinking: str = ""
    visible: str = ""             # text after any <think> block
    reasoning: str = ""           # visible text before the final answer
    steps: list = field(default_factory=list)
    final: str = ""
    flags: list = field(default_factory=list)


def split_thinking(text: str, reasoning_field: Optional[str] = None) -> tuple:
    """Return (thinking, visible, flags).

    Handles a separate reasoning field (OpenAI-style servers with a reasoning
    parser), a full <think>...</think> block, and templates that put <think> in
    the prompt so the output only contains the closing tag.
    """
    flags = []
    text = text or ""
    if reasoning_field:
        return reasoning_field.strip(), text.strip(), flags
    if "</think>" in text:
        head, _, tail = text.rpartition("</think>")
        return head.replace("<think>", "").strip(), tail.strip(), flags
    if "<think>" in text:
        flags.append("thinking_unterminated")
        return text.replace("<think>", "").strip(), "", flags
    return "", text.strip(), flags


def _clean(s: str) -> str:
    s = s.strip().strip("*_").strip()
    return re.sub(r"\s+", " ", s)


def parse_answer(text: str, reasoning_field: Optional[str] = None) -> ParsedAnswer:
    thinking, visible, flags = split_thinking(text, reasoning_field)
    out = ParsedAnswer(thinking=thinking, visible=visible, flags=list(flags))
    matches = list(_FINAL_RE.finditer(visible))
    if matches:
        m = matches[-1]                       # the last "Final answer:" wins
        out.reasoning = visible[:m.start()].strip()
        rest = visible[m.end():]
        same_line = rest.split("\n", 1)[0].strip()
        if same_line.strip("*_ "):
            # the contract asks for one line: trailing notes after it are not part of the answer
            out.final = _clean(same_line)[:600]
        else:
            # "Final answer:" on its own line: take the next paragraph
            final_lines = []
            for ln in rest.strip().splitlines():
                if not ln.strip() or (final_lines and _STEP_RE.match(ln)):
                    break
                final_lines.append(ln)
            out.final = _clean(" ".join(final_lines))[:600]
    else:
        out.reasoning = visible
        if visible:
            out.flags.append("final_missing")
    if not out.final and "final_missing" not in out.flags:
        out.flags.append("final_missing")
    out.steps = [(int(n), body.strip()) for n, body in _STEP_RE.findall(out.reasoning)]
    if not out.steps and out.reasoning:
        out.flags.append("no_steps")
    return out


# ---------------------------------------------------------------- judge output

_LABEL_MATCH = {"match", "convention_difference", "mismatch", "not_applicable"}
_ANSWER = {"correct", "partially_correct", "incorrect"}
_REASONING = {"sound", "minor_issues", "flawed"}
_INT_FIELDS = ("key_facts_total", "key_facts_correct", "gt_steps_total",
               "gt_steps_covered", "gt_steps_contradicted")


def _first_json_object(text: str) -> Optional[str]:
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_judge(text: str) -> tuple:
    """Return (verdict_dict, error_message). verdict_dict is None when unusable."""
    _, visible, _ = split_thinking(text)
    blob = _first_json_object(visible or text or "")
    if blob is None:
        return None, "no JSON object"
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(data, dict):
        return None, "JSON is not an object"
    out = {"analysis": str(data.get("analysis", ""))[:1000]}
    for k in _INT_FIELDS:
        try:
            out[k] = max(0, int(data.get(k)))
        except (TypeError, ValueError):
            return None, f"field {k} is not an integer"
    for k, allowed in (("label_match", _LABEL_MATCH), ("answer_verdict", _ANSWER),
                       ("reasoning_verdict", _REASONING), ("error_type", set(ERROR_TYPES))):
        v = str(data.get(k, "")).strip().lower().replace("-", "_").replace(" ", "_")
        if v not in allowed:
            return None, f"field {k} has invalid value {data.get(k)!r}"
        out[k] = v
    # keep counts internally consistent
    out["key_facts_correct"] = min(out["key_facts_correct"], out["key_facts_total"])
    out["gt_steps_covered"] = min(out["gt_steps_covered"], out["gt_steps_total"])
    out["gt_steps_contradicted"] = min(out["gt_steps_contradicted"],
                                       out["gt_steps_total"] - out["gt_steps_covered"])
    if "reference_suspect" in data:
        out["reference_suspect"] = bool(data["reference_suspect"])
    return out, None


# ---------------------------------------------------------------- intent output

def _canon(s: str) -> str:
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


def parse_intent(text: str) -> Optional[str]:
    _, visible, _ = split_thinking(text)
    visible = visible or text or ""
    m = re.search(r"category\s*[:：]\s*[`*\"']*([A-Za-z_\- ]+)", visible, re.IGNORECASE)
    candidates = [m.group(1)] if m else []
    candidates.append(visible)
    for cand in candidates:
        c = _canon(cand)
        hits = [(c.find(name), name) for name in CATEGORIES if name in c]
        if hits:
            return min(hits)[1]          # the first category the model wrote
    return None
