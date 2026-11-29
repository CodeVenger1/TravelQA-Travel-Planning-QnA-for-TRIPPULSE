"""Deterministic checks on the model's reasoning steps.

R2 arithmetic validity: every written equation such as "40 + 64 + 40 = $144",
"$248 / $1500 = 16.53%" or "13:00 - 10:50 = 2h10m" is recomputed.

R3 operand grounding: every number used as an operand must come from somewhere:
the itinerary data, the question, an earlier result in the same reasoning, a
clock difference between times the reasoning mentions, or a small constant
(people count, 60, 100). An ungrounded operand is usually an invented price,
time or distance.

Both checks are conservative: anything the parser cannot read with confidence
is left unchecked rather than counted as an error.

Equations are found with a small linear tokenizer instead of one big regex:
nested optional groups in a regex backtrack exponentially on long chains like
"295.08 + 122.45 + 441.64 + ..." that are not followed by "=".
"""

from __future__ import annotations

import bisect
import re
import warnings
from dataclasses import dataclass, field

from .facts import extract_numeric

_N = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_UNIT = (r"(?:%|USD|usd|dollars?|minutes?|mins?|min|hours?|hrs?|h|km|meters?|metres?|m|"
         r"people|persons?|nights?|travell?ers|per person|/person|pp)(?![A-Za-z])")
_TOK = re.compile(
    rf"(?P<num>(?P<dollar>\$)?\s?(?<![\w.:])(?P<val>{_N})(?![\d:])(?:\s?(?P<unit>{_UNIT}))?)"
    r"|(?P<op>[+\-*/×÷−–]|(?<![A-Za-z])x(?![A-Za-z])|\btimes\b)"
    r"|(?P<lp>\()|(?P<rp>\))|(?P<ws>\s+)|(?P<other>.)",
    re.IGNORECASE | re.DOTALL)
_RHS = re.compile(rf"\s*(?:about\s+|approximately\s+|approx\.?\s+|~\s*)?(?P<dollar>\$)?\s?(?P<val>{_N})(?![\d:])"
                  rf"(?:\s?(?P<unit>{_UNIT}))?", re.IGNORECASE)
_EQ_SIGN = re.compile(r"=|≈")
_CLOCK = r"(\d{1,2}):(\d{2})"
_CLOCK_SUB = re.compile(rf"{_CLOCK}\s*[-−–]\s*{_CLOCK}\s*=\s*(?P<rhs>[^.;,\n]{{1,30}})")
_CLOCK_ADD = re.compile(rf"{_CLOCK}\s*\+\s*(?P<dur>[^=\n]{{1,25}}?)\s*=\s*{_CLOCK}")
_ANY_CLOCK = re.compile(rf"(?<![\d.]){_CLOCK}(?![\d])")
_ANY_NUM = re.compile(rf"(?<![\w.]){_N}")

_TIME_UNITS = {"minute", "minutes", "min", "mins", "hour", "hours", "h", "hr", "hrs"}
_OP_MAP = {"×": "*", "x": "*", "X": "*", "times": "*", "÷": "/", "−": "-", "–": "-"}


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def _decimals(s: str) -> int:
    return len(s.split(".", 1)[1]) if "." in s else 0


def _unit_class(u: str, dollar: bool = False) -> str:
    if dollar:
        return "$"
    u = (u or "").lower()
    if u in ("", "people", "person", "persons", "night", "nights", "traveler", "travelers",
             "traveller", "travellers", "per person", "/person", "pp"):
        return ""
    if u in ("usd", "dollar", "dollars"):
        return "$"
    if u in _TIME_UNITS:
        return "hour" if u.startswith("h") else "min"
    if u in ("m", "meter", "meters", "metre", "metres"):
        return "m"
    return u


@dataclass
class ReasoningCheck:
    equations: int = 0
    arithmetic_errors: list = field(default_factory=list)
    operands: int = 0
    grounded: int = 0
    ungrounded: list = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "arith_checked": self.equations,
            "arith_errors": len(self.arithmetic_errors),
            "arith_error_detail": " | ".join(self.arithmetic_errors)[:400],
            "operands": self.operands,
            "operands_grounded": self.grounded,
            "ungrounded_detail": ", ".join(self.ungrounded[:10]),
        }


class NumberIndex:
    """Sorted numbers from a text (the itinerary context), for rounding-aware lookups."""

    def __init__(self, text: str):
        self.values = sorted({_to_float(m.group(0)) for m in _ANY_NUM.finditer(text or "")})

    def contains(self, v: float, decimals: int) -> bool:
        tol = 0.5 * 10 ** -decimals + 1e-9
        i = bisect.bisect_left(self.values, v - tol)
        return i < len(self.values) and self.values[i] <= v + tol


def _safe_eval(expr: str):
    if not re.fullmatch(r"[\d.+\-*/() ]+", expr) or expr.count("(") != expr.count(")"):
        return None
    try:
        # "2 (40 + 64)" compiles with a SyntaxWarning and then fails as a call; such text (often a
        # label like "Day 2" before a bracket) is left unchecked, so the warning is only noise
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return float(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 - digits and operators only
    except (SyntaxError, ZeroDivisionError, TypeError, ValueError, OverflowError):
        return None


def _lhs_expression(lhs_text: str):
    """The longest arithmetic expression that ends right before '='.

    Returns (expr_string, [(value, decimals, unit_class)], shown_text) or None.
    """
    tokens = [m for m in _TOK.finditer(lhs_text) if m.lastgroup != "ws"]
    start = len(tokens)
    while start > 0 and tokens[start - 1].lastgroup in ("num", "op", "lp", "rp"):
        start -= 1
    tail = tokens[start:]
    while tail and tail[0].lastgroup in ("op", "rp"):      # cannot start with an operator
        tail = tail[1:]
    nums = [t for t in tail if t.lastgroup == "num"]
    ops = [t for t in tail if t.lastgroup == "op"]
    if len(nums) < 2 or not ops:
        return None
    parts, operands = [], []
    prev = None
    for t in tail:
        kind = t.lastgroup
        if kind == "num":
            if prev == "num":                      # two numbers in a row: not an expression
                return None
            parts.append(t.group("val").replace(",", ""))
            operands.append((_to_float(t.group("val")), _decimals(t.group("val")),
                             _unit_class(t.group("unit"), bool(t.group("dollar")))))
        elif kind == "op":
            parts.append(_OP_MAP.get(t.group(0), t.group(0)))
        else:
            parts.append(t.group(0))
        prev = kind
    shown = lhs_text[tail[0].start():].strip()
    return " ".join(parts), operands, shown


_CONTINUES = re.compile(rf"\s*(?:[+\-*/×÷−–]|x(?![A-Za-z]))\s*\$?\s?{_N}")
_ANY_RHS = re.compile(rf"(?:=|≈)\s*(?:about\s+|approximately\s+|~\s*)?\$?\s?(?<![\w.:])({_N})(?![\d:])")
_CONVERSIONS = {("min", "hour"): 1 / 60, ("hour", "min"): 60.0, ("m", "km"): 1 / 1000, ("km", "m"): 1000.0}


def _check_equations(text: str, context_index: "NumberIndex"):
    """Yield (ok, description, operands, claimed_value) for each checkable equation.

    Tolerance: one unit in the last written digit of the result (rounding or
    truncation), plus the rounding error carried by operands that are not exact
    data values (e.g. 0.0333 for 1/30).
    """
    for eq in _EQ_SIGN.finditer(text):
        rhs = _RHS.match(text, eq.end())
        if not rhs:
            continue
        if _CONTINUES.match(text, rhs.end()):
            continue                                # "= 144 + 144 + 120 = 408": check the last link only
        lhs = _lhs_expression(text[max(0, eq.start() - 250):eq.start()])
        if lhs is None:
            yield from _check_conversion(text, eq, rhs)
            continue
        expr, operands, shown = lhs
        value = _safe_eval(expr)
        if value is None:
            continue
        claimed = _to_float(rhs.group("val"))
        d = _decimals(rhs.group("val"))
        r_unit = _unit_class(rhs.group("unit"), bool(rhs.group("dollar")))
        lhs_units = {u for _, _, u in operands} - {""}
        if len(lhs_units) > 1 and lhs_units != {"$", "%"}:
            continue                                # mixed units: not safely checkable
        inexact = [(v, dd) for v, dd, _ in operands if dd > 0 and not context_index.contains(v, dd)]
        if any(op in expr for op in "*/"):
            rel = sum(0.5 * 10 ** -dd / abs(v) for v, dd in inexact if v)
            prop = rel * abs(value)
        else:
            prop = sum(0.5 * 10 ** -dd for _, dd in inexact)
        candidates = [value, -value]                # direction is often stated in words ("$18 more")
        if r_unit == "%" and "%" not in lhs_units:
            candidates += [value * 100, -value * 100]
        elif lhs_units and r_unit and lhs_units != {r_unit}:
            candidates += [value / 60, value * 60, value / 1000, value * 1000]
        # last-digit allowance of the written result, plus operand rounding scaled to each candidate
        ok = any(abs(c - claimed) <= 10 ** -d + prop * abs(c) / max(abs(value), 1e-9) + 1e-9
                 for c in candidates)
        desc = f"{shown} = {rhs.group(0).strip()} (computed {value:.6g})"
        yield ok, desc, [(v, dd) for v, dd, _ in operands], claimed


def _check_conversion(text: str, eq: re.Match, rhs: re.Match):
    """'30 minutes = 0.5 hours', '2h10m = 130 minutes', '2638.55 m = 2.64 km'."""
    if not rhs.group("unit"):
        return
    window = text[max(0, eq.start() - 40):eq.start()].rstrip()
    u2 = _unit_class(rhs.group("unit"), bool(rhs.group("dollar")))
    value = None
    if u2 in ("min", "hour"):
        durs = [f for f in extract_numeric(window, "plan_verification")
                if f.kind == "duration" and window.endswith(f.raw.rstrip())]
        raw = durs[-1].raw.strip() if durs else ""
        same_unit = (re.fullmatch(r"[\d.,]+\s*-?\s*(?:h|hours?|hrs?)", raw, re.I) and u2 == "hour") or \
                    (re.fullmatch(r"[\d.,]+\s*-?\s*(?:m|mins?|minutes?)", raw, re.I) and u2 == "min")
        if durs and not same_unit and \
                not re.search(r"[+\-*/×÷−–)]\s*$", window[:len(window) - len(durs[-1].raw.rstrip())]):
            minutes = float(durs[-1].value)
            value = minutes / 60 if u2 == "hour" else minutes
            shown = durs[-1].raw
    else:
        m = re.search(rf"(?<![\w.:])({_N})\s?({_UNIT})$", window, re.IGNORECASE)
        if m:
            factor = _CONVERSIONS.get((_unit_class(m.group(2)), u2))
            if factor is not None:
                value = _to_float(m.group(1)) * factor
                shown = m.group(0)
    if value is None:
        return
    claimed = _to_float(rhs.group("val"))
    if abs(value - claimed) < 1e-9 and u2 == "min":
        return                                       # "130 minutes = 130 minutes": nothing to check
    d = _decimals(rhs.group("val"))
    ok = abs(value - claimed) <= 10 ** -d + 1e-9
    yield ok, f"{shown.strip()} = {rhs.group(0).strip()} (computed {value:.6g})", [], claimed


def _minutes_from(text: str):
    facts = [f for f in extract_numeric(text, "plan_verification") if f.kind == "duration"]
    return facts[0].value if facts else None


def check_reasoning(reasoning: str, question: str, context_index: NumberIndex) -> ReasoningCheck:
    rc = ReasoningCheck()
    text = reasoning or ""
    derived = []
    operand_pool = []
    has_flight = bool(re.search(r"\bflight\b|\bF\d{7}\b", text + " " + (question or ""), re.I))

    for ok, desc, operands, claimed in _check_equations(text, context_index):
        rc.equations += 1
        if not ok:
            rc.arithmetic_errors.append(desc)
        operand_pool.extend(operands)
    # every value written after "=" counts as derived, even after a worded left side
    derived.extend(_to_float(m.group(1)) for m in _ANY_RHS.finditer(text))
    # "1h29m" used later as "89": compound durations count as derived minutes
    derived.extend(float(f.value) for f in extract_numeric(text, "plan_verification")
                   if f.kind == "duration" and re.search(r"\d\s*-?\s*(?:h|hours?|hrs?)\.?\s*(?:and\s+)?\d", f.raw))

    for m in _CLOCK_SUB.finditer(text):
        a = int(m.group(1)) * 60 + int(m.group(2))
        b = int(m.group(3)) * 60 + int(m.group(4))
        claimed = _minutes_from(m.group("rhs"))
        if claimed is None:
            continue
        rc.equations += 1
        diffs = [(a - b) % 1440, (b - a) % 1440]
        if has_flight:
            # flight times are local; a whole-hour gap is a time-zone change, not an error
            diffs += [x + k * 60 for x in diffs[:2] for k in (-3, -2, -1, 1, 2, 3)]
        if all(abs(x - claimed) > 1 for x in diffs):
            rc.arithmetic_errors.append(f"{' '.join(m.group(0).split())} (computed {(a - b) % 1440} min)")
        derived.append(float(claimed))

    for m in _CLOCK_ADD.finditer(text):
        start = int(m.group(1)) * 60 + int(m.group(2))
        dur = _minutes_from(m.group("dur"))
        end = int(m.group(4)) * 60 + int(m.group(5))
        if dur is None:
            continue
        rc.equations += 1
        got = int(round(start + dur)) % 1440
        if abs(got - end) > 1:
            rc.arithmetic_errors.append(f"{' '.join(m.group(0).split())} (computed {got // 60:02d}:{got % 60:02d})")

    # ---- grounding of operands
    q_index = NumberIndex(question)
    clocks = [int(h) * 60 + int(mi) for h, mi in _ANY_CLOCK.findall(text + " " + (question or ""))]
    gaps = set()
    for i, a in enumerate(clocks):
        for b in clocks[i + 1:]:
            g = abs(a - b)
            gaps.update({g, 1440 - g, round(g / 60, 2)})
    derived_set = sorted(set(derived))

    def grounded(v: float, d: int) -> bool:
        if v in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 24, 60, 100, 1000):
            return True
        if context_index.contains(v, d) or q_index.contains(v, d):
            return True
        tol = 0.5 * 10 ** -d + 1e-9
        if any(abs(v - g) <= tol for g in derived_set):
            return True
        if any(abs(v - g) <= max(tol, 0.01) for g in gaps):
            return True
        # per-person value scaled by the group size ("$37.5 pp, $75 for 2")
        if any(context_index.contains(v / k, d + 2) for k in range(2, 13)):
            return True
        return context_index.contains(v * 100, max(d - 2, 0)) or context_index.contains(v / 100, d + 2)

    for v, d in operand_pool:
        rc.operands += 1
        if grounded(v, d):
            rc.grounded += 1
        else:
            rc.ungrounded.append(f"{v:g}")
    return rc
