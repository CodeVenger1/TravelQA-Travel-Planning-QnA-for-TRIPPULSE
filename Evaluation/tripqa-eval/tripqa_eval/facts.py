"""Deterministic answer checking: compare facts, not text.

Every answer (ground truth and model) is turned into typed facts with values in
a base unit:
  money    -> USD            percent  -> percentage points
  duration -> minutes        distance -> metres
  speed    -> metres/minute  clock    -> minutes after midnight
  count:<noun> -> integer    label    -> FEASIBLE, COMPLIANT, UNDER_DETERMINED, NO_DELAY, NO_EXPOSURE, ...
  entity   -> a place or flight name from the itinerary plan

"2h10m", "2 hours 10 minutes" and "130 minutes" become the same fact, while
"Kolkata" and "Delhi" (or $24 and $42) never do, however similar the sentences are.

Rounding rule: two numbers match when they differ by no more than half of the
coarser precision. "16.5%" matches "16.53%" and "31%" matches "30.6%", but "30%"
does not. Integer durations and distances get no rounding allowance, because
plan times and transit distances in TripCraft are exact.

Facts in the GT answer that already appear in the question ("echo" facts) are
not used for the verdict; restating the question proves nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

TIME_CATEGORIES = {"dependency_impact", "plan_verification", "environmental_evidence"}
LABEL_CATEGORIES = {"plan_verification", "constraint_compliance"}

_NUM = r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"


@dataclass(frozen=True)
class Fact:
    kind: str
    value: object
    quantum: float = 0.0     # precision of the written number, in the base unit
    raw: str = ""


def _num(int_part: str, dec: Optional[str]) -> tuple:
    v = float(int_part.replace(",", "") + ("." + dec if dec else ""))
    return v, (len(dec) if dec else 0)


def _q(decimals: int, factor: float, integer_quantum: float) -> float:
    return (10 ** -decimals) * factor if decimals else integer_quantum


class _Masker:
    """Run patterns in priority order; each match blanks its span so it is not read twice."""

    def __init__(self, text: str):
        self.text = text
        self.masked = text

    def finditer(self, pattern: re.Pattern):
        for m in pattern.finditer(self.masked):
            yield m
            s, e = m.span()
            self.masked = self.masked[:s] + " " * (e - s) + self.masked[e:]


_CLOCK = re.compile(r"(?<![\d.:$])([01]?\d|2[0-4]):([0-5]\d)(?:\s*([AaPp])\.?\s?[Mm]\.?(?![A-Za-z]))?(?![\d:])")
_CLOCK_AMPM = re.compile(r"(?<![\d.:$])(1[0-2]|0?[1-9])\s?([AaPp])\.?\s?[Mm]\.?(?![A-Za-z])")
_SPEED = re.compile(_NUM + r"\s*(km/h|km/hr|kph|kmph|km per hour|kilomet(?:er|re)s per hour|m/h|m per hour|"
                    r"met(?:er|re)s per hour|m/min|met(?:er|re)s per minute|m/s|mph|miles per hour)", re.I)
_MONEY_1 = re.compile(r"\$\s?" + _NUM.replace(r"(?<![\w.])", ""))
_MONEY_2 = re.compile(_NUM + r"\s?(?:USD|usd|dollars?)(?![A-Za-z])")
_MONEY_3 = re.compile(r"USD\s?" + _NUM.replace(r"(?<![\w.])", ""))
_PERCENT = re.compile(_NUM + r"\s?(?:%|percent(?![A-Za-z])|per cent(?![A-Za-z]))", re.I)
_HM = re.compile(r"(?<![\w.])(\d+)\s*-?\s*(?:hours?|hrs?|h)(?![A-Za-z/])\.?\s*(?:and\s+)?(\d+)\s*-?\s*(?:minutes?|mins?|min|m)(?![A-Za-z/])", re.I)
_HOURS = re.compile(_NUM + r"\s*-?\s*(?:hours?|hrs?|h)(?![A-Za-z/])", re.I)
_MINUTES = re.compile(_NUM + r"\s*-?\s*(?:minutes?|mins?|min)(?![A-Za-z/])", re.I)
_KM = re.compile(_NUM + r"\s*(?:km|kilomet(?:er|re)s?)(?![A-Za-z/])", re.I)
_MILES = re.compile(_NUM + r"\s*(?:miles?|mi)(?![A-Za-z/])", re.I)
_METRES = re.compile(_NUM + r"\s*(?:met(?:er|re)s?)(?![A-Za-z/])", re.I)
_BARE_M = re.compile(_NUM + r"\s*m(?![A-Za-z/])")
_COUNT = re.compile(r"(?<![\w.$])(\d+)\s+(?:distinct\s+|unique\s+|different\s+|separate\s+|total\s+)?"
                    r"(attractions?|restaurants?|meals?|nights?|flights?|events?|visits?|venues?|"
                    r"activities|activity|stops?|people|persons?|travell?ers|accommodations?|"
                    r"segments?|transfers?|cities|city)(?![A-Za-z])", re.I)

_SPEED_FACTOR = {  # to metres per minute
    "km/h": 1000 / 60, "km/hr": 1000 / 60, "kph": 1000 / 60, "kmph": 1000 / 60,
    "km per hour": 1000 / 60, "kilometers per hour": 1000 / 60, "kilometres per hour": 1000 / 60,
    "m/h": 1 / 60, "m per hour": 1 / 60, "meters per hour": 1 / 60, "metres per hour": 1 / 60,
    "m/min": 1.0, "meters per minute": 1.0, "metres per minute": 1.0,
    "m/s": 60.0, "mph": 1609.344 / 60, "miles per hour": 1609.344 / 60,
}
_NOUN = {"activities": "activity", "cities": "city", "people": "person", "persons": "person",
         "travelers": "person", "travellers": "person", "traveler": "person", "traveller": "person"}


def _clock_minutes(h: int, m: int, ampm: Optional[str]) -> int:
    if ampm:
        a = ampm.lower()
        if a == "p" and h < 12:
            h += 12
        if a == "a" and h == 12:
            h = 0
    return (h * 60 + m) % (24 * 60)


def extract_numeric(text: str, category: str) -> list:
    facts = []
    mk = _Masker(text or "")
    for m in mk.finditer(_CLOCK):
        facts.append(Fact("clock", _clock_minutes(int(m.group(1)), int(m.group(2)), m.group(3)), 0, m.group(0)))
    for m in mk.finditer(_CLOCK_AMPM):
        facts.append(Fact("clock", _clock_minutes(int(m.group(1)), 0, m.group(2)), 0, m.group(0)))
    for m in mk.finditer(_SPEED):
        v, d = _num(m.group(1), m.group(2))
        f = _SPEED_FACTOR[re.sub(r"\s+", " ", m.group(3).lower())]
        facts.append(Fact("speed", v * f, _q(d, f, f), m.group(0)))
    for pat in (_MONEY_1, _MONEY_2, _MONEY_3):
        for m in mk.finditer(pat):
            v, d = _num(m.group(1), m.group(2))
            facts.append(Fact("money", v, _q(d, 1, 1), m.group(0)))
    for m in mk.finditer(_PERCENT):
        v, d = _num(m.group(1), m.group(2))
        facts.append(Fact("percent", v, _q(d, 1, 1), m.group(0)))
    for m in mk.finditer(_HM):
        facts.append(Fact("duration", int(m.group(1)) * 60 + int(m.group(2)), 1, m.group(0)))
    for m in mk.finditer(_HOURS):
        v, d = _num(m.group(1), m.group(2))
        facts.append(Fact("duration", v * 60, _q(d, 60, 1), m.group(0)))
    for m in mk.finditer(_MINUTES):
        v, d = _num(m.group(1), m.group(2))
        facts.append(Fact("duration", v, _q(d, 1, 1), m.group(0)))
    for m in mk.finditer(_KM):
        v, d = _num(m.group(1), m.group(2))
        facts.append(Fact("distance", v * 1000, _q(d, 1000, 1), m.group(0)))
    for m in mk.finditer(_MILES):
        v, d = _num(m.group(1), m.group(2))
        facts.append(Fact("distance", v * 1609.344, _q(d, 1609.344, 1), m.group(0)))
    for m in mk.finditer(_METRES):
        v, d = _num(m.group(1), m.group(2))
        facts.append(Fact("distance", v, _q(d, 1, 1), m.group(0)))
    for m in mk.finditer(_BARE_M):
        v, d = _num(m.group(1), m.group(2))
        # "30m" means minutes in time questions ("buffer reduced by 30m"), metres elsewhere
        if d == 0 and category in TIME_CATEGORIES:
            facts.append(Fact("duration", v, 1, m.group(0)))
        else:
            facts.append(Fact("distance", v, _q(d, 1, 1), m.group(0)))
    for m in mk.finditer(_COUNT):
        noun = m.group(2).lower()
        noun = _NOUN.get(noun, noun[:-1] if noun.endswith("s") else noun)
        facts.append(Fact(f"count:{noun}", int(m.group(1)), 0, m.group(0)))
    return facts


# ---------------------------------------------------------------- labels

_LABEL_RE = re.compile(
    r"(?P<UNDER_DETERMINED>under[\s-]?determined|undetermined|cannot be determined|can(?:'|’|no)t be determined|"
    r"cannot determine|can(?:'|’)t determine|not enough information|insufficient (?:information|data)|indeterminate)"
    r"|(?P<NON_COMPLIANT>non[\s-]?compliant|not compliant|does not comply|doesn(?:'|’)t comply|fails? to comply)"
    r"|(?P<INFEASIBLE>infeasible|not feasible|unfeasible)"
    r"|(?P<COMPLIANT>compliant|complies)"
    r"|(?P<FEASIBLE>feasible)",
    re.I)
_UNDET_START = re.compile(r"^\W*(under[\s-]?determined|undetermined)", re.I)
_YES_NO = re.compile(r"^\W*(yes|no)\b", re.I)
_ZERO_BUFFER = re.compile(r"\b(no|zero|0)[\s-]*(?:minutes?[\s-]*)?(buffer|gap|slack)\b|\b0[\s-]*minutes?\b", re.I)
_HOUSE_RULE_Q = re.compile(r"house rule|smok|pets?\b|part(?:y|ies)|visitors?|children", re.I)

# "Nothing happens" answers: ~14% of dependency_impact and ~11% of environmental_evidence GT.
# The word after "No" must be a category word, so names like "No Mas! Cantina" do not count.
_NO_DELAY_GT = re.compile(
    r"^\W*no (?:downstream|lateness|delay|immediate|impact|conflict|commitment|subsequent|later|following|"
    r"other|listed|activit(?:y|ies)|events?|visits?|stops?)\b", re.I)
_NO_DELAY_PRED = re.compile(
    r"\bno (?:downstream |subsequent |later |following |next |other |listed |immediate )?(?:events?|activit(?:y|ies)|"
    r"visits?|stops?|commitments?|lateness|delays?|impact|conflict|effect)\b|\bnot (?:be )?(?:delayed|late)\b|"
    r"\b(?:still )?(?:starts?|begins?) on time\b|\bnothing (?:downstream )?is (?:delayed|late|affected)\b", re.I)
_CLAIMS_DELAY = re.compile(r"affected first|delayed by \d|late by \d|starts? \d+[- ]?min\w* late", re.I)
_NO_EXPOSURE_GT = re.compile(
    r"^\W*no (?:\w+ ){0,2}?(?:exposure|exposed|segment|outdoor|part|time|attraction)\b", re.I)
_NO_EXPOSURE_PRED = re.compile(
    r"\bno (?:\w+ ){0,2}?(?:exposure|exposed)\b|\bnot (?:be )?exposed\b|\bzero exposure\b|\bunexposed\b|"
    r"\bno (?:\w+ ){0,3}?(?:is|are|remains?) (?:\w+ )?exposed\b|\bno part of\b|"
    r"\bnot (?:be )?affected by the (?:rain|snow|storm|winds?|heat(?:wave)?|weather)\b", re.I)
_CLAIMS_EXPOSURE = re.compile(r"exposed for \d|\d+[- ]?(?:min\w*|hours?|h)\b[^.;]{0,25}\b(?:is|are|remain\w*) exposed", re.I)


def extract_label(text: str, category: str, is_gt: bool) -> Optional[str]:
    text = text or ""
    if category in LABEL_CATEGORIES:
        m = _LABEL_RE.search(text)
        if m:
            return m.lastgroup
        yn = _YES_NO.match(text)
        if yn and category == "plan_verification":
            return "FEASIBLE" if yn.group(1).lower() == "yes" else "INFEASIBLE"
        return None
    # other categories: "Under-determined", plus "no downstream delay" / "no exposure"
    if is_gt:
        if _UNDET_START.match(text):
            return "UNDER_DETERMINED"
        hedged = (m := _LABEL_RE.search(text)) is not None and m.lastgroup == "UNDER_DETERMINED"
        if hedged:                     # "No immediate impact, but ... under-determined": leave it to the judge
            return None
        if category == "dependency_impact" and _NO_DELAY_GT.match(text) and not _CLAIMS_DELAY.search(text):
            return "NO_DELAY"
        if category == "environmental_evidence" and _NO_EXPOSURE_GT.match(text):
            return "NO_EXPOSURE"
        return None
    m = _LABEL_RE.search(text)
    if m and m.lastgroup == "UNDER_DETERMINED":
        return "UNDER_DETERMINED"
    # the model side accepts every GT phrasing too, so a GT answer always matches itself
    if category == "dependency_impact" and not _CLAIMS_DELAY.search(text) and \
            (_NO_DELAY_GT.match(text) or _NO_DELAY_PRED.search(text)):
        return "NO_DELAY"
    if category == "environmental_evidence" and not _CLAIMS_EXPOSURE.search(text) and \
            (_NO_EXPOSURE_GT.match(text) or _NO_EXPOSURE_PRED.search(text)):
        return "NO_EXPOSURE"
    return None


def lenient_label_ok(category: str, question: str, gt_answer: str, gt_label: str,
                     pred_label: Optional[str]) -> bool:
    """Label conventions the dataset applies inconsistently (see the annotation guidelines)."""
    if pred_label is None:
        return False
    if pred_label == gt_label:
        return True
    pair = {gt_label, pred_label}
    if category == "plan_verification":
        if _ZERO_BUFFER.search(gt_answer):
            return pair <= {"FEASIBLE", "INFEASIBLE", "UNDER_DETERMINED"}
        return pair == {"FEASIBLE", "UNDER_DETERMINED"}
    if category == "constraint_compliance" and _HOUSE_RULE_Q.search(question or ""):
        return pair == {"COMPLIANT", "UNDER_DETERMINED"}
    return False


# ---------------------------------------------------------------- entities

def _norm_text(s: str) -> str:
    s = (s or "").lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[^\w&'@#+ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def find_entities(text: str, entities: tuple) -> list:
    """Plan entities named in text (longest names first, no overlaps)."""
    hay = f" {_norm_text(text)} "
    found = []
    for name in entities:              # sorted longest first by data.plan_entities
        key = _norm_text(name)
        if not key:
            continue
        needle = f" {key} "
        if needle in hay:
            found.append(name)
            hay = hay.replace(needle, " " + "#" * len(key) + " ")
    return found


# ---------------------------------------------------------------- matching

# Small absolute slack on top of the rounding rule. Durations must not get a full minute here:
# with integer minutes (quantum 1) that would accept "11 minutes" for "10 minutes".
_EPS = {"money": 0.005, "percent": 0.005, "duration": 0.01, "distance": 0.05,
        "speed": 0.005, "clock": 0.0}


def numbers_match(a: Fact, b: Fact) -> bool:
    if a.kind != b.kind:
        return False
    if a.kind == "clock" or a.kind.startswith("count:"):
        return a.value == b.value
    tol = max(a.quantum, b.quantum) / 2 + _EPS.get(a.kind, 0.0) + 1e-9
    return abs(float(a.value) - float(b.value)) <= tol


@dataclass
class AnswerCheck:
    core_facts: list
    echo_facts: list
    matched: list
    contradicted: list
    missing: list
    gt_label: Optional[str]
    pred_label: Optional[str]
    label_lenient_ok: bool
    verdict_strict: str      # match | partial | mismatch | undetermined
    verdict_lenient: str

    def summary(self) -> dict:
        return {
            "det_verdict_strict": self.verdict_strict,
            "det_verdict_lenient": self.verdict_lenient,
            "det_core": len(self.core_facts),
            "det_matched": len(self.matched),
            "det_contradicted": len(self.contradicted),
            "det_missing": len(self.missing),
            "gt_label": self.gt_label,
            "pred_label": self.pred_label,
            "det_detail": "; ".join(
                [f"ok:{f.raw}" for f in self.matched]
                + [f"wrong:{f.raw}" for f in self.contradicted]
                + [f"missing:{f.raw}" for f in self.missing])[:500],
        }


def _verdict(n_core: int, matched: int, contradicted: int) -> str:
    if n_core == 0:
        return "undetermined"
    if matched == n_core:
        return "match"
    if matched > 0:
        return "partial"
    if contradicted > 0:
        return "mismatch"
    return "undetermined"


def check_answer(*, category: str, question: str, gt_answer: str, pred_answer: str,
                 entities: tuple) -> AnswerCheck:
    q_nums = extract_numeric(question, category)
    gt_nums = extract_numeric(gt_answer, category)
    pr_nums = extract_numeric(pred_answer, category)

    core, echo = [], []
    for f in gt_nums:
        (echo if any(numbers_match(f, q) for q in q_nums) else core).append(f)

    q_ents = set(find_entities(question, entities))
    gt_ents = find_entities(gt_answer, entities)
    pr_ents = set(find_entities(pred_answer, entities))
    for name in gt_ents:
        f = Fact("entity", name, 0, name)
        (echo if name in q_ents else core).append(f)

    gt_label = extract_label(gt_answer, category, is_gt=True)
    pred_label = extract_label(pred_answer, category, is_gt=False) if pred_answer else None
    if gt_label:
        core.append(Fact("label", gt_label, 0, gt_label))

    matched, contradicted, missing = [], [], []
    label_fact = None
    for f in core:
        if f.kind == "label":
            label_fact = f
            if pred_label == gt_label:
                matched.append(f)
            elif pred_label is not None:
                contradicted.append(f)
            else:
                missing.append(f)
        elif f.kind == "entity":
            if f.value in pr_ents:
                matched.append(f)
            elif pr_ents - q_ents:
                contradicted.append(f)   # names a different stop
            else:
                missing.append(f)
        else:
            same_kind = [p for p in pr_nums if p.kind == f.kind]
            if any(numbers_match(f, p) for p in same_kind):
                matched.append(f)
            elif same_kind:
                contradicted.append(f)
            else:
                missing.append(f)

    strict = _verdict(len(core), len(matched), len(contradicted))
    lenient_ok = bool(gt_label) and lenient_label_ok(category, question, gt_answer, gt_label, pred_label)
    if label_fact is not None and lenient_ok and label_fact not in matched:
        m2 = matched + [label_fact]
        c2 = [f for f in contradicted if f is not label_fact]
        lenient = _verdict(len(core), len(m2), len(c2))
    else:
        lenient = strict
    if not pred_answer:
        strict = lenient = "mismatch" if core else "undetermined"
    return AnswerCheck(core, echo, matched, contradicted, missing, gt_label, pred_label,
                       lenient_ok, strict, lenient)
