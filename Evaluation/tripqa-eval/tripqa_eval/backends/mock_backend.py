"""A model stand-in for testing the pipeline without a GPU.

Answer stage modes:
  echo_gt   - answers with the GT steps and GT answer (should score ~100%)
  perturb   - GT with numbers shifted and labels flipped on about half the items
  blank     - no final answer (checks the failure accounting)
  simulate  - a pretend LLM that makes the mistakes real models make, at rates
              that grow with trip length: arithmetic slips, invented values,
              misread questions, partial answers, the other side of a label
              convention, a right answer reached through a flawed step, and
              truncated output. Use it to see what a report looks like.
              The numbers it produces say nothing about any real model.

Judge stage: in simulate mode the judge knows which mistake was injected and
returns the matching verdict, wrong on purpose for ~6% of items (so judge vs
deterministic agreement is not trivially 100%). In the other modes it grades
with a crude rule (exact GT answer -> correct).
Intent stage: returns the true category for about 80% of items, confusing
plausible pairs (plan_verification vs dependency_impact, and so on).
"""

from __future__ import annotations

import hashlib
import json
import random
import re

from ..config import CATEGORIES, ModelConfig
from .base import GenRequest, GenResult


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def _perturb(text: str, key: str) -> str:
    def bump(m):
        v = m.group(0)
        if "." in v:
            return f"{float(v) * 1.13:.2f}"
        return str(int(v) + 7)
    out = re.sub(r"(?<![\w:.])\d+(?:\.\d+)?(?![\d:])", bump, text)
    swaps = [("Non-compliant", "Compliant"), ("Infeasible", "Feasible"), ("Under-determined", "Feasible")]
    for a, b in swaps:
        if out.startswith(a):
            return b + out[len(a):]
        if out.startswith(b):
            return a + out[len(b):]
    return out


# ---------------------------------------------------------------- simulate mode

_NUM = re.compile(r"(?<![\w:.,])\d+(?:\.\d+)?(?![\d:])")
_BASE_ERROR = {"global_reasoning": 0.45, "plan_verification": 0.30, "dependency_impact": 0.35,
               "constraint_compliance": 0.20, "environmental_evidence": 0.35,
               "counterfactual_intervention": 0.40, "hidden_assumption": 0.45}
_SPLIT_FACTOR = {"3day": 1.0, "5day": 1.15, "7day": 1.3}
_MISTAKES = [("arithmetic_slip", 0.25), ("invented_value", 0.15), ("misread", 0.15),
             ("partial", 0.15), ("right_answer_flawed_step", 0.12), ("truncated", 0.08),
             ("label_convention", 0.10)]
_HOUSE_RULE = re.compile(r"house rule|smok|pets?\b|part(?:y|ies)|visitors?|children", re.I)


def _shift(v: str) -> str:
    if "." in v:
        d = len(v.split(".")[1])
        return f"{float(v) * 1.08 + 1:.{d}f}"
    n = int(v)
    return str(n + max(1, round(0.1 * n)) if n else 5)


def _core_numbers(answer: str, question: str) -> list:
    q = set(_NUM.findall(question))
    return [m for m in _NUM.finditer(answer) if m.group(0) not in q]


def _replace_last(text: str, old: str, new: str) -> str:
    hits = [m for m in _NUM.finditer(text) if m.group(0) == old]
    if not hits:
        return text
    m = hits[-1]
    return text[:m.start()] + new + text[m.end():]


def _paraphrase(answer: str) -> str:
    a = re.sub(r"(\d+)h\s?(\d+)m\b", r"\1 hours \2 minutes", answer)
    a = re.sub(r"(\d+)-minute\b", r"\1 minute", a)
    a = re.sub(r"(\d+\.\d)\d%", r"\1%", a)                      # 16.53% -> 16.5%
    return a


def _label_flip(category: str, question: str, answer: str):
    if category == "plan_verification":
        if answer.startswith("Feasible"):
            return "Under-determined" + answer[len("Feasible"):]
        if answer.startswith("Under-determined"):
            return "Feasible" + answer[len("Under-determined"):]
    if category == "constraint_compliance" and _HOUSE_RULE.search(question):
        if answer.startswith("Compliant"):
            return "Under-determined" + answer[len("Compliant"):]
        if answer.startswith("Under-determined"):
            return "Compliant" + answer[len("Under-determined"):]
    return None


def simulate(item_id: str, question: str, gt_reasoning: str, gt_answer: str) -> dict:
    """Deterministic for a given item: the answer stage and the judge stage agree on the outcome."""
    rng = random.Random(_h("sim:" + item_id))
    split, _, category, _ = item_id.split(":")
    p_err = min(0.85, _BASE_ERROR.get(category, 0.35) * _SPLIT_FACTOR.get(split, 1.0))
    steps = [s.strip() for s in re.split(r"\s*(?=Step \d+\s*:)", gt_reasoning) if s.strip()]
    reasoning, final, outcome, finish = "\n".join(steps), _paraphrase(gt_answer), "correct", "stop"
    if rng.random() >= p_err:
        return {"outcome": outcome, "reasoning": reasoning, "final": final, "finish": finish}

    names, weights = zip(*_MISTAKES)
    mistake = rng.choices(names, weights)[0]
    core = _core_numbers(gt_answer, question)
    flipped = _label_flip(category, question, gt_answer)
    if mistake == "label_convention" and flipped is None:
        mistake = "arithmetic_slip"
    if mistake in ("arithmetic_slip", "invented_value", "misread") and not core:
        mistake = "partial"

    if mistake == "label_convention":
        final = _paraphrase(flipped)
    elif mistake == "arithmetic_slip":
        old = core[-1].group(0)
        new = _shift(old)
        final = _paraphrase(_replace_last(gt_answer, old, new))
        reasoning = _replace_last(reasoning, old, new)          # the last result is now miscomputed
    elif mistake == "invented_value":
        premises = [m.group(0) for m in _NUM.finditer(reasoning) if "." in m.group(0) or len(m.group(0)) >= 2]
        if premises:
            v = premises[0]
            reasoning = re.sub(rf"(?<![\w:.,]){re.escape(v)}(?![\d:])", f"{float(v) + 17:g}", reasoning)
        old = core[-1].group(0)
        final = _paraphrase(_replace_last(gt_answer, old, _shift(_shift(old))))
    elif mistake == "misread":
        others = [m.group(0) for m in _NUM.finditer(reasoning)
                  if m.group(0) not in {c.group(0) for c in core} and not re.fullmatch(r"\d", m.group(0))]
        old = core[-1].group(0)
        final = _paraphrase(_replace_last(gt_answer, old, others[0] if others else _shift(old)))
    elif mistake == "partial":
        parts = re.split(r";|, (?=which|and|so|leaving|with|giving|meaning)", gt_answer)
        if len(parts) >= 2:
            final = _paraphrase(parts[0].strip().rstrip(",."))
        else:
            mistake = "correct"
    elif mistake == "right_answer_flawed_step":
        m = re.search(r"=\s*\$?(\d+(?:\.\d+)?)", reasoning)
        if m:
            reasoning = reasoning[:m.start(1)] + _shift(m.group(1)) + reasoning[m.end(1):]
        else:
            mistake = "correct"
    elif mistake == "truncated":
        reasoning = "\n".join(steps[: max(1, len(steps) // 2)]) + "\nStep"
        final, finish = "", "length"
    return {"outcome": mistake, "reasoning": reasoning, "final": final, "finish": finish}


_JUDGE_FOR = {
    # outcome: (answer_verdict, reasoning_verdict, error_type, covered_share, contradicted)
    "correct": ("correct", "sound", "none", 1.0, 0),
    "label_convention": ("correct", "sound", "none", 1.0, 0),
    "arithmetic_slip": ("incorrect", "flawed", "arithmetic", 0.75, 1),
    "invented_value": ("incorrect", "flawed", "wrong_value_lookup", 0.5, 1),
    "misread": ("incorrect", "flawed", "misread_question", 0.4, 1),
    "partial": ("partially_correct", "minor_issues", "incomplete_or_no_answer", 0.8, 0),
    "right_answer_flawed_step": ("correct", "flawed", "none", 0.75, 1),
}
_TIME_CATS = {"plan_verification", "dependency_impact", "environmental_evidence"}
_INTENT_CONFUSION = {
    "plan_verification": "dependency_impact", "dependency_impact": "plan_verification",
    "global_reasoning": "counterfactual_intervention", "counterfactual_intervention": "global_reasoning",
    "hidden_assumption": "environmental_evidence", "environmental_evidence": "hidden_assumption",
    "constraint_compliance": "plan_verification",
}


class MockBackend:
    name = "mock"

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def _answer(self, req: GenRequest) -> tuple:
        gt_r, gt_a = req.meta.get("gt_reasoning", ""), req.meta.get("gt_answer", "")
        mode = self.cfg.mock_mode
        if mode == "blank":
            return "Step 1: I am not sure.", "stop"
        if mode == "simulate":
            s = simulate(req.id, req.meta.get("question", ""), gt_r, gt_a)
            text = s["reasoning"] + (f"\nFinal answer: {s['final']}" if s["final"] else "")
            return text, s["finish"]
        if mode == "perturb" and _h(req.id) % 2 == 0:
            gt_r, gt_a = _perturb(gt_r, req.id), _perturb(gt_a, req.id)
        steps = re.split(r"\s*(?=Step \d+\s*:)", gt_r)
        steps = [s.strip() for s in steps if s.strip()]
        return "\n".join(steps) + f"\nFinal answer: {gt_a}", "stop"

    def _judge(self, req: GenRequest) -> tuple:
        gt, pred = req.meta.get("gt_answer", ""), req.meta.get("pred_answer", "")
        gt_r = req.meta.get("gt_reasoning", "")
        n = max(1, len(re.findall(r"Step \d+", gt_r)))
        if self.cfg.mock_mode == "simulate":
            outcome = simulate(req.id, req.meta.get("question", ""), gt_r, gt)["outcome"]
            ans, rsn, err, share, contra = _JUDGE_FOR.get(outcome, _JUDGE_FOR["correct"])
            category = req.id.split(":")[2]
            if err == "arithmetic" and category in _TIME_CATS:
                err = "time_calculation"
            rng = random.Random(_h("judge:" + req.id))
            if rng.random() < 0.06:          # deliberate judge mistakes
                ans = {"correct": "partially_correct", "partially_correct": "correct",
                       "incorrect": "partially_correct"}[ans]
            label = "convention_difference" if outcome == "label_convention" else (
                "match" if re.match(r"\W*(feasible|infeasible|under|compliant|non)", gt, re.I) else "not_applicable")
            verdict = {
                "analysis": f"simulated judge: {outcome.replace('_', ' ')}",
                "key_facts_total": 2, "key_facts_correct": {"correct": 2, "partially_correct": 1}.get(ans, 0),
                "label_match": label, "answer_verdict": ans,
                "gt_steps_total": n, "gt_steps_covered": int(round(n * share)),
                "gt_steps_contradicted": min(contra, n - int(round(n * share))),
                "reasoning_verdict": rsn, "error_type": err if ans != "correct" else "none",
            }
        else:
            correct = gt.strip() == pred.strip()
            verdict = {
                "analysis": "mock judgment",
                "key_facts_total": 2, "key_facts_correct": 2 if correct else 0,
                "label_match": "not_applicable",
                "answer_verdict": "correct" if correct else "incorrect",
                "gt_steps_total": n, "gt_steps_covered": n if correct else n // 2,
                "gt_steps_contradicted": 0 if correct else 1,
                "reasoning_verdict": "sound" if correct else "flawed",
                "error_type": "none" if correct else "arithmetic",
            }
        if req.json_schema and "reference_suspect" in req.json_schema.get("properties", {}):
            verdict["reference_suspect"] = False
        return json.dumps(verdict), "stop"

    def _intent(self, req: GenRequest) -> tuple:
        true = req.meta.get("category", CATEGORIES[0])
        if _h(req.id) % 5 == 0:
            true = _INTENT_CONFUSION.get(true, true)
        return f"Category: {true}", "stop"

    def generate(self, requests: list) -> list:
        out = []
        for req in requests:
            stage = req.meta.get("stage", "answer")
            text, finish = {"answer": self._answer, "judge": self._judge, "intent": self._intent}[stage](req)
            out.append(GenResult(id=req.id, text=text, prompt_tokens=len(str(req.messages)) // 4,
                                 completion_tokens=len(text) // 4, finish_reason=finish))
        return out

    def close(self) -> None:
        pass
