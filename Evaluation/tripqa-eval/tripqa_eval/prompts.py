"""Prompts for the three model calls: answering, judging and the intent probe.

Design choices
- Answer prompt: the itinerary context comes first and the question last, so all
  ~70 questions about one itinerary share an identical prefix. vLLM's prefix
  cache then reads the long context once per itinerary instead of once per question.
- No dataset examples appear in the answer prompt; few-shot examples would leak
  the ground-truth style into a zero-shot baseline.
- The output contract ("Step N:" lines, one "Final answer:" line) is light and
  does not reveal which quantities the scorer checks.
- The judge sees the reference solution, not the itinerary (unless
  include_context is on). It grades agreement with the reference; GT errors are
  handled separately by the interns' corrections file.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from .config import CATEGORIES

# ---------------------------------------------------------------- context

def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "not specified"
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(v) for v in value)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {_fmt(v)}" for k, v in value.items())
    return str(value).strip()


def render_plan(plan: Any) -> str:
    """One block per day. point_of_interest_list is split into one timed entry per line."""
    if not (isinstance(plan, list) and all(isinstance(d, dict) for d in plan)):
        return json.dumps(plan, ensure_ascii=False, indent=2) if not isinstance(plan, str) else plan
    blocks = []
    for i, day in enumerate(plan, start=1):
        lines = [f"### Day {day.get('days', i)}"]
        for key, value in day.items():
            if key == "days":
                continue
            if key == "point_of_interest_list" and isinstance(value, str):
                lines.append(f"{key}:")
                lines.extend(f"  - {e.strip().rstrip('.')}" for e in value.split(";") if e.strip())
            else:
                lines.append(f"{key}: {value}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_reference(ref: Any) -> str:
    """One section per {Description, Content} block; tables are kept verbatim."""
    if not (isinstance(ref, list) and all(isinstance(b, dict) for b in ref)):
        return json.dumps(ref, ensure_ascii=False, indent=2) if not isinstance(ref, str) else ref
    return "\n\n".join(
        f"### {b.get('Description', '(untitled)')}\n{str(b.get('Content', '')).strip()}" for b in ref)


def render_context(trip: dict, plan: Any, ref: Any) -> str:
    params = [
        ("Origin", trip.get("org")),
        ("Destination", trip.get("dest")),
        ("Trip length (days)", trip.get("days")),
        ("Cities visited", trip.get("visiting_city_number")),
        ("Dates", trip.get("date")),
        ("Number of travellers", trip.get("people_number")),
        ("Budget (USD)", trip.get("budget")),
        ("Traveller constraints", trip.get("local_constraint")),
    ]
    param_text = "\n".join(f"{k}: {_fmt(v)}" for k, v in params)
    return (
        f"## Traveller request\n{_fmt(trip.get('query'))}\n\n"
        f"## Trip parameters\n{param_text}\n\n"
        f"## Itinerary plan\n{render_plan(plan)}\n\n"
        f"## Reference information\n{render_reference(ref)}"
    )


# ---------------------------------------------------------------- answer prompt

ANSWER_SYSTEM = """You are a careful analyst answering questions about a travel itinerary.

Rules:
- Use only the itinerary plan, the reference information, the trip parameters, and any facts or hypothetical conditions stated in the question. Do not use outside knowledge.
- Show your reasoning as numbered steps. Start each step on a new line with "Step N:".
- In the steps, state every value you take from the data and every calculation you perform, together with its result.
- If the question is ambiguous or the data seem inconsistent, state the reading you use in one step and continue. Do not deliberate at length.
- End with a single line that starts with "Final answer:" followed by one complete sentence that answers the question and states the deciding values with their units (amounts, times, durations, distances, speeds). A bare "Yes" or "No" is not enough.
- If the data and the question together do not contain what is needed, say so in the final answer."""


def answer_messages(context: str, question: str) -> list:
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"{context}\n\n## Question\n{question}"},
    ]


# ---------------------------------------------------------------- intent probe

CATEGORY_DEFINITIONS = {
    "global_reasoning": "totals, averages, counts or ratios across a day or the whole trip",
    "plan_verification": "whether one stop can be reached in time from the previous one, and the time buffer",
    "dependency_impact": "how a delay at one stop affects the next stops",
    "constraint_compliance": "whether a stop meets a requirement such as cuisine, house rule, cost or room type",
    "environmental_evidence": "how much of a visit or transit segment overlaps a weather event",
    "counterfactual_intervention": "what changes if a stop is replaced, skipped or reordered",
    "hidden_assumption": "information the plan relies on but never states, such as travel mode or speed",
}

INTENT_SYSTEM = (
    "You classify questions about a travel itinerary by what they ask the reader to work out.\n\n"
    "Categories:\n"
    + "\n".join(f"- {k}: {v}" for k, v in CATEGORY_DEFINITIONS.items())
    + "\n\nReply with exactly one line: \"Category: <name>\", using one of the names above. "
      "Do not answer the question."
)


def intent_messages(question: str) -> list:
    return [
        {"role": "system", "content": INTENT_SYSTEM},
        {"role": "user", "content": f"Question: {question}"},
    ]


# ---------------------------------------------------------------- judge

ERROR_TYPES = (
    "none", "arithmetic", "time_calculation", "wrong_value_lookup", "unit_or_conversion",
    "misread_question", "constraint_logic", "unsupported_assumption",
    "incomplete_or_no_answer", "other",
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "key_facts_total": {"type": "integer"},
        "key_facts_correct": {"type": "integer"},
        "label_match": {"type": "string",
                        "enum": ["match", "convention_difference", "mismatch", "not_applicable"]},
        "answer_verdict": {"type": "string",
                           "enum": ["correct", "partially_correct", "incorrect"]},
        "gt_steps_total": {"type": "integer"},
        "gt_steps_covered": {"type": "integer"},
        "gt_steps_contradicted": {"type": "integer"},
        "reasoning_verdict": {"type": "string", "enum": ["sound", "minor_issues", "flawed"]},
        "error_type": {"type": "string", "enum": list(ERROR_TYPES)},
    },
    "required": ["analysis", "key_facts_total", "key_facts_correct", "label_match",
                 "answer_verdict", "gt_steps_total", "gt_steps_covered",
                 "gt_steps_contradicted", "reasoning_verdict", "error_type"],
    "additionalProperties": False,
}

JUDGE_SCHEMA_WITH_CONTEXT = json.loads(json.dumps(JUDGE_SCHEMA))
JUDGE_SCHEMA_WITH_CONTEXT["properties"]["reference_suspect"] = {"type": "boolean"}
JUDGE_SCHEMA_WITH_CONTEXT["required"].append("reference_suspect")

JUDGE_SYSTEM = """You grade a model's answer to a question about a travel itinerary. You are given the question, a reference solution written by an annotator (reasoning steps and answer), and the model's reasoning and final answer.

Grade by meaning, never by wording. "2h10m", "2 hours 10 minutes" and "130 minutes" are the same value. A value rounded to the reference's precision or one decimal coarser counts as correct (16.5% for 16.53%). A different value for the same quantity is wrong, however similar the sentence looks.

1. Key facts. List, in your head, the facts in the reference answer that answer the question: numbers with units, clock times, names of places or flights, and verdict labels (Feasible, Infeasible, Under-determined, Compliant, Non-compliant). Ignore facts that only repeat the question. Count them (key_facts_total) and count how many the model's final answer states correctly (key_facts_correct).

2. Labels. label_match is "not_applicable" when the reference has no verdict label. The reference set applies some conventions inconsistently; when the model takes the other side of one of these, use "convention_difference", not "mismatch":
   - plan_verification: a positive time gap with no stated travel time may be labelled Feasible or Under-determined.
   - plan_verification: a gap of exactly zero may be labelled Feasible, Infeasible or Under-determined.
   - constraint_compliance: when a stay's house rules do not mention the rule asked about, Compliant and Under-determined are both accepted.
   - dependency_impact: a buffer change may be stated as the reduction ("reduced by 20 minutes") or as the remaining buffer ("reduced to 10 minutes"). If the model's number is the other form of the same change, judged from the reference reasoning, that is a convention_difference and the fact counts as correct.
   - dependency_impact: when the delay is fully absorbed by the next buffer, the reference may say "no downstream event is delayed" or "X is affected first, with its buffer reduced to Y". If the model takes the other form and its claims agree with the reference reasoning (nothing starts late), that is a convention_difference; any buffer value the model states must still be right.

3. answer_verdict: "correct" if every key fact is right (convention differences allowed); "partially_correct" if some key facts are right and none of the others is contradicted by a confident wrong value, or the label is right but a number is wrong; "incorrect" otherwise, including a missing final answer.

4. Reasoning. Split the reference reasoning into its steps (gt_steps_total). For each step decide whether the model's reasoning covers it (same value or an equivalent route; count in gt_steps_covered) or contradicts it (uses a different value for the same quantity or a different calculation result; count in gt_steps_contradicted). A step can be neither (missing).
   reasoning_verdict: "sound" if the model's steps use correct values and correct calculations and lead to its answer; "minor_issues" if there is a small slip that does not change the answer, or a non-essential step is missing; "flawed" if a wrong value, wrong calculation, wrong logic or an unsupported assumption affects the answer.

5. error_type: the main cause when the answer is not correct, else "none".
   arithmetic = wrong sum, difference, product, ratio or percentage; time_calculation = wrong clock or duration arithmetic; wrong_value_lookup = a price, time, distance or name that differs from the data; unit_or_conversion = wrong unit, per-person vs total, hours vs minutes; misread_question = answered a different question or the wrong item; constraint_logic = wrong reading of a rule or requirement; unsupported_assumption = relied on a fact not in the data; incomplete_or_no_answer = missing or partial final answer; other.

Write "analysis" first: at most 60 words naming the key facts and what the model got right or wrong. Then fill the other fields. Reply with one JSON object and nothing else."""

JUDGE_CONTEXT_ADDENDUM = """

You are also given the itinerary data. Set "reference_suspect" to true only when the itinerary data shows that the reference answer is wrong and the model's answer is right. Grade the other fields against the reference as usual."""


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-tail:]}"


def judge_messages(*, category: str, question: str, gt_reasoning: str, gt_answer: str,
                   model_reasoning: str, model_final: str, max_reasoning_chars: int,
                   context: Optional[str] = None) -> list:
    system = JUDGE_SYSTEM + (JUDGE_CONTEXT_ADDENDUM if context else "")
    parts = []
    if context:
        parts.append(f"# Itinerary data\n{context}")
    parts.append(
        f"# Question category\n{category}\n\n"
        f"# Question\n{question}\n\n"
        f"# Reference reasoning\n{gt_reasoning}\n\n"
        f"# Reference answer\n{gt_answer}\n\n"
        f"# Model reasoning\n{_clip(model_reasoning, max_reasoning_chars) or '(none)'}\n\n"
        f"# Model final answer\n{model_final or '(none)'}"
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(parts)}]


def estimate_tokens(text: str) -> int:
    """Rough upper bound used only when no tokenizer is available: digits count 1 each, else 4 chars/token."""
    digits = sum(c.isdigit() for c in text)
    return digits + (len(text) - digits) // 4 + 1


def messages_text(messages: list) -> str:
    return "\n".join(m["content"] for m in messages)


assert set(CATEGORY_DEFINITIONS) == set(CATEGORIES)
