"""Unit tests for the deterministic parts. Run: python -m pytest -q tests/"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tripqa_eval.facts import check_answer, extract_numeric                       # noqa: E402
from tripqa_eval.parsing import parse_answer, parse_intent, parse_judge             # noqa: E402
from tripqa_eval.reasoning import NumberIndex, check_reasoning                      # noqa: E402
from tripqa_eval.scoring import cluster_bootstrap                                   # noqa: E402
from tripqa_eval.stages import _kappa                                               # noqa: E402

ENTS = ("Baltimore Museum of Art", "Thames Street Oyster House", "The Capital Grille")


def chk(cat, q, gt, pred):
    return check_answer(category=cat, question=q, gt_answer=gt, pred_answer=pred, entities=ENTS)


# ---------------------------------------------------------------- facts

@pytest.mark.parametrize("gt,pred", [
    ("Feasible, with a 2-hour 10-minute buffer.", "Feasible: the buffer is 130 minutes."),
    ("Feasible, with a 2-hour 10-minute buffer.", "feasible, 2h10m to spare"),
    ("The combined meal cost is $248, which is 16.53% of the budget.", "248 USD in total, about 16.5% of the budget"),
    ("Required speed is 35759.14 m/h; feasibility is not established.", "About 35.76 km/h is needed."),
    ("Distance is 2638.55m; mode is not specified.", "2.64 km, and no mode is given"),
])
def test_equivalent_forms_match(gt, pred):
    assert chk("plan_verification" if "Feasible" in gt else "global_reasoning", "", gt, pred).verdict_strict == "match"


@pytest.mark.parametrize("gt,pred", [
    ("Lunch cost increases by $24.", "Lunch cost increases by $42."),
    ("Feasible, with a 30-minute buffer.", "Infeasible, the gap is 20 minutes."),
    ("The combined meal cost is 16.53% of the budget.", "It is 15.53% of the budget."),
])
def test_different_values_do_not_match(gt, pred):
    v = chk("counterfactual_intervention" if "$" in gt else "plan_verification", "", gt, pred).verdict_strict
    assert v == "mismatch"


def test_rounding_rule():
    assert chk("global_reasoning", "", "It is 30.6% of the cap.", "about 31%").verdict_strict == "match"
    assert chk("global_reasoning", "", "It is 30.6% of the cap.", "about 30%").verdict_strict == "mismatch"
    # integer hours get no rounding allowance: 2h10m is not "2 hours"
    assert chk("plan_verification", "", "Feasible, 2h10m buffer.", "Feasible, 2 hours buffer").verdict_strict == "partial"


def test_off_by_one_minute_is_wrong():
    # regression: a tolerance of +-1 minute once matched these
    assert chk("dependency_impact", "", "Taste of Texas starts 10 minutes late.",
               "Taste of Texas starts 11 minutes late.").verdict_strict == "mismatch"
    assert chk("environmental_evidence", "", "Exposed for 10 minutes.", "Exposed for 11 minutes.").verdict_strict == "mismatch"
    assert chk("environmental_evidence", "", "Exposed for 5.92 hours.", "Exposed for 355 minutes.").verdict_strict == "match"


def test_echo_facts_are_not_core():
    c = chk("constraint_compliance", "Does it cost under $60?", "Non-compliant. It costs $65, exceeding $60.",
            "Non-compliant, $65")
    assert [f.raw for f in c.echo_facts] == ["$60"]
    assert c.verdict_strict == "match"


def test_entities():
    q = "If Thames Street Oyster House on Day 1 ends 30 minutes late, which next event is affected first?"
    gt = "Baltimore Museum of Art is affected first, with immediate lateness."
    assert chk("dependency_impact", q, gt, "The Baltimore Museum of Art visit.").verdict_strict == "match"
    assert chk("dependency_impact", q, gt, "The Capital Grille dinner.").verdict_strict == "mismatch"


def test_lenient_labels():
    q = "On Day 2, can travelers leave X at 17:30 and reach Y by 18:00?"
    c = chk("plan_verification", q, "Under-determined: 30 minute gap but no travel time.",
            "Feasible, with a 30-minute buffer.")
    assert c.verdict_strict == "partial" and c.verdict_lenient == "match"
    c = chk("constraint_compliance", "Does the stay comply with a 'No pets' rule?",
            "Under-determined; house rules do not mention pets.", "Compliant: pets are not prohibited.")
    assert c.verdict_lenient == "match"


def test_bare_m_by_category():
    assert extract_numeric("buffer reduced by 30m", "dependency_impact")[0].kind == "duration"
    assert extract_numeric("total is 231.15m", "global_reasoning")[0].kind == "distance"


# ---------------------------------------------------------------- parsing

def test_parse_answer_variants():
    p = parse_answer("<think>long thought</think>\n**Step 1:** a = 2\n**Step 2:** b\n\n**Final Answer:** $24 increase\nNote: x")
    assert p.thinking == "long thought" and len(p.steps) == 2 and p.final == "$24 increase"
    p = parse_answer("Step 1: something\nI think it is 3")
    assert "final_missing" in p.flags and p.final == ""
    p = parse_answer("<think>never closed")
    assert "thinking_unterminated" in p.flags
    p = parse_answer("Final answer:\nFeasible, 30 minutes.")
    assert p.final == "Feasible, 30 minutes."


def test_parse_judge():
    good = ('```json\n{"analysis":"x","key_facts_total":2,"key_facts_correct":3,"label_match":"match",'
            '"answer_verdict":"Correct","gt_steps_total":3,"gt_steps_covered":2,"gt_steps_contradicted":5,'
            '"reasoning_verdict":"sound","error_type":"none"}\n```')
    v, err = parse_judge(good)
    assert err is None and v["key_facts_correct"] == 2 and v["gt_steps_contradicted"] == 1
    assert parse_judge('{"analysis": "x"}')[0] is None


def test_parse_intent():
    assert parse_intent("Category: plan_verification") == "plan_verification"
    assert parse_intent("**Category:** Hidden assumption") == "hidden_assumption"
    assert parse_intent("no idea") is None


# ---------------------------------------------------------------- reasoning

def test_arithmetic_checks():
    idx = NumberIndex("costs 40.0 64.0 1500")
    rc = check_reasoning("Step 1: Total = 40 + 64 + 40 = $144. Step 2: $144 / $1500 = 9.6%.", "", idx)
    assert rc.equations == 2 and not rc.arithmetic_errors
    rc = check_reasoning("Step 1: 40 + 64 = 114.", "", idx)
    assert len(rc.arithmetic_errors) == 1
    rc = check_reasoning("Step 1: $248 / $1500 = 17.53%.", "", idx)        # true value 16.53%
    assert len(rc.arithmetic_errors) == 1
    rc = check_reasoning("Step 1: 69.52 / 0.0333 = 2087.69 m.", "", NumberIndex("69.52"))  # rounded operand
    assert not rc.arithmetic_errors
    rc = check_reasoning("Gap = 13:00 - 10:50 = 2h10m.", "", idx)
    assert rc.equations == 1 and not rc.arithmetic_errors
    # a long chain without '=' must not hang (regression: catastrophic backtracking)
    rc = check_reasoning("Day 1: " + " + ".join(["295.08"] * 40) + ". Done.", "", idx)
    assert rc.equations == 0


def test_grounding():
    idx = NumberIndex("Thames Street $40.0 ; Grille $64.0")
    rc = check_reasoning("Step 1: 40 + 64 = 104. Step 2: 104 + 77 = 181.", "", idx)
    assert rc.operands == 4 and rc.grounded == 3 and rc.ungrounded == ["77"]


# ---------------------------------------------------------------- statistics

def test_kappa():
    pairs = [("a", "a"), ("b", "b"), ("a", "b"), ("b", "b")]
    assert _kappa(pairs, ["a", "b"]) == pytest.approx(0.5)


def test_cluster_bootstrap_widens_with_correlation():
    rows_ind = [{"split": "s", "context_id": str(i), "v": i % 2} for i in range(200)]
    rows_clu = [{"split": "s", "context_id": str(i // 50), "v": (i // 50) % 2} for i in range(200)]
    a = cluster_bootstrap(rows_ind, lambda r: r["v"], 500, 0.95, 1)
    b = cluster_bootstrap(rows_clu, lambda r: r["v"], 500, 0.95, 1)
    assert a["mean"] == b["mean"] == 0.5
    assert (b["hi"] - b["lo"]) > 2 * (a["hi"] - a["lo"])


def test_nothing_happens_labels():
    gt = "No exposure; arrival at Belmont Mansion is before rain starts."
    pred = "The segment is not exposed to the rain because the transit (14:00 to 14:30) ends before 14:40."
    assert chk("environmental_evidence", "", gt, pred).verdict_strict == "match"
    assert chk("environmental_evidence", "", gt, "The visit is exposed for 20 minutes.").verdict_strict != "match"
    gt = "No downstream event is late; Statue of Liberty retains a 1h45m buffer."
    assert chk("dependency_impact", "", gt, "No downstream event is delayed; 1 hour 45 minutes of buffer remain.").verdict_strict == "match"
    assert chk("dependency_impact", "", gt, "Dinner is affected first, delayed by 10 minutes.").verdict_strict != "match"
    # a place whose name starts with "No" is not a "no delay" answer
    from tripqa_eval.facts import extract_label
    assert extract_label("No Mas! Cantina is affected first, start delayed by 10 minutes.", "dependency_impact", True) is None
