"""Per-item scores, aggregation with itinerary-level bootstrap CIs, and the report.

How an answer gets its score (1 = correct, 0.5 = partially correct, 0 = wrong):
  1. No final answer                       -> 0
  2. Deterministic check says "match"      -> 1   (every core GT fact found, see facts.py)
  3. Judge verdict available               -> judge's verdict
  4. No judge: deterministic partial / mismatch -> 0.5 / 0; undetermined -> unscored

"strict" grades against the GT label as written; "lenient" accepts the label
conventions the dataset applies inconsistently (see the annotation guidelines).
The headline accuracy counts only fully correct answers (score == 1).

Why a cluster bootstrap: the ~70 questions about one itinerary share one
context, so their errors are correlated. Resampling whole itineraries (within
each split) gives honest confidence intervals; resampling single questions
would make them look several times narrower than they are.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import CATEGORIES, Config
from .data import load_all
from .facts import check_answer
from .parsing import parse_answer
from .reasoning import NumberIndex, check_reasoning
from .runner import latest_by_id, stage_files
from .stages import gt_hash, judge_stem

log = logging.getLogger(__name__)

_VERDICT_SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


# ---------------------------------------------------------------- per item

def score_items(cfg: Config, subset: Optional[str] = None, exclude: Optional[str] = None) -> list:
    if cfg.scoring.answer_rule not in ("fact_first", "judge_first"):
        raise SystemExit(f"scoring.answer_rule must be fact_first or judge_first, got {cfg.scoring.answer_rule!r}")
    itins = load_all(cfg, subset, exclude)
    run_dir = cfg.run_dir
    gens = latest_by_id(stage_files(run_dir, "generations"))
    judg = latest_by_id(stage_files(run_dir, judge_stem(cfg)))
    intent = latest_by_id(stage_files(run_dir, "intent"))
    rows = []
    for itin in itins:
        index = NumberIndex(itin.context)
        for item in itin.items:
            rows.append(_score_one(itin, item, index, gens.get(item.item_id),
                                   judg.get(item.item_id), intent.get(item.item_id),
                                   cfg.scoring.answer_rule, have_judge=bool(judg)))
    return rows


def _score_one(itin, item, index, gen: Optional[dict], jrec: Optional[dict], irec: Optional[dict],
               rule: str = "fact_first", have_judge: bool = True) -> dict:
    row = {"id": item.item_id, "split": item.split, "row": item.row, "category": item.category,
           "q_index": item.q_index, "context_id": item.context_id, "gt_overridden": item.gt_overridden,
           "question": item.question, "gt_answer": item.gt_answer}
    if irec and not irec.get("error"):
        row["intent_pred"] = irec.get("predicted")
        row["intent_correct"] = irec.get("predicted") == item.category
    if gen is None:
        row["status"] = "no_generation"
        return row
    if gen.get("error"):
        row["status"] = "generation_error"
        row["error"] = str(gen["error"])[:200]
        row["error_kind"] = str(gen["error"]).split(":", 1)[0]
        return row

    p = parse_answer(gen.get("text", ""), gen.get("reasoning"))
    row.update(status="scored", final_answer=p.final, n_steps=len(p.steps), flags=",".join(p.flags),
               finish_reason=gen.get("finish_reason"), truncated=gen.get("finish_reason") == "length",
               final_missing="final_missing" in p.flags,
               prompt_tokens=gen.get("prompt_tokens"), completion_tokens=gen.get("completion_tokens"))

    ac = check_answer(category=item.category, question=item.question, gt_answer=item.gt_answer,
                      pred_answer=p.final, entities=itin.entities)
    row.update(ac.summary())
    rc = check_reasoning(p.reasoning, item.question, index)
    row.update(rc.summary())

    verdict = (jrec or {}).get("verdict") if jrec and not jrec.get("error") else None
    if verdict and jrec.get("gt_hash") not in (None, gt_hash(item)):
        verdict = None                 # judged against an older GT; re-run `judge` to refresh
        row["judge_stale"] = True
    if verdict:
        row.update({f"j_{k}": v for k, v in verdict.items() if k != "analysis"})
        row["j_analysis"] = verdict.get("analysis", "")

    # ---- answer scores
    if not p.final:
        strict = lenient = 0.0
        source = "no_final_answer"
    else:
        strict = lenient = None
        source = "none"
        if verdict:
            lenient = _VERDICT_SCORE[verdict["answer_verdict"]]
            strict = lenient
            if verdict["label_match"] == "convention_difference" and strict == 1.0:
                strict = 0.5                     # right by convention, not by the GT label as written
            source = "judge"
        if rule == "fact_first" or verdict is None:
            if ac.verdict_strict == "match":
                strict, source = 1.0, "deterministic"
            if ac.verdict_lenient == "match":
                lenient = 1.0
        if verdict is None and source == "none":
            # no judge for this item: fall back to the deterministic verdict
            m = {"partial": 0.5, "mismatch": 0.0}
            strict = m.get(ac.verdict_strict)
            lenient = 1.0 if ac.verdict_lenient == "match" else m.get(ac.verdict_lenient)
            source = "deterministic" if strict is not None else "unscored"
    row.update(answer_strict=strict, answer_lenient=lenient, answer_source=source)

    # ---- reasoning / process
    if verdict and verdict["gt_steps_total"] > 0:
        row["step_coverage"] = verdict["gt_steps_covered"] / verdict["gt_steps_total"]
        row["step_contradiction"] = verdict["gt_steps_contradicted"] / verdict["gt_steps_total"]
    if verdict:
        row["reasoning_sound"] = verdict["reasoning_verdict"] == "sound" and rc.summary()["arith_errors"] == 0
    elif not p.final and have_judge:
        # before any judge run, leave reasoning unrated instead of reporting a misleading 0%
        row["reasoning_sound"] = False
    if rc.equations:
        row["arith_error_item"] = bool(rc.arithmetic_errors)
    if rc.operands:
        row["grounding"] = rc.grounded / rc.operands
    if "reasoning_sound" in row and lenient is not None:
        right = lenient == 1.0
        sound = row["reasoning_sound"]
        row["quadrant"] = {(True, True): "right_answer_sound_reasoning",
                           (True, False): "right_answer_flawed_reasoning",
                           (False, True): "wrong_answer_sound_reasoning",
                           (False, False): "wrong_answer_flawed_reasoning"}[(right, sound)]
    return row


# ---------------------------------------------------------------- aggregation

def cluster_bootstrap(rows: list, getter: Callable, B: int, ci: float, seed: int) -> dict:
    """Mean of getter(row) over rows where it is not None, with a CI from resampling itineraries
    within each split (stratified by split)."""
    groups = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for r in rows:
        v = getter(r)
        if v is None:
            continue
        g = groups[r["split"]][r["context_id"]]
        g[0] += float(v)
        g[1] += 1
    total_sum = sum(s for sp in groups.values() for s, _ in sp.values())
    total_n = sum(n for sp in groups.values() for _, n in sp.values())
    if total_n == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    num = np.zeros(B)
    den = np.zeros(B)
    for sp in groups.values():
        arr = np.array(list(sp.values()), dtype=float)
        idx = rng.integers(0, len(arr), size=(B, len(arr)))
        num += arr[idx, 0].sum(axis=1)
        den += arr[idx, 1].sum(axis=1)
    boot = num / np.maximum(den, 1)
    a = (1 - ci) / 2
    return {"mean": total_sum / total_n, "lo": float(np.quantile(boot, a)),
            "hi": float(np.quantile(boot, 1 - a)), "n": total_n}


def _rate(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return (sum(map(float, vals)) / len(vals)) if vals else None


METRICS = {
    # name: (getter, bootstrap?)
    "answer_acc_strict": (lambda r: None if r.get("answer_strict") is None else float(r["answer_strict"] == 1.0), True),
    "answer_acc_lenient": (lambda r: None if r.get("answer_lenient") is None else float(r["answer_lenient"] == 1.0), True),
    "answer_partial_credit": (lambda r: r.get("answer_lenient"), True),
    "step_coverage": (lambda r: r.get("step_coverage"), True),
    "reasoning_sound_rate": (lambda r: None if r.get("reasoning_sound") is None else float(r["reasoning_sound"]), True),
    "step_contradiction": (lambda r: r.get("step_contradiction"), False),
    "arith_error_rate": (lambda r: None if r.get("arith_error_item") is None else float(r["arith_error_item"]), False),
    "operand_grounding": (lambda r: r.get("grounding"), False),
    "final_missing_rate": (lambda r: None if r.get("status") != "scored" else float(bool(r.get("final_missing"))), False),
    "truncated_rate": (lambda r: None if r.get("status") != "scored" else float(bool(r.get("truncated"))), False),
    "det_decisive_rate": (lambda r: None if r.get("status") != "scored" else float(r.get("det_verdict_strict") in ("match", "mismatch")), False),
    "intent_accuracy": (lambda r: None if r.get("intent_correct") is None else float(r["intent_correct"]), True),
}


def aggregate(rows: list, cfg: Config) -> dict:
    sc = cfg.scoring
    out = {}

    def block(sel: list) -> dict:
        b = {"items": len(sel), "scored": sum(r.get("status") == "scored" for r in sel)}
        b["coverage"] = b["scored"] / b["items"] if b["items"] else None
        for name, (getter, boot) in METRICS.items():
            if boot:
                b[name] = cluster_bootstrap(sel, getter, sc.bootstrap_samples, sc.ci, sc.seed)
            else:
                vals = [getter(r) for r in sel]
                vals = [v for v in vals if v is not None]
                b[name] = {"mean": (sum(vals) / len(vals)) if vals else None, "n": len(vals)}
        q = Counter(r["quadrant"] for r in sel if r.get("quadrant"))
        nq = sum(q.values())
        b["quadrants"] = {k: v / nq for k, v in q.items()} if nq else {}
        b["answer_source"] = dict(Counter(r.get("answer_source") for r in sel if r.get("status") == "scored"))
        wrong = [r for r in sel if r.get("answer_lenient") is not None and r["answer_lenient"] < 1.0 and r.get("j_error_type")]
        et = Counter(r["j_error_type"] for r in wrong)
        b["error_types"] = {k: v / len(wrong) for k, v in et.most_common()} if wrong else {}
        return b

    splits = sorted({r["split"] for r in rows})
    out["overall"] = block(rows)
    out["by_split"] = {s: block([r for r in rows if r["split"] == s]) for s in splits}
    out["by_category"] = {c: block([r for r in rows if r["category"] == c]) for c in CATEGORIES
                          if any(r["category"] == c for r in rows)}
    out["by_split_category"] = {
        f"{s}|{c}": block([r for r in rows if r["split"] == s and r["category"] == c])
        for s in splits for c in CATEGORIES if any(r["split"] == s and r["category"] == c for r in rows)}
    out["health"] = health(rows)
    out["intent"] = intent_metrics(rows)
    return out


def health(rows: list) -> dict:
    scored = [r for r in rows if r.get("status") == "scored"]
    h = {"items": len(rows), "status": dict(Counter(r.get("status") for r in rows)),
         "generation_errors": dict(Counter(r.get("error_kind") for r in rows if r.get("status") == "generation_error"))}
    both = [r for r in scored if r.get("j_answer_verdict") and r.get("det_verdict_strict") in ("match", "mismatch")]
    dm = [r for r in both if r["det_verdict_strict"] == "match"]
    dx = [r for r in both if r["det_verdict_strict"] == "mismatch"]
    h["judge_agrees_on_det_match"] = (sum(r["j_answer_verdict"] == "correct" for r in dm) / len(dm)) if dm else None
    h["judge_agrees_on_det_mismatch"] = (sum(r["j_answer_verdict"] != "correct" for r in dx) / len(dx)) if dx else None
    h["n_det_match_with_judge"] = len(dm)
    h["n_det_mismatch_with_judge"] = len(dx)
    h["judged"] = sum(1 for r in scored if r.get("j_answer_verdict"))
    h["reference_suspect"] = sum(1 for r in scored if r.get("j_reference_suspect"))
    return h


def intent_metrics(rows: list) -> dict:
    lab = [r for r in rows if r.get("intent_correct") is not None]
    if not lab:
        return {}
    conf = Counter((r["category"], r.get("intent_pred") or "unparsed") for r in lab)
    per_class = {}
    for c in CATEGORIES:
        tp = conf[(c, c)]
        fp = sum(n for (t, p), n in conf.items() if p == c and t != c)
        fn = sum(n for (t, p), n in conf.items() if t == c and p != c)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    macro = sum(v["f1"] for v in per_class.values()) / len(per_class) if per_class else None
    return {"n": len(lab), "accuracy": sum(r["intent_correct"] for r in lab) / len(lab),
            "macro_f1": macro, "per_class": per_class,
            "confusion": {f"{t} -> {p}": n for (t, p), n in sorted(conf.items())}}


# ---------------------------------------------------------------- writing

ITEM_COLUMNS = ["id", "split", "row", "category", "q_index", "status", "answer_source",
                "answer_strict", "answer_lenient", "det_verdict_strict", "det_verdict_lenient",
                "j_answer_verdict", "j_label_match", "j_reasoning_verdict", "j_error_type",
                "step_coverage", "reasoning_sound", "quadrant", "arith_errors", "arith_error_detail",
                "grounding", "ungrounded_detail", "gt_label", "pred_label", "question", "gt_answer",
                "final_answer", "det_detail", "j_analysis", "flags", "finish_reason",
                "prompt_tokens", "completion_tokens", "intent_pred", "error"]


def _pct(x: Optional[float], digits: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}"


def _ci(m: dict) -> str:
    if not m or m.get("mean") is None:
        return "–"
    if m.get("lo") is None:
        return _pct(m["mean"])
    return f"{_pct(m['mean'])} [{_pct(m['lo'])}, {_pct(m['hi'])}]"


def write_report(rows: list, agg: dict, cfg: Config, out_dir: Path, title_note: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "items.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ITEM_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    # flat table for spreadsheets
    flat_cols = ["split", "category", "items", "coverage", "answer_acc_strict", "answer_acc_strict_lo",
                 "answer_acc_strict_hi", "answer_acc_lenient", "answer_acc_lenient_lo", "answer_acc_lenient_hi",
                 "answer_partial_credit", "step_coverage", "reasoning_sound_rate", "arith_error_rate",
                 "operand_grounding", "final_missing_rate", "truncated_rate", "det_decisive_rate", "intent_accuracy"]
    with open(out_dir / "by_split_category.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(flat_cols)
        entries = [(s, "ALL", b) for s, b in agg["by_split"].items()] + \
                  [(k.split("|")[0], k.split("|")[1], b) for k, b in agg["by_split_category"].items()] + \
                  [("ALL", "ALL", agg["overall"])]
        for s, c, b in entries:
            line = [s, c, b["items"], b["coverage"]]
            for name in flat_cols[4:]:
                if name.endswith("_lo") or name.endswith("_hi"):
                    base, side = name.rsplit("_", 1)
                    line.append(b[base].get(side))
                else:
                    line.append(b[name].get("mean"))
            w.writerow(line)

    # det-vs-judge disagreements, for a human look
    with open(out_dir / "review_det_vs_judge.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "category", "det_verdict_strict", "j_answer_verdict",
                                          "question", "gt_answer", "final_answer", "det_detail", "j_analysis"],
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            d, j = r.get("det_verdict_strict"), r.get("j_answer_verdict")
            if j and ((d == "match" and j != "correct") or (d == "mismatch" and j == "correct")):
                w.writerow(r)

    (out_dir / "report.md").write_text(render_markdown(agg, cfg, title_note), encoding="utf-8")


def render_markdown(agg: dict, cfg: Config, note: str = "") -> str:
    L = []
    if cfg.candidate.backend == "mock":
        L.append(f"# Pipeline demo: simulated model (mock_mode: {cfg.candidate.mock_mode})")
        L.append("")
        L.append("**Not a real model.** The answers and judgments come from the built-in mock backend; "
                 "these numbers only show what the report looks like.")
    else:
        L.append(f"# Baseline evaluation: {cfg.candidate.model}")
    L.append("")
    L.append(f"Run `{cfg.run_name}`. Thinking mode: {cfg.candidate.enable_thinking}. "
             f"Decoding: temperature {cfg.candidate.temperature}, max {cfg.candidate.max_tokens} new tokens. "
             f"Judge: {cfg.judge.model if cfg.judge.backend != 'mock' else 'simulated'}. {note}")
    L.append("")
    L.append(f"Values are percentages; brackets give {int(cfg.scoring.ci * 100)}% CIs from a bootstrap over "
             f"itineraries ({cfg.scoring.bootstrap_samples} resamples). Strict grades against the GT label as "
             f"written; lenient accepts the label conventions listed in the annotation guidelines.")
    L.append("")
    L.append("## Overall and by trip length")
    L.append("")
    L.append("| Split | Items | Coverage | Answer acc. strict | Answer acc. lenient | Step coverage | Sound reasoning | Intent acc. |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, b in list(agg["by_split"].items()) + [("All", agg["overall"])]:
        L.append(f"| {name} | {b['items']} | {_pct(b['coverage'])} | {_ci(b['answer_acc_strict'])} | "
                 f"{_ci(b['answer_acc_lenient'])} | {_ci(b['step_coverage'])} | {_ci(b['reasoning_sound_rate'])} | "
                 f"{_ci(b['intent_accuracy'])} |")
    L.append("")
    L.append("## By question category (all splits)")
    L.append("")
    L.append("| Category | Items | Answer acc. strict | Answer acc. lenient | Partial credit | Step coverage | Sound reasoning | Arithmetic error rate | Operand grounding |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c, b in agg["by_category"].items():
        L.append(f"| {c} | {b['items']} | {_ci(b['answer_acc_strict'])} | {_ci(b['answer_acc_lenient'])} | "
                 f"{_pct(b['answer_partial_credit']['mean'])} | {_ci(b['step_coverage'])} | "
                 f"{_ci(b['reasoning_sound_rate'])} | {_pct(b['arith_error_rate']['mean'])} | "
                 f"{_pct(b['operand_grounding']['mean'])} |")
    L.append("")
    L.append("## Answer accuracy (lenient) by split and category")
    L.append("")
    splits = list(agg["by_split"].keys())
    cats = list(agg["by_category"].keys())
    L.append("| Category | " + " | ".join(splits) + " |")
    L.append("|---|" + "---|" * len(splits))
    for c in cats:
        cells = [_ci(agg["by_split_category"].get(f"{s}|{c}", {}).get("answer_acc_lenient")) for s in splits]
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## Process vs outcome (lenient answer × sound reasoning)")
    L.append("")
    L.append("| Split | Right answer, sound reasoning | Right answer, flawed reasoning | Wrong answer, sound reasoning | Wrong answer, flawed reasoning |")
    L.append("|---|---|---|---|---|")
    for name, b in list(agg["by_split"].items()) + [("All", agg["overall"])]:
        q = b["quadrants"]
        L.append(f"| {name} | {_pct(q.get('right_answer_sound_reasoning'))} | {_pct(q.get('right_answer_flawed_reasoning'))} | "
                 f"{_pct(q.get('wrong_answer_sound_reasoning'))} | {_pct(q.get('wrong_answer_flawed_reasoning'))} |")
    L.append("")
    L.append("## Main error type among answers that are not fully correct (judge)")
    L.append("")
    L.append("| Category | Top error types |")
    L.append("|---|---|")
    for c, b in agg["by_category"].items():
        top = ", ".join(f"{k} {_pct(v, 0)}%" for k, v in list(b["error_types"].items())[:4]) or "–"
        L.append(f"| {c} | {top} |")
    it = agg.get("intent") or {}
    if it:
        L.append("")
        L.append("## Intent probe (question → category)")
        L.append("")
        L.append(f"Accuracy {_pct(it['accuracy'])}%, macro-F1 {_pct(it['macro_f1'])}% over {it['n']} questions.")
        L.append("")
        L.append("| Category | Precision | Recall | F1 |")
        L.append("|---|---|---|---|")
        for c, m in it["per_class"].items():
            L.append(f"| {c} | {_pct(m['precision'])} | {_pct(m['recall'])} | {_pct(m['f1'])} |")
    h = agg["health"]
    o = agg["overall"]
    L.append("")
    L.append("## Run health")
    L.append("")
    L.append(f"- Item status: {h['status']}. Generation errors: {h['generation_errors'] or 'none'}.")
    L.append(f"- No final answer: {_pct(o['final_missing_rate']['mean'])}%. Hit the token limit: {_pct(o['truncated_rate']['mean'])}%.")
    L.append(f"- Deterministic check decisive on {_pct(o['det_decisive_rate']['mean'])}% of scored items. "
             f"Answer source: {o['answer_source']}.")
    L.append(f"- Judge agrees with a deterministic match on {_pct(h['judge_agrees_on_det_match'])}% "
             f"(n={h['n_det_match_with_judge']}) and with a deterministic mismatch on "
             f"{_pct(h['judge_agrees_on_det_mismatch'])}% (n={h['n_det_mismatch_with_judge']}). "
             f"Disagreements are listed in review_det_vs_judge.csv.")
    if h.get("reference_suspect"):
        L.append(f"- The context-aware judge flagged {h['reference_suspect']} GT answers as likely wrong.")
    L.append("")
    return "\n".join(L)
