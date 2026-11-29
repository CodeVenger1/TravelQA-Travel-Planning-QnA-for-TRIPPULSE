"""The GPU stages (answer, judge, intent) and the CPU helpers around them."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .backends import GenRequest, make_backend
from .config import (ANSWER_PROMPT_VERSION, INTENT_PROMPT_VERSION, JUDGE_PROMPT_VERSION,
                     Config, dump_config)
from .data import iter_items, load_all, load_subset, shard_filter
from .parsing import parse_answer, parse_intent, parse_judge
from .prompts import (JUDGE_SCHEMA, JUDGE_SCHEMA_WITH_CONTEXT, answer_messages, estimate_tokens,
                      intent_messages, judge_messages, messages_text)
from .runner import guard_meta, latest_by_id, output_path, run_requests, stage_files

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spec:
    id: str
    itin: object
    item: object


def gt_hash(item) -> str:
    """Fingerprint of the GT a judgment was made against; a corrected GT makes the judgment stale."""
    return hashlib.sha1(f"{item.gt_answer}\x00{item.gt_reasoning}".encode("utf-8")).hexdigest()[:12]


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model.split("/")[-1])


def judge_stem(cfg: Config) -> str:
    return f"judgments__{slug(cfg.judge.model)}{'__ctx' if cfg.judge.include_context else ''}"


def _base_record(spec: Spec, res, model: str) -> dict:
    item = spec.item
    return {
        "id": item.item_id, "split": item.split, "row": item.row, "category": item.category,
        "q_index": item.q_index, "context_id": item.context_id, "model": model,
        "text": res.text, "reasoning": res.reasoning,
        "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
        "finish_reason": res.finish_reason, "error": res.error,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def _pending(specs: list, out: Path, is_current=None) -> bool:
    """True if any spec still needs a model call, so the model is loaded only when there is work."""
    done = {rid for rid, rec in latest_by_id([out]).items()
            if not rec.get("error") and (is_current is None or is_current(rec))}
    return any(s.id not in done for s in specs)


def _write_stats(run_dir: Path, name: str, stats: dict) -> None:
    path = run_dir / "run_stats.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": name, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **stats}) + "\n")


# ---------------------------------------------------------------- answer

def stage_generate(cfg: Config, subset: Optional[str], shard: Optional[str], limit: Optional[int],
                   force: bool) -> dict:
    itins = shard_filter(load_all(cfg, subset), shard)
    specs = [Spec(item.item_id, itin, item) for itin, item in iter_items(itins)]
    run_dir = cfg.run_dir
    dump_config(cfg, run_dir / "config.resolved.yaml")
    out = output_path(run_dir, "generations", shard)
    guard_meta(out, {"stage": "answer", "prompt": ANSWER_PROMPT_VERSION, **cfg.candidate.behaviour()}, force)
    mock = cfg.candidate.backend == "mock"

    def build(spec: Spec) -> GenRequest:
        meta = {"stage": "answer"}
        if mock:  # only the mock ever sees the GT
            meta.update(gt_answer=spec.item.gt_answer, gt_reasoning=spec.item.gt_reasoning,
                        question=spec.item.question)
        return GenRequest(id=spec.id, messages=answer_messages(spec.itin.context, spec.item.question), meta=meta)

    by_id = {s.id: s for s in specs}
    if not _pending(specs, out):
        log.info("generate: every item already has an answer; the model is not loaded")
        return {"total": len(specs), "already_done": len(specs), "run": 0, "errors": 0}
    backend = make_backend(cfg.candidate)
    try:
        stats = run_requests(backend, specs, build, out,
                             lambda req, res: _base_record(by_id[req.id], res, cfg.candidate.model),
                             cfg.candidate.chunk_size, limit)
    finally:
        backend.close()
    _write_stats(run_dir, f"generate{'/' + shard if shard else ''}", stats)
    return stats


# ---------------------------------------------------------------- judge

def stage_judge(cfg: Config, subset: Optional[str], shard: Optional[str], limit: Optional[int],
                force: bool) -> dict:
    itins = shard_filter(load_all(cfg, subset), shard)
    run_dir = cfg.run_dir
    gens = latest_by_id(stage_files(run_dir, "generations"))
    if not gens:
        raise SystemExit(f"no generations in {run_dir}; run the generate stage first")
    jc = cfg.judge
    schema = JUDGE_SCHEMA_WITH_CONTEXT if jc.include_context else JUDGE_SCHEMA
    out = output_path(run_dir, judge_stem(cfg), shard)
    guard_meta(out, {"stage": "judge", "prompt": JUDGE_PROMPT_VERSION,
                     "include_context": jc.include_context, **jc.behaviour()}, force)

    specs, skipped = [], Counter()
    parsed_cache = {}
    for itin, item in iter_items(itins):
        g = gens.get(item.item_id)
        if g is None or g.get("error"):
            skipped["no_generation"] += 1
            continue
        p = parse_answer(g.get("text", ""), g.get("reasoning"))
        if not p.final:
            skipped["no_final_answer"] += 1     # scored as incorrect without a judge call
            continue
        parsed_cache[item.item_id] = p
        specs.append(Spec(item.item_id, itin, item))
    log.info("judge: %d items to grade, skipped %s", len(specs), dict(skipped))

    def build(spec: Spec, retry: bool = False) -> GenRequest:
        p = parsed_cache[spec.id]
        msgs = judge_messages(
            category=spec.item.category, question=spec.item.question,
            gt_reasoning=spec.item.gt_reasoning, gt_answer=spec.item.gt_answer,
            model_reasoning=p.reasoning, model_final=p.final,
            max_reasoning_chars=jc.max_reasoning_chars,
            context=spec.itin.context if jc.include_context else None)
        if retry:
            msgs[-1]["content"] += "\n\nReturn only the JSON object with every required field."
        meta = {"stage": "judge"}
        if jc.backend == "mock":
            meta.update(gt_answer=spec.item.gt_answer, pred_answer=p.final,
                        gt_reasoning=spec.item.gt_reasoning, question=spec.item.question)
        return GenRequest(id=spec.id, messages=msgs, meta=meta, json_schema=schema)

    by_id = {s.id: s for s in specs}

    def record(req, res) -> dict:
        rec = _base_record(by_id[req.id], res, jc.model)
        rec["gt_hash"] = gt_hash(by_id[req.id].item)
        if not res.error:
            verdict, err = parse_judge(res.text)
            rec["verdict"] = verdict
            if verdict is None:
                rec["error"] = f"judge_parse_error: {err}"
        return rec

    current = {s.id: gt_hash(s.item) for s in specs}
    fresh = lambda rec: rec.get("gt_hash") in (None, current.get(rec.get("id")))
    if not _pending(specs, out, fresh):
        log.info("judge: every item already has a current verdict; the judge model is not loaded")
        return {"total": len(specs), "already_done": len(specs), "run": 0, "errors": 0, "skipped": dict(skipped)}
    backend = make_backend(jc)
    try:
        current = {s.id: gt_hash(s.item) for s in specs}
        fresh = lambda rec: rec.get("gt_hash") in (None, current.get(rec.get("id")))
        stats = run_requests(backend, specs, build, out, record, jc.chunk_size, limit, is_current=fresh)
        # one immediate retry for unparseable verdicts, with a reminder appended
        bad = [by_id[i] for i, r in latest_by_id([out]).items()
               if i in by_id and str(r.get("error", "")).startswith("judge_parse_error")]
        if bad:
            log.info("judge: retrying %d unparseable verdicts", len(bad))
            run_requests(backend, bad, lambda s: build(s, retry=True), out, record, jc.chunk_size)
    finally:
        backend.close()
    stats["skipped"] = dict(skipped)
    _write_stats(run_dir, f"judge{'/' + shard if shard else ''}", stats)
    return stats


# ---------------------------------------------------------------- intent probe

def stage_intent(cfg: Config, subset: Optional[str], shard: Optional[str], limit: Optional[int],
                 force: bool) -> dict:
    itins = shard_filter(load_all(cfg, subset), shard)
    specs = [Spec(item.item_id, itin, item) for itin, item in iter_items(itins)]
    run_dir = cfg.run_dir
    out = output_path(run_dir, "intent", shard)
    guard_meta(out, {"stage": "intent", "prompt": INTENT_PROMPT_VERSION, **cfg.intent.behaviour()}, force)
    by_id = {s.id: s for s in specs}

    def build(spec: Spec) -> GenRequest:
        return GenRequest(id=spec.id, messages=intent_messages(spec.item.question),
                          meta={"stage": "intent", "category": spec.item.category})

    def record(req, res) -> dict:
        rec = _base_record(by_id[req.id], res, cfg.intent.model)
        rec["predicted"] = parse_intent(res.text) if not res.error else None
        return rec

    if not _pending(specs, out):
        log.info("intent: every item already has a label; the model is not loaded")
        return {"total": len(specs), "already_done": len(specs), "run": 0, "errors": 0}
    backend = make_backend(cfg.intent)
    try:
        stats = run_requests(backend, specs, build, out, record, cfg.intent.chunk_size, limit)
    finally:
        backend.close()
    _write_stats(run_dir, f"intent{'/' + shard if shard else ''}", stats)
    return stats


# ---------------------------------------------------------------- check (CPU only)

def _load_tokenizer(cfg: Config):
    name = cfg.candidate.tokenizer or cfg.candidate.model
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name, trust_remote_code=cfg.candidate.trust_remote_code)
    except Exception as e:
        log.warning("no tokenizer for %s (%s); using a rough upper-bound estimate", name, e)
        return None


def stage_check(cfg: Config, subset: Optional[str]) -> dict:
    """Data counts and exact prompt lengths per split, before any GPU time is spent."""
    itins = load_all(cfg, subset)
    tok = _load_tokenizer(cfg)
    tkw = {} if cfg.candidate.enable_thinking is None else {"enable_thinking": cfg.candidate.enable_thinking}

    def count(msgs):
        if tok is None:
            return estimate_tokens(messages_text(msgs))
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tkw)
        return len(tok.encode(text, add_special_tokens=False))

    per_split = defaultdict(lambda: {"itineraries": 0, "items": 0, "contexts": set(), "lengths": [],
                                     "categories": Counter()})
    for itin in itins:
        s = per_split[itin.split]
        s["itineraries"] += 1
        s["items"] += len(itin.items)
        s["contexts"].add(itin.context_id)
        s["categories"].update(i.category for i in itin.items)
        longest_q = max((i.question for i in itin.items), key=len)
        s["lengths"].append(count(answer_messages(itin.context, longest_q)))

    report = {"tokenizer": "exact" if tok is not None else "estimate", "splits": {}}
    budget = cfg.candidate.max_model_len - cfg.candidate.max_tokens
    for name, s in per_split.items():
        L = sorted(s["lengths"])
        q = lambda p: L[min(len(L) - 1, int(p * (len(L) - 1)))]
        over = sum(1 for x in L if x > budget)
        report["splits"][name] = {
            "itineraries": s["itineraries"], "unique_contexts": len(s["contexts"]),
            "items": s["items"], "items_per_category": dict(s["categories"]),
            "prompt_tokens_p50": q(0.5), "prompt_tokens_p90": q(0.9), "prompt_tokens_max": L[-1],
            "itineraries_over_budget": over,
            "suggested_max_model_len": int((L[-1] + cfg.candidate.max_tokens) * 1.05 // 1024 + 1) * 1024,
        }
    report["current_max_model_len"] = cfg.candidate.max_model_len
    report["current_max_tokens"] = cfg.candidate.max_tokens
    return report


# ---------------------------------------------------------------- pilot subset

def stage_sample(cfg: Config, per_split: int, seed: int, out_path: Path,
                 exclude: Optional[str] = None) -> dict:
    """Pick whole itineraries (all ~70 questions each), stratified by split, one per unique context."""
    itins = load_all(cfg, None, exclude)
    rng = random.Random(seed)
    chosen = []
    by_split = defaultdict(dict)
    for it in itins:
        by_split[it.split].setdefault(it.context_id, it)        # first row of each duplicate context
    for split, uniq in sorted(by_split.items()):
        pool = sorted(uniq.values(), key=lambda it: it.row)
        pick = rng.sample(pool, min(per_split, len(pool)))
        chosen.extend(sorted(pick, key=lambda it: it.row))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# {per_split} itineraries per split, seed {seed}, made {time.strftime('%Y-%m-%d')}\n")
        for it in chosen:
            f.write(f"{it.key}\n")
    n_items = sum(len(it.items) for it in chosen)
    return {"itineraries": len(chosen), "items": n_items, "file": str(out_path)}


def _largest_remainder(sizes: dict, total: int) -> dict:
    """Split `total` across strata in proportion to their sizes, with integer counts that sum to total."""
    pop = sum(sizes.values())
    raw = {k: total * v / pop for k, v in sizes.items()}
    alloc = {k: min(int(r), sizes[k]) for k, r in raw.items()}
    left = total - sum(alloc.values())
    for k in sorted(raw, key=lambda k: (raw[k] - int(raw[k]), k), reverse=True):
        if left <= 0:
            break
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            left -= 1
    return alloc


def stage_sample_items(cfg: Config, n_items: int, seed: int, out_path: Path,
                       exclude: Optional[str] = None, within: Optional[str] = None) -> dict:
    """Random question-level sample, stratified by split x category, proportional to stratum size.

    Questions are drawn from all itineraries rather than whole itineraries: for the same number of
    questions this gives narrower confidence intervals, because questions about one itinerary are
    correlated. Itineraries listed in `exclude` (e.g. the pilot) are left out together with any row
    that has the identical context, and repeated (context, question) pairs are counted once.
    """
    itins = load_all(cfg, within)          # within: draw only from an existing subset (e.g. the 20K)
    excluded_keys = load_subset(exclude) or set()
    excluded_ctx = {it.context_id for it in itins if it.key in excluded_keys}
    strata = defaultdict(list)
    seen = set()
    dropped = Counter()
    for it in itins:
        if it.context_id in excluded_ctx:
            dropped["excluded_itinerary"] += len(it.items)
            continue
        for item in it.items:
            key = (it.split, it.context_id, " ".join(item.question.lower().split()))
            if key in seen:
                dropped["duplicate_question"] += 1
                continue
            seen.add(key)
            strata[(it.split, item.category)].append(item.item_id)
    pool = sum(len(v) for v in strata.values())
    if n_items > pool:
        raise SystemExit(f"asked for {n_items} items but only {pool} are available")
    alloc = _largest_remainder({k: len(v) for k, v in strata.items()}, n_items)
    rng = random.Random(seed)
    chosen = []
    for key in sorted(strata):
        chosen.extend(rng.sample(strata[key], alloc[key]))
    order = {name: i for i, name in enumerate(d.name for d in cfg.datasets)}
    chosen.sort(key=lambda iid: (order.get(iid.split(":")[0], 99), int(iid.split(":")[1]),
                                 cfg.categories.index(iid.split(":")[2]), int(iid.split(":")[3])))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# {n_items} questions, stratified by split x category (proportional), seed {seed}, "
                f"pool {pool}, made {time.strftime('%Y-%m-%d')}\n")
        if exclude:
            f.write(f"# itineraries in {exclude} (and rows with the same context) were excluded\n")
        if within:
            f.write(f"# drawn from {within}\n")
        for iid in chosen:
            f.write(iid + "\n")
    per_split = Counter(i.split(":")[0] for i in chosen)
    per_cat = Counter(i.split(":")[2] for i in chosen)
    return {"items": len(chosen), "pool": pool, "dropped": dict(dropped),
            "itineraries_touched": len({":".join(i.split(":")[:2]) for i in chosen}),
            "per_split": dict(per_split), "per_category": dict(per_cat), "file": str(out_path)}


def stage_export(cfg: Config, subset: Optional[str], out_dir: Path) -> dict:
    """Write the selected questions as data files: JSON grouped by split and row (each row keeps
    its plan and reference information) and a flat CSV of the questions for quick viewing."""
    itins = load_all(cfg, subset)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    flat = []
    for it in itins:
        rec = {k: v for k, v in it.trip.items()}
        rec["annotation_plan"] = it.annotation_plan
        rec["reference_information"] = it.reference_information
        for cat in cfg.categories:
            entries = [{"index": x.q_index, "item_id": x.item_id, "question": x.question,
                        "reasoning_path": x.gt_reasoning, "ground_truth_answer": x.gt_answer}
                       for x in it.items if x.category == cat]
            if entries:
                rec[cat] = entries
        data.setdefault(it.split, {})[str(it.row)] = rec
        for x in it.items:
            flat.append({"item_id": x.item_id, "split": x.split, "row": x.row, "category": x.category,
                         "index": x.q_index, "question": x.question, "reasoning_path": x.gt_reasoning,
                         "ground_truth_answer": x.gt_answer})
    with open(out_dir / "questions.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    with open(out_dir / "questions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()) if flat else ["item_id"])
        w.writeheader()
        w.writerows(flat)
    return {"itineraries": len(itins), "items": len(flat),
            "files": [str(out_dir / "questions.json"), str(out_dir / "questions.csv")]}


# ---------------------------------------------------------------- human labels

LABEL_COLUMNS = ["item_id", "split", "category", "question", "gt_reasoning", "gt_answer",
                 "model_reasoning", "model_final_answer",
                 "human_answer_verdict", "human_reasoning_verdict", "human_notes"]


def stage_label_sheet(cfg: Config, subset: Optional[str], per_category: int, seed: int,
                      out_path: Path) -> dict:
    """A blind sheet for checking the judge: the judge's verdicts are not shown."""
    itins = load_all(cfg, subset)
    gens = latest_by_id(stage_files(cfg.run_dir, "generations"))
    rng = random.Random(seed)
    pools = defaultdict(list)
    for itin, item in iter_items(itins):
        g = gens.get(item.item_id)
        if g and not g.get("error"):
            p = parse_answer(g.get("text", ""), g.get("reasoning"))
            if p.final:
                pools[item.category].append((item, p))
    rows = []
    for cat in cfg.categories:
        pool = pools.get(cat, [])
        for item, p in rng.sample(pool, min(per_category, len(pool))):
            rows.append({"item_id": item.item_id, "split": item.split, "category": cat,
                         "question": item.question, "gt_reasoning": item.gt_reasoning,
                         "gt_answer": item.gt_answer, "model_reasoning": p.reasoning,
                         "model_final_answer": p.final, "human_answer_verdict": "",
                         "human_reasoning_verdict": "", "human_notes": ""})
    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return {"rows": len(rows), "file": str(out_path)}


def _kappa(pairs: list, labels: list, weighted: bool = False) -> Optional[float]:
    """Cohen's kappa; linear weights when weighted (labels must be in order)."""
    if not pairs:
        return None
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    n = len(pairs)
    obs = [[0] * k for _ in range(k)]
    for a, b in pairs:
        obs[idx[a]][idx[b]] += 1
    row = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    def w(i, j):
        return abs(i - j) / (k - 1) if weighted else (0.0 if i == j else 1.0)
    po = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    pe = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k)) / (n * n)
    return None if pe == 0 else round(1 - po / pe, 4)


def _rule_agreement(cfg: Config, labels_path: Path, ans_labels: list) -> dict:
    """Kappa between the human answer verdict and the final (lenient) score under each answer rule."""
    import dataclasses
    from .scoring import score_items
    human = {}
    with open(labels_path, encoding="utf-8-sig", newline="") as f:
        for rec in csv.DictReader(f):
            h = rec.get("human_answer_verdict", "").strip().lower().replace(" ", "_").replace("-", "_")
            if h in ans_labels:
                human[rec["item_id"]] = h
    if not human:
        return {}
    tmp = cfg.run_dir / ".labelled_ids.txt"
    tmp.write_text("\n".join(human) + "\n", encoding="utf-8")
    out = {}
    to_label = {1.0: "correct", 0.5: "partially_correct", 0.0: "incorrect"}
    for rule in ("fact_first", "judge_first"):
        c = dataclasses.replace(cfg, scoring=dataclasses.replace(cfg.scoring, answer_rule=rule))
        pairs = [(human[r["id"]], to_label[r["answer_lenient"]]) for r in score_items(c, str(tmp))
                 if r["id"] in human and r.get("answer_lenient") in to_label]
        out[rule] = {"n": len(pairs), "kappa": _kappa(pairs, ans_labels),
                     "raw_agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else None}
    tmp.unlink(missing_ok=True)
    return out


def stage_agreement(cfg: Config, labels_path: Path) -> dict:
    judg = latest_by_id(stage_files(cfg.run_dir, judge_stem(cfg)))
    ans_labels = ["incorrect", "partially_correct", "correct"]
    rsn_labels = ["flawed", "minor_issues", "sound"]
    pairs_a, pairs_r, pairs_bin = [], [], []
    confusion = Counter()
    with open(labels_path, encoding="utf-8-sig", newline="") as f:
        for rec in csv.DictReader(f):
            v = (judg.get(rec["item_id"]) or {}).get("verdict")
            if not v:
                continue
            ha = rec.get("human_answer_verdict", "").strip().lower().replace(" ", "_").replace("-", "_")
            hr = rec.get("human_reasoning_verdict", "").strip().lower().replace(" ", "_").replace("-", "_")
            if ha in ans_labels:
                pairs_a.append((ha, v["answer_verdict"]))
                pairs_bin.append((ha == "correct", v["answer_verdict"] == "correct"))
                confusion[(ha, v["answer_verdict"])] += 1
            if hr in rsn_labels:
                pairs_r.append((hr, v["reasoning_verdict"]))
    rules = _rule_agreement(cfg, labels_path, ans_labels)
    return {
        "answer_rule_vs_human": rules,
        "n_answer": len(pairs_a), "n_reasoning": len(pairs_r),
        "answer_raw_agreement": round(sum(a == b for a, b in pairs_a) / len(pairs_a), 4) if pairs_a else None,
        "answer_kappa": _kappa(pairs_a, ans_labels),
        "answer_kappa_linear_weighted": _kappa(pairs_a, ans_labels, weighted=True),
        "answer_binary_kappa": _kappa(pairs_bin, [False, True]),
        "reasoning_raw_agreement": round(sum(a == b for a, b in pairs_r) / len(pairs_r), 4) if pairs_r else None,
        "reasoning_kappa": _kappa(pairs_r, rsn_labels),
        "reasoning_kappa_linear_weighted": _kappa(pairs_r, rsn_labels, weighted=True),
        "answer_confusion_human_vs_judge": {f"{h} -> {j}": n for (h, j), n in sorted(confusion.items())},
    }
