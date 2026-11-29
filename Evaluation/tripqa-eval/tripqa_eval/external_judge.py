"""Hand the judging to someone else's API (e.g. GPT-5 at Microsoft) and bring the verdicts back.

export-judge  writes the exact judge requests as OpenAI Batch API files: one line per question,
              with the same system prompt, user message and JSON schema the local judge uses.
              The other side needs no code and no TSVs, only these files.
import-judge  reads the batch output files and stores them as judgments__<name>.jsonl in the
              run directory, so `score --set judge.model=<name>` uses them like a local judge.
compare-judges  agreement (Cohen's kappa) between two judges on the same questions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from .config import JUDGE_PROMPT_VERSION, Config
from .data import iter_items, load_all
from .parsing import parse_answer, parse_judge
from .prompts import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_messages
from .runner import latest_by_id, stage_files
from .stages import _kappa, gt_hash, slug

log = logging.getLogger(__name__)

README = """# Judge requests for the TripCraft QnA baseline

Each line of `judge_requests_partNN.jsonl` is one request in the OpenAI Batch API format
(`custom_id`, `method`, `url`, `body`). The body already contains everything the judge needs:
the system prompt (also in `judge_system_prompt.txt`), the question, the reference reasoning and
answer, the model's reasoning and final answer, and the JSON schema the reply must follow
(also in `judge_output_schema.json`). No other data or code is needed.

Requests: {n_requests} in {n_files} file(s). Model field in the files: `{model}`.
Reasoning effort: `{effort}`. Endpoint field: `{url}`.

## How to run

Option A, Batch API (cheapest). Upload each part file as a batch input file and create a batch
for each with endpoint `{url}` and a 24h completion window.
- OpenAI: works as is.
- Azure OpenAI: the `model` field must be the name of your GPT-5 *global batch* deployment, and
  the `url` field `/chat/completions`. Both can be changed for every line with one command, e.g.
  `sed -i 's#"model": "{model}"#"model": "YOUR-DEPLOYMENT"#; s#"url": "{url}"#"url": "/chat/completions"#' judge_requests_part*.jsonl`

Option B, direct calls. `run_judge_simple.py` sends every request with the `openai` Python
package (resumable, writes the same format as the Batch API):
    pip install openai
    export OPENAI_API_KEY=...                 # Azure: also OPENAI_BASE_URL=https://<resource>.openai.azure.com/openai/v1/
    python run_judge_simple.py --workers 16

Please keep the prompts, schema and settings unchanged, and use one model version for all requests.

## What to send back

The output files exactly as produced (Batch API output JSONL, or `judge_results.jsonl` from
Option B), plus the exact model version string (e.g. the `model` field of any response).
Failed requests can simply be left out; they will be visible on our side.
"""

SIMPLE_RUNNER = '''"""Send every judge request with the openai package. Resumable: rerun to continue.

Writes judge_results.jsonl in the Batch API output format:
{"custom_id": ..., "response": {"status_code": 200, "body": <chat completion>}, "error": null}
"""
import argparse, glob, json, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="judge_requests_part*.jsonl")
ap.add_argument("--out", default="judge_results.jsonl")
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--model", help="override the model / Azure deployment name")
args = ap.parse_args()

client = OpenAI(max_retries=6, timeout=600)
done = set()
if os.path.exists(args.out):
    for line in open(args.out, encoding="utf-8"):
        rec = json.loads(line)
        if rec.get("error") is None:
            done.add(rec["custom_id"])
todo = []
for path in sorted(glob.glob(args.inputs)):
    for line in open(path, encoding="utf-8"):
        req = json.loads(line)
        if req["custom_id"] not in done:
            todo.append(req)
print(f"{len(done)} already done, {len(todo)} to run")
lock = threading.Lock()
out = open(args.out, "a", encoding="utf-8")

def run(req):
    body = dict(req["body"])
    if args.model:
        body["model"] = args.model
    try:
        resp = client.chat.completions.create(**body)
        rec = {"custom_id": req["custom_id"], "response": {"status_code": 200, "body": resp.model_dump()}, "error": None}
    except Exception as e:
        rec = {"custom_id": req["custom_id"], "response": None, "error": {"message": f"{type(e).__name__}: {e}"}}
    with lock:
        out.write(json.dumps(rec) + "\\n")
        out.flush()

t0 = time.time()
with ThreadPoolExecutor(args.workers) as pool:
    for i, _ in enumerate(pool.map(run, todo), 1):
        if i % 200 == 0:
            print(f"{i}/{len(todo)} done, {i / (time.time() - t0):.2f} req/s")
print("finished; rerun to retry any failures")
'''


def export_judge(cfg: Config, subset: Optional[str], exclude: Optional[str], out_dir: Path,
                 model: str, reasoning_effort: str, max_completion_tokens: int,
                 url: str, per_file: int) -> dict:
    itins = load_all(cfg, subset, exclude)
    gens = latest_by_id(stage_files(cfg.run_dir, "generations"))
    if not gens:
        raise SystemExit(f"no generations in {cfg.run_dir}")
    jc = cfg.judge
    if jc.include_context:
        raise SystemExit("export-judge supports include_context: false only")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("judge_requests_part*.jsonl"):
        old.unlink()

    lines, skipped = [], Counter()
    for itin, item in iter_items(itins):
        g = gens.get(item.item_id)
        if g is None or g.get("error"):
            skipped["no_generation"] += 1
            continue
        p = parse_answer(g.get("text", ""), g.get("reasoning"))
        if not p.final:
            skipped["no_final_answer"] += 1          # scored 0 without a judge, as locally
            continue
        msgs = judge_messages(category=item.category, question=item.question,
                              gt_reasoning=item.gt_reasoning, gt_answer=item.gt_answer,
                              model_reasoning=p.reasoning, model_final=p.final,
                              max_reasoning_chars=jc.max_reasoning_chars)
        body = {"model": model, "messages": msgs,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "judge_verdict", "strict": True,
                                                    "schema": JUDGE_SCHEMA}},
                "max_completion_tokens": max_completion_tokens}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        lines.append(json.dumps({"custom_id": item.item_id, "method": "POST", "url": url, "body": body},
                                ensure_ascii=False))

    files = []
    for i in range(0, len(lines), per_file):
        path = out_dir / f"judge_requests_part{i // per_file + 1:02d}.jsonl"
        path.write_text("\n".join(lines[i:i + per_file]) + "\n", encoding="utf-8")
        files.append({"file": path.name, "requests": len(lines[i:i + per_file]),
                      "mb": round(path.stat().st_size / 1e6, 1),
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (out_dir / "judge_system_prompt.txt").write_text(JUDGE_SYSTEM, encoding="utf-8")
    (out_dir / "judge_output_schema.json").write_text(json.dumps(JUDGE_SCHEMA, indent=2), encoding="utf-8")
    (out_dir / "run_judge_simple.py").write_text(SIMPLE_RUNNER, encoding="utf-8")
    (out_dir / "README.md").write_text(README.format(n_requests=len(lines), n_files=len(files), model=model,
                                                     effort=reasoning_effort or "model default", url=url),
                                       encoding="utf-8")
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M"), "run": cfg.run_name,
                "judge_prompt_version": JUDGE_PROMPT_VERSION, "model": model,
                "reasoning_effort": reasoning_effort, "max_completion_tokens": max_completion_tokens,
                "requests": len(lines), "skipped": dict(skipped), "files": files,
                "subset": subset, "exclude": exclude}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def import_judge(cfg: Config, judge_name: str, result_paths: list,
                 subset: Optional[str] = None, exclude: Optional[str] = None) -> dict:
    """Store external verdicts as <run>/judgments__<slug(judge_name)>.jsonl.

    Also lists every answer that still has no usable verdict (missing, failed or unreadable) in
    <run>/judge_missing__<name>.txt, which `export-judge --subset` turns into a retry file.
    """
    items = {item.item_id: item for _, item in iter_items(load_all(cfg))}
    out = cfg.run_dir / f"judgments__{slug(judge_name)}.jsonl"
    meta = {"stage": "judge", "prompt": JUDGE_PROMPT_VERSION, "external": True, "model": judge_name}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    stats = Counter()
    versions = Counter()
    with open(out, "a", encoding="utf-8") as f:
        for path in result_paths:
            for n, line in enumerate(open(path, encoding="utf-8"), 1):
                if not line.strip():
                    continue
                try:
                    res = json.loads(line)
                except json.JSONDecodeError:
                    stats["unreadable_line"] += 1
                    continue
                cid = res.get("custom_id")
                item = items.get(cid)
                if item is None:
                    stats["unknown_id"] += 1
                    continue
                rec = {"id": cid, "split": item.split, "row": item.row, "category": item.category,
                       "q_index": item.q_index, "context_id": item.context_id, "model": judge_name,
                       "gt_hash": gt_hash(item), "text": "", "reasoning": None, "error": None,
                       "prompt_tokens": None, "completion_tokens": None, "finish_reason": None,
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": str(path)}
                resp = res.get("response") or {}
                body = resp.get("body") if isinstance(resp, dict) else None
                if res.get("error") or not body or resp.get("status_code", 200) != 200:
                    err = res.get("error") or (body or {}).get("error") or f"status {resp.get('status_code')}"
                    rec["error"] = f"external_error: {json.dumps(err)[:300]}"
                    stats["request_failed"] += 1
                else:
                    choice = (body.get("choices") or [{}])[0]
                    rec["text"] = (choice.get("message") or {}).get("content") or ""
                    rec["finish_reason"] = choice.get("finish_reason")
                    usage = body.get("usage") or {}
                    rec["prompt_tokens"] = usage.get("prompt_tokens")
                    rec["completion_tokens"] = usage.get("completion_tokens")
                    versions[body.get("model", "?")] += 1
                    verdict, err = parse_judge(rec["text"])
                    rec["verdict"] = verdict
                    if verdict is None:
                        rec["error"] = f"judge_parse_error: {err}"
                        stats["parse_error"] += 1
                    else:
                        stats["ok"] += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # which answers that need a judge still have no usable verdict?
    gens = latest_by_id(stage_files(cfg.run_dir, "generations"))
    judged = {rid for rid, r in latest_by_id([out]).items() if not r.get("error") and r.get("verdict")}
    needed = []
    for _, item in iter_items(load_all(cfg, subset, exclude)):
        g = gens.get(item.item_id)
        if g and not g.get("error") and parse_answer(g.get("text", ""), g.get("reasoning")).final:
            needed.append(item.item_id)
    missing = [i for i in needed if i not in judged]
    missing_path = cfg.run_dir / f"judge_missing__{slug(judge_name)}.txt"
    missing_path.write_text("".join(f"{i}\n" for i in missing), encoding="utf-8")
    return {"file": str(out), **dict(stats), "model_versions": dict(versions),
            "needed": len(needed), "have_verdict": len(needed) - len(missing),
            "still_missing": len(missing), "missing_list": str(missing_path)}


def compare_judges(cfg: Config, judge_a: str, judge_b: str) -> dict:
    a = latest_by_id(stage_files(cfg.run_dir, f"judgments__{slug(judge_a)}"))
    b = latest_by_id(stage_files(cfg.run_dir, f"judgments__{slug(judge_b)}"))
    ans, rsn = ["incorrect", "partially_correct", "correct"], ["flawed", "minor_issues", "sound"]
    pa, pr, by_cat = [], [], {}
    for rid in sorted(set(a) & set(b)):
        va, vb = (a[rid].get("verdict") or {}), (b[rid].get("verdict") or {})
        if not va or not vb:
            continue
        pa.append((va["answer_verdict"], vb["answer_verdict"]))
        pr.append((va["reasoning_verdict"], vb["reasoning_verdict"]))
        by_cat.setdefault(rid.split(":")[2], []).append((va["answer_verdict"], vb["answer_verdict"]))
    agree = lambda ps: round(sum(x == y for x, y in ps) / len(ps), 4) if ps else None
    return {
        "judges": [judge_a, judge_b], "n": len(pa),
        "answer_raw_agreement": agree(pa), "answer_kappa": _kappa(pa, ans),
        "answer_kappa_linear_weighted": _kappa(pa, ans, weighted=True),
        "answer_correct_rate": {judge_a: agree([(x, "correct") for x, _ in pa]),
                                judge_b: agree([(y, "correct") for _, y in pa])},
        "reasoning_raw_agreement": agree(pr), "reasoning_kappa": _kappa(pr, rsn),
        "answer_kappa_by_category": {c: _kappa(ps, ans) for c, ps in sorted(by_cat.items())},
    }
