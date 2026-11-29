"""Resumable execution of a list of requests, plus JSONL helpers.

Each stage appends one JSON line per finished request and fsyncs after every
chunk. If the job dies (pre-emption, OOM, ssh drop), rerunning the same command
skips everything already done. Requests that ended in an error are retried.

A <file>.meta.json next to each output records the model settings. A rerun
with different settings into the same file is refused, so one results file
never mixes two models or two decoding setups.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import time
from pathlib import Path
from typing import Iterable, Optional

log = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list:
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("%s line %d is not valid JSON (partial write?); ignored", path, n)
    return out


def latest_by_id(paths: Iterable[Path]) -> dict:
    """Merge several JSONL files (shards); a later record for an id replaces an earlier one,
    and a record without an error is never replaced by one with an error."""
    out = {}
    for p in paths:
        for rec in read_jsonl(Path(p)):
            rid = rec.get("id")
            if rid is None:
                continue
            old = out.get(rid)
            if old is not None and not old.get("error") and rec.get("error"):
                continue
            out[rid] = rec
    return out


def stage_files(run_dir: Path, stem: str) -> list:
    """'generations' -> generations.jsonl plus any generations.shard*.jsonl."""
    return sorted(Path(p) for p in glob.glob(str(run_dir / f"{stem}*.jsonl")))


def output_path(run_dir: Path, stem: str, shard: Optional[str]) -> Path:
    if shard:
        k, n = shard.split("/")
        return run_dir / f"{stem}.shard{k}of{n}.jsonl"
    return run_dir / f"{stem}.jsonl"


def guard_meta(out_path: Path, meta: dict, force: bool = False) -> None:
    meta_path = out_path.with_suffix(".meta.json")
    if meta_path.exists() and not force:
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
        if old != json.loads(json.dumps(meta)):
            diff = {k: (old.get(k), meta.get(k)) for k in set(old) | set(meta) if old.get(k) != meta.get(k)}
            raise SystemExit(
                f"{out_path} was produced with different settings: {diff}\n"
                f"Use a new --run-name, or --force to overwrite the meta record (results will mix).")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def run_requests(backend, specs: list, build_request, out_path: Path, make_record,
                 chunk_size: int, limit: Optional[int] = None, is_current=None) -> dict:
    """Run every spec not yet done.

    specs are light objects with an .id; build_request(spec) -> GenRequest is
    called one chunk at a time, so 70K prompts with 30K-token contexts are
    never all held in memory. make_record(request, result) -> dict is what
    gets written. is_current(record) -> bool can mark an old record as stale
    (e.g. a judgment made against a GT answer that has since been corrected).
    """
    done = {rid for rid, rec in latest_by_id([out_path]).items()
            if not rec.get("error") and (is_current is None or is_current(rec))}
    todo = [s for s in specs if s.id not in done]
    stats = {"total": len(specs), "already_done": len(specs) - len(todo), "run": 0, "errors": 0}
    if limit is not None:
        todo = todo[:limit]
    log.info("%s: %d requests, %d already done, %d to run",
             out_path.name, len(specs), stats["already_done"], len(todo))
    if not todo:
        return stats
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for start in range(0, len(todo), max(1, chunk_size)):
            chunk = [build_request(s) for s in todo[start:start + chunk_size]]
            results = backend.generate(chunk)
            for req, res in zip(chunk, results):
                rec = make_record(req, res)
                stats["errors"] += bool(rec.get("error"))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            stats["run"] += len(chunk)
            elapsed = time.time() - t0
            rate = stats["run"] / elapsed if elapsed > 0 else 0.0
            eta = (len(todo) - stats["run"]) / rate if rate > 0 else 0.0
            log.info("%s: %d/%d done | %.2f items/s | ETA %s | errors so far %d",
                     out_path.name, stats["run"], len(todo), rate, _fmt_secs(eta), stats["errors"])
    elapsed = time.time() - t0
    stats["seconds"] = round(elapsed, 1)
    stats["items_per_second"] = round(stats["run"] / max(elapsed, 1e-6), 3)
    return stats


def _fmt_secs(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"
