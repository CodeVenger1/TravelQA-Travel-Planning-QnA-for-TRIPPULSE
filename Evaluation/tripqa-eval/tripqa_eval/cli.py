"""Command line entry point: python -m tripqa_eval <command> --config <yaml> [options]

Commands, in the order you normally run them:
  check        data counts and exact prompt lengths per split (CPU only)
  sample       write a subset: N whole itineraries per split (pilot) or N questions
  export       write the questions of a subset as JSON + CSV
  generate     the model under test answers every question          (GPU)
  judge        a second model grades reasoning and answers vs the GT (GPU)
  intent       optional probe: can the model name the question type? (GPU)
  score        deterministic checks + judge -> tables, CIs, report.md (CPU)
  label-sheet  blind CSV for humans to grade a sample (judge validation)
  agreement    Cohen's kappa between the human sheet and the judge
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config


def _common(p: argparse.ArgumentParser, subset: bool = True) -> None:
    p.add_argument("--config", required=True, help="YAML run configuration")
    p.add_argument("--run-name", help="results go to <output_dir>/<run-name>/ (overrides the YAML)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config value, e.g. --set candidate.max_tokens=4096 (repeatable)")
    if subset:
        p.add_argument("--subset", help="file of itinerary keys / item ids to restrict to (from `sample`)")


def _gpu_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--shard", help="k/n: process only shard k of n (one process per GPU)")
    p.add_argument("--limit", type=int, help="run at most this many new requests (smoke test)")
    p.add_argument("--force", action="store_true", help="allow settings that differ from the existing outputs")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m tripqa_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="data counts and prompt lengths (CPU)")
    _common(p)

    p = sub.add_parser("sample", help="write a subset file: whole itineraries (pilot) or N questions")
    _common(p, subset=False)
    p.add_argument("--per-split", type=int, default=10, help="itineraries per split (default 10)")
    p.add_argument("--items", type=int,
                   help="instead: N random questions, stratified by split x category (e.g. 20000)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude", help="subset file whose itineraries must not be picked")
    p.add_argument("--within", help="with --items: draw only from this subset file (e.g. subsets/eval_20k.txt)")
    p.add_argument("--out", required=True, help="subset file to write, e.g. subsets/pilot.txt")

    for name in ("generate", "judge", "intent"):
        p = sub.add_parser(name, help=f"{name} stage (GPU)")
        _common(p)
        _gpu_opts(p)

    p = sub.add_parser("export", help="write the selected questions as JSON + CSV")
    _common(p)
    p.add_argument("--out-dir", required=True)

    p = sub.add_parser("export-judge", help="write judge requests as OpenAI Batch API files")
    _common(p)
    p.add_argument("--exclude-subset", help="leave these items out (e.g. subsets/try21.txt)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="gpt-5", help="model / deployment name written into each request")
    p.add_argument("--reasoning-effort", default="medium", help="minimal|low|medium|high, or '' to omit")
    p.add_argument("--max-completion-tokens", type=int, default=8000)
    p.add_argument("--url", default="/v1/chat/completions", help="Azure batch uses /chat/completions")
    p.add_argument("--per-file", type=int, default=5000, help="requests per file (batch files have size limits)")

    p = sub.add_parser("import-judge", help="store an external judge's batch output as judgments")
    _common(p)
    p.add_argument("--exclude-subset", help="the same exclusion used for export-judge")
    p.add_argument("--judge-name", required=True, help="name to score with, e.g. gpt-5")
    p.add_argument("--results", nargs="+", required=True, help="batch output JSONL file(s)")

    p = sub.add_parser("compare-judges", help="agreement between two judges on the same answers")
    _common(p, subset=False)
    p.add_argument("--a", required=True, help="first judge model name, as in judge.model")
    p.add_argument("--b", required=True, help="second judge model name")

    p = sub.add_parser("score", help="score and write the report (CPU)")
    _common(p)
    p.add_argument("--exclude-subset", help="leave these itineraries out (e.g. a dev set used for prompt tuning)")
    p.add_argument("--out-dir", help="default: <run dir>/report")

    p = sub.add_parser("label-sheet", help="blind CSV for human grading of a sample")
    _common(p)
    p.add_argument("--per-category", type=int, default=20)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--out", help="default: <run dir>/human_labels.csv")

    p = sub.add_parser("agreement", help="kappa between human labels and the judge")
    _common(p, subset=False)
    p.add_argument("--labels", required=True, help="the filled-in label sheet")
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    cfg = load_config(args.config, args.set, args.run_name)

    from . import stages  # imported late so `--help` works without numpy/yaml issues

    if args.command == "check":
        result = stages.stage_check(cfg, args.subset)
    elif args.command == "sample":
        if args.items:
            result = stages.stage_sample_items(cfg, args.items, args.seed, Path(args.out), args.exclude,
                                               args.within)
        else:
            result = stages.stage_sample(cfg, args.per_split, args.seed, Path(args.out), args.exclude)
    elif args.command == "export":
        result = stages.stage_export(cfg, args.subset, Path(args.out_dir))
    elif args.command == "generate":
        result = stages.stage_generate(cfg, args.subset, args.shard, args.limit, args.force)
    elif args.command == "judge":
        result = stages.stage_judge(cfg, args.subset, args.shard, args.limit, args.force)
    elif args.command == "intent":
        result = stages.stage_intent(cfg, args.subset, args.shard, args.limit, args.force)
    elif args.command == "export-judge":
        from .external_judge import export_judge
        result = export_judge(cfg, args.subset, args.exclude_subset, Path(args.out_dir), args.model,
                              args.reasoning_effort, args.max_completion_tokens, args.url, args.per_file)
    elif args.command == "import-judge":
        from .external_judge import import_judge
        result = import_judge(cfg, args.judge_name, args.results, args.subset, args.exclude_subset)
    elif args.command == "compare-judges":
        from .external_judge import compare_judges
        result = compare_judges(cfg, args.a, args.b)
    elif args.command == "score":
        from .scoring import aggregate, score_items, write_report
        rows = score_items(cfg, args.subset, args.exclude_subset)
        agg = aggregate(rows, cfg)
        out_dir = Path(args.out_dir) if args.out_dir else cfg.run_dir / "report"
        note = f"Excluded itineraries listed in {args.exclude_subset}." if args.exclude_subset else ""
        write_report(rows, agg, cfg, out_dir, note)
        o = agg["overall"]
        result = {"report": str(out_dir / "report.md"), "items": o["items"], "scored": o["scored"],
                  "answer_acc_strict": o["answer_acc_strict"], "answer_acc_lenient": o["answer_acc_lenient"],
                  "step_coverage": o["step_coverage"], "reasoning_sound_rate": o["reasoning_sound_rate"]}
    elif args.command == "label-sheet":
        out = Path(args.out) if args.out else cfg.run_dir / "human_labels.csv"
        result = stages.stage_label_sheet(cfg, args.subset, args.per_category, args.seed, out)
    elif args.command == "agreement":
        result = stages.stage_agreement(cfg, Path(args.labels))
        out = cfg.run_dir / "judge_agreement.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:  # pragma: no cover
        raise SystemExit(f"unknown command {args.command}")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
