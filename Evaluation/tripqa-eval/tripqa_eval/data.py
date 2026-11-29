"""Load TripCraft QnA TSVs into itineraries and QA items.

Item ids look like "3day:12:plan_verification:4":
  dataset name : TSV row number (1-based, header excluded) : category : index in that cell (0-based)
They are stable across runs, so generations, judgments, human labels and the
interns' GT corrections can all be joined on them.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import Config, DatasetSpec
from .prompts import render_context

TRIP_FIELDS = ("org", "dest", "days", "visiting_city_number", "date",
               "people_number", "budget", "local_constraint", "query")


@dataclass(frozen=True)
class QAItem:
    item_id: str
    split: str
    row: int
    category: str
    q_index: int
    question: str
    gt_reasoning: str
    gt_answer: str
    context_id: str          # hash of the rendered context; the bootstrap clusters on it
    gt_overridden: bool = False


@dataclass
class Itinerary:
    split: str
    row: int
    context: str
    context_id: str
    trip: dict
    entities: tuple          # place / flight names from the plan, for answer matching
    items: list = field(default_factory=list)
    annotation_plan: Any = None
    reference_information: Any = None

    @property
    def key(self) -> str:
        return f"{self.split}:{self.row}"


def make_item_id(split: str, row: int, category: str, q_index: int) -> str:
    return f"{split}:{row}:{category}:{q_index}"


def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def parse_cell(raw: Any) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if not text:
        return None
    if text[0] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return text
    return text


def _normalize_header(name: str) -> str:
    return re.sub(r"[\s_\-]+", "_", name.strip().lower())


def _read_rows(path: Path) -> list:
    """Return a list of (row_number, {normalized_column: parsed_value})."""
    if path.suffix.lower() == ".json":
        # Output of extract_tsv.py: {"1": {...}, "2": {...}}
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        out = []
        for key in sorted(data, key=lambda k: int(k) if str(k).isdigit() else 10**9):
            rec = {_normalize_header(k): parse_cell(v) for k, v in data[key].items()}
            out.append((int(key), rec))
        return out
    csv.field_size_limit(2**31 - 1)
    out = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row_num, row in enumerate(reader, start=1):
            rec = {_normalize_header(k): parse_cell(v) for k, v in row.items() if k}
            out.append((row_num, rec))
    return out


# ---------------------------------------------------------------- entities

_FLIGHT_RE = re.compile(r"\bF\d{7}\b")


def _strip_city(entry: str) -> str:
    """'Peabody Library,Baltimore' -> 'Peabody Library'. Names may contain commas, so cut at the last one."""
    entry = entry.strip()
    if "," in entry:
        entry = entry.rsplit(",", 1)[0]
    return entry.strip()


def plan_entities(plan: Any) -> tuple:
    """Names of every stop, stay, meal, event and flight in the plan."""
    names = set()
    if not isinstance(plan, list):
        return ()
    for day in plan:
        if not isinstance(day, dict):
            continue
        for key in ("breakfast", "lunch", "dinner", "attraction", "accommodation", "event"):
            value = day.get(key)
            if not isinstance(value, str) or value.strip() in ("", "-"):
                continue
            for part in value.split(";"):
                if part.strip() and part.strip() != "-":
                    names.add(_strip_city(part))
        poi = day.get("point_of_interest_list")
        if isinstance(poi, str):
            for part in poi.split(";"):
                m = re.match(r"\s*(.+?),\s*(?:visit|stay)\s+from\b", part)
                if m:
                    names.add(m.group(1).strip())
        names.update(_FLIGHT_RE.findall(str(day.get("transportation", ""))))
    # very short names ("Bo") would match inside other words
    return tuple(sorted((n for n in names if len(n) >= 3), key=len, reverse=True))


# ---------------------------------------------------------------- overrides / subsets

def load_overrides(path: Optional[str]) -> dict:
    """CSV with columns item_id, action (keep|fix|exclude), gt_answer, gt_reasoning.

    'fix' replaces the GT answer (and the reasoning, if that cell is non-empty).
    'exclude' drops the item from every stage, e.g. a badly built question.
    """
    if not path:
        return {}
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for rec in csv.DictReader(f):
            item_id = (rec.get("item_id") or "").strip()
            action = (rec.get("action") or "keep").strip().lower()
            if not item_id:
                continue
            if action not in ("keep", "fix", "exclude"):
                raise ValueError(f"{path}: item {item_id}: action must be keep, fix or exclude")
            out[item_id] = {"action": action,
                            "gt_answer": (rec.get("gt_answer") or "").strip(),
                            "gt_reasoning": (rec.get("gt_reasoning") or "").strip()}
    return out


def load_subset(path: Optional[str]) -> Optional[set]:
    """A text file with one itinerary key ('3day:12') or item id per line. '#' starts a comment."""
    if not path:
        return None
    keys = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                keys.add(line)
    return keys


def _in_subset(subset: Optional[set], itin_key: str, item_id: str) -> bool:
    return subset is None or itin_key in subset or item_id in subset


# ---------------------------------------------------------------- main loader

def load_dataset(spec: DatasetSpec, categories: Iterable[str], overrides: dict,
                 subset: Optional[set] = None, exclude: Optional[set] = None) -> list:
    path = Path(spec.path)
    if not path.exists():
        raise FileNotFoundError(f"dataset '{spec.name}': {path} not found")
    itineraries = []
    for row_num, rec in _read_rows(path):
        plan = rec.get("annotation_plan")
        ref = rec.get("reference_information")
        if plan is None or ref is None:
            _warn(f"{spec.name} row {row_num}: no annotation_plan or reference_information; skipped")
            continue
        trip = {k: rec.get(k) for k in TRIP_FIELDS}
        context = render_context(trip, plan, ref)
        context_id = hashlib.sha1(context.encode("utf-8")).hexdigest()[:16]
        itin = Itinerary(split=spec.name, row=row_num, context=context, context_id=context_id,
                         trip=trip, entities=plan_entities(plan),
                         annotation_plan=plan, reference_information=ref)
        for category in categories:
            entries = rec.get(category)
            if entries is None:
                continue
            if not isinstance(entries, list):
                _warn(f"{spec.name} row {row_num}: '{category}' is not a list; skipped")
                continue
            for idx, entry in enumerate(entries):
                if not isinstance(entry, dict) or not str(entry.get("question", "")).strip():
                    continue
                item_id = make_item_id(spec.name, row_num, category, idx)
                if not _in_subset(subset, itin.key, item_id):
                    continue
                if exclude and (itin.key in exclude or item_id in exclude):
                    continue
                gt_answer = str(entry.get("ground_truth_answer", "")).strip()
                gt_reasoning = str(entry.get("reasoning_path", "")).strip()
                ov = overrides.get(item_id)
                overridden = False
                if ov:
                    if ov["action"] == "exclude":
                        continue
                    if ov["action"] == "fix":
                        gt_answer = ov["gt_answer"] or gt_answer
                        gt_reasoning = ov["gt_reasoning"] or gt_reasoning
                        overridden = True
                itin.items.append(QAItem(
                    item_id=item_id, split=spec.name, row=row_num, category=category,
                    q_index=idx, question=str(entry["question"]).strip(),
                    gt_reasoning=gt_reasoning, gt_answer=gt_answer,
                    context_id=context_id, gt_overridden=overridden))
        if itin.items:
            itineraries.append(itin)
    return itineraries


def load_all(cfg: Config, subset_path: Optional[str] = None,
             exclude_path: Optional[str] = None) -> list:
    if not cfg.datasets:
        raise ValueError("config has no datasets")
    overrides = load_overrides(cfg.gt_overrides)
    subset = load_subset(subset_path)
    exclude = load_subset(exclude_path)
    itineraries = []
    for spec in cfg.datasets:
        itineraries.extend(load_dataset(spec, cfg.categories, overrides, subset, exclude))
    return itineraries


def iter_items(itineraries: list):
    """Items grouped by itinerary, so prompts that share a context run back to back (prefix cache hits)."""
    for itin in itineraries:
        for item in itin.items:
            yield itin, item


def shard_filter(itineraries: list, shard: Optional[str]) -> list:
    """'k/n' keeps every itinerary whose context hash falls in shard k of n.

    Splitting by context (not by item) keeps all questions about one itinerary
    on the same GPU, which is what makes prefix caching pay off.
    """
    if not shard:
        return itineraries
    k, n = (int(x) for x in shard.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"--shard {shard}: need 0 <= k < n")
    return [it for it in itineraries if int(it.context_id, 16) % n == k]
