#!/usr/bin/env python3
"""
Extract selected columns from a TSV into JSON keyed by row number.

Cells that contain JSON (e.g. lists of {"question", "reasoning_path",
"ground_truth_answer"} objects) are parsed into real JSON structures,
not left as escaped strings.

Usage:
    python extract_tsv.py data.tsv -o output.json
    python extract_tsv.py data.tsv -o output.json --expected-count 10
"""

import argparse
import ast
import csv
import json
import re
import sys
from pathlib import Path


SCALAR_COLUMNS = ["days", "annotation_plan", "reference_information", "level"]

CATEGORY_COLUMNS = [
    "global_reasoning",
    "plan_verification",
    "dependency_impact",
    "constraint_compliance",
    "environmental_evidence",
    "counterfactual_intervention",
    "hidden_assumption",
]


def normalize(name: str) -> str:
    """Canonical form of a header name for tolerant matching."""
    return re.sub(r"[\s_\-]+", "_", name.strip().lower())


def resolve_columns(header, wanted):
    """Map each wanted column name to the actual header name in the file."""
    lookup = {normalize(h): h for h in header if h is not None}
    found, missing = {}, []
    for name in wanted:
        actual = lookup.get(normalize(name))
        if actual is None:
            missing.append(name)
        else:
            found[name] = actual
    return found, missing


def parse_cell(raw):
    """
    Convert a raw cell string into the most structured value possible.

    Returns (value, ok). ok is False only when the cell looked like a
    JSON container but could not be parsed by either parser.
    """
    if raw is None:
        return None, True
    text = raw.strip()
    if not text:
        return None, True

    if text[0] in "[{":
        try:
            return json.loads(text), True
        except json.JSONDecodeError:
            pass
        try:
            # Fallback for Python-repr style cells: single quotes, None, True
            return ast.literal_eval(text), True
        except (ValueError, SyntaxError):
            return text, False

    if re.fullmatch(r"-?\d+", text):
        return int(text), True
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text), True
    return text, True


def extract(tsv_path: Path, expected_count=None):
    # JSON-heavy cells easily exceed csv's default 128 KB field limit.
    # 2**31 - 1 avoids the OverflowError sys.maxsize triggers on Windows.
    csv.field_size_limit(2**31 - 1)

    records, warnings = {}, []

    # utf-8-sig strips a BOM if present; newline="" lets csv handle
    # quoted cells that contain line breaks.
    with tsv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        header = reader.fieldnames or []

        found, missing = resolve_columns(header, SCALAR_COLUMNS + CATEGORY_COLUMNS)
        if missing:
            warnings.append(f"Columns not found in header: {missing}")
            warnings.append(f"Available columns: {header}")

        for row_num, row in enumerate(reader, start=1):
            if None in row:  # more fields than header columns
                warnings.append(
                    f"Row {row_num}: has extra fields; possible unescaped tab in a cell"
                )

            record = {}
            for out_name, src_name in found.items():
                value, ok = parse_cell(row.get(src_name))
                if not ok:
                    warnings.append(
                        f"Row {row_num}, '{out_name}': looked like JSON but failed to parse; kept as raw string"
                    )

                if out_name in CATEGORY_COLUMNS and value is not None:
                    if not isinstance(value, list):
                        warnings.append(
                            f"Row {row_num}, '{out_name}': expected a list, got {type(value).__name__}"
                        )
                    elif expected_count is not None and len(value) != expected_count:
                        warnings.append(
                            f"Row {row_num}, '{out_name}': {len(value)} entries (expected {expected_count})"
                        )

                record[out_name] = value

            records[str(row_num)] = record

    return records, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tsv", type=Path, help="Path to the input .tsv file")
    SCRIPT_DIR = Path(__file__).resolve().parent

    parser.add_argument("-o", "--output", type=Path,
                    default=SCRIPT_DIR / "output_3day.json",
                    help="Output JSON path (default: %(default)s)")
    parser.add_argument("--expected-count", type=int, default=None,
                        help="Warn when a category cell does not have exactly this many entries")
    args = parser.parse_args()

    records, warnings = extract(args.tsv, args.expected_count)

    with args.output.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(records)} rows to {args.output}")
    if warnings:
        print(f"\n{len(warnings)} warning(s):", file=sys.stderr)
        for w in warnings:
            print(f"  - {w}", file=sys.stderr)


if __name__ == "__main__":
    main()