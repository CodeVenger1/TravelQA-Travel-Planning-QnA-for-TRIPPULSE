import ast
import asyncio
import json
import logging
from typing import Any, Dict, List, Optional
import pandas as pd

from qna_generator import run_batch_generation_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def parse_raw_field(val: Any) -> Any:
    # 1. Handle Pandas NaN values to prevent JSON serialization errors
    if pd.isna(val):
        return None
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except Exception:
        try:
            return ast.literal_eval(val)
        except Exception:
            # 2. CRITICAL FALLBACK: If it's just a normal string, return it as-is
            return val 

def convert_csv_row_to_payload(row: pd.Series, idx: int) -> dict:
    dates = parse_raw_field(row.get('date'))
    local_constraint = parse_raw_field(row.get('local_constraint'))
    annotation_plan = parse_raw_field(row.get('annotation_plan'))
    reference_info = parse_raw_field(row.get('reference_information'))

    return {
        # 3. Add a unique identifier so QA pairs can be mapped back to the dataset
        "trip_id": row.get('id', row.get('query_id', f"trip_row_{idx}")),
        "trip_context": {
            "origin": row.get('org', ''),
            "destination": row.get('dest', ''),
            "duration_days": row.get('days', 0),
            "dates": dates,
            "group": {
                "size": row.get('people_number', 1),
                "persona_description": row.get('persona', '')
            },
            "budget": {
                "cap": row.get('budget', 0),
                "currency": "USD"
            },
            "global_constraints": local_constraint
        },
        "itinerary": annotation_plan,
        "available_candidates": reference_info
    }

def load_payload_batch(csv_path: str, limit: Optional[int] = None) -> List[dict]:
    df = pd.read_csv(csv_path)
    if limit:
        df = df.head(limit)

    payload_batch = []
    for idx, row in df.iterrows():
        try:
            # Pass the index to ensure a fallback ID exists
            payload = convert_csv_row_to_payload(row, idx)
            payload_batch.append(payload)
        except Exception as e:
            logging.warning(f"Skipping row {idx} due to parsing error: {e}")

    logging.info(f"Successfully parsed {len(payload_batch)}/{len(df)} CSV rows into payload objects.")
    return payload_batch

if __name__ == "__main__":
    payload_batch = load_payload_batch("tripcraft_3day.csv", limit=10)
    asyncio.run(
        run_batch_generation_pipeline(
            input_itineraries=payload_batch,
            output_filepath="tripcraft_qna_v6.json",
            max_concurrency=1,
        )
    )