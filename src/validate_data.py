"""Step 1. Data registration: check the dataset, print a summary and save a registration record.

Run: python -m src.validate_data
"""
import json
import sys

import pandas as pd

from src.config import FEATURES, RAW_CSV, REGISTRATION, TARGET, sha256_of, standardise_columns


def check(frame):
    """Return every check with True (passed) or False (failed)."""
    expected = FEATURES + [TARGET]
    if not set(expected) <= set(frame.columns):
        return {"all 7 expected columns present": False}
    return {
        "all 7 expected columns present": True,
        "every sensor column is numeric": all(pd.api.types.is_numeric_dtype(frame[c]) for c in FEATURES),
        "target holds only 0 and 1": set(frame[TARGET].dropna().unique()) == {0, 1},
        "no missing values": not frame[expected].isna().any().any(),
        "at least 1,000 rows": len(frame) >= 1000,
    }


def main(path=RAW_CSV, record_path=REGISTRATION):
    frame = standardise_columns(pd.read_csv(path))
    checks = check(frame)
    passed = all(checks.values())
    print(f"DATASET VALIDATION SUMMARY\nFile           : {path.name}")
    print(f"Rows x columns : {frame.shape[0]:,} x {frame.shape[1]}")
    print(f"Duplicate rows : {frame.duplicated().sum()}")
    if passed:
        counts = frame[TARGET].value_counts()
        print(f"Target counts  : normal (0) = {counts[0]:,}, faulty (1) = {counts[1]:,}")
        print(frame[FEATURES].describe().T[["mean", "std", "min", "max"]].round(2).to_string())
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("RESULT:", "VALID" if passed else "INVALID")
    if passed:
        record = {"dataset": path.name, "rows": len(frame), "columns": frame.shape[1],
                  "size_bytes": path.stat().st_size, "sha256": sha256_of(path), "validation": "PASS"}
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        print("Registration record saved:", record_path.name)
    return passed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
