"""Step 2. Data preparation: clean the registered dataset, split it 80/20 and save both parts.

Run: python -m src.prepare_data
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (FEATURES, PROCESSED, RAW_CSV, REGISTRATION, SEED, TARGET, TEST_SIZE,
                        sha256_of, standardise_columns)


def clean(frame):
    """Drop columns that are not needed, unusable rows and exact duplicates. Returns data and a log."""
    log = []
    extra = [c for c in frame.columns if c not in FEATURES + [TARGET]]
    frame = frame.drop(columns=extra)
    log.append({"step": "Unnecessary columns dropped", "removed": len(extra), "rows left": len(frame)})
    before = len(frame)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    log.append({"step": "Rows with missing or infinite values", "removed": before - len(frame), "rows left": len(frame)})
    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    log.append({"step": "Exact duplicate rows", "removed": before - len(frame), "rows left": len(frame)})
    return frame[FEATURES + [TARGET]], log


def main(raw=RAW_CSV, record_path=REGISTRATION, out=PROCESSED):
    # Stop if the file is not the one that was registered.
    record = json.loads(record_path.read_text())
    if sha256_of(raw) != record["sha256"]:
        raise ValueError("The dataset changed after it was registered. Run src.validate_data again.")

    data, log = clean(standardise_columns(pd.read_csv(raw)))
    # Stratify so that both parts keep the same share of faulty engines.
    train, test = train_test_split(data, test_size=TEST_SIZE, stratify=data[TARGET], random_state=SEED)
    shared = train.merge(test, on=FEATURES, how="inner")
    if len(shared):
        raise ValueError(f"{len(shared)} identical readings are in both train and test.")

    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, part in {"train.csv": train, "test.csv": test}.items():
        part.to_csv(out / name, index=False)
        files[name] = {"rows": len(part), "faulty_share": round(float(part[TARGET].mean()), 4),
                       "sha256": sha256_of(out / name)}
    manifest = {"source_sha256": record["sha256"], "seed": SEED, "test_size": TEST_SIZE,
                "cleaning": log, "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    main()
