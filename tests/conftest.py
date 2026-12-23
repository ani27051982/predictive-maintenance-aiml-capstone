"""A small, quick copy of the dataset, so the tests don't need the full training run."""
import json

import pandas as pd
import pytest

from src import config, prepare_data, validate_data


@pytest.fixture(scope="session")
def small_raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    path = folder / "engine_data.csv"
    pd.read_csv(config.RAW_CSV).sample(1500, random_state=1).to_csv(path, index=False)
    assert validate_data.main(path, folder / "record.json")
    return path


@pytest.fixture(scope="session")
def small_split(small_raw):
    out = small_raw.parent / "processed"
    prepare_data.main(small_raw, small_raw.parent / "record.json", out)
    return out


@pytest.fixture
def record(small_raw):
    return json.loads((small_raw.parent / "record.json").read_text())
