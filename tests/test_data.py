"""Data registration and preparation."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config, prepare_data, validate_data


@pytest.fixture
def frame(small_raw):
    return config.standardise_columns(pd.read_csv(small_raw))


def test_registered_dataset_is_the_expected_one():
    data = config.standardise_columns(pd.read_csv(config.RAW_CSV))
    assert list(data.columns) == config.FEATURES + [config.TARGET]
    assert len(data) == 19535 and all(validate_data.check(data).values())


def test_record_holds_the_fingerprint(small_raw, record):
    assert record["sha256"] == config.sha256_of(small_raw) and record["rows"] == 1500


@pytest.mark.parametrize("damage, failed", [
    (lambda d: d.drop(columns="Fuel_Pressure"), "all 7 expected columns present"),
    (lambda d: d.assign(Engine_RPM="fast"), "every sensor column is numeric"),
    (lambda d: d.assign(Engine_Condition=2), "target holds only 0 and 1"),
    (lambda d: d.assign(Fuel_Pressure=np.nan), "no missing values"),
    (lambda d: d.head(10), "at least 1,000 rows")])
def test_damaged_data_fails_the_right_check(frame, damage, failed):
    assert validate_data.check(damage(frame))[failed] is False


def test_invalid_file_is_not_registered(frame, tmp_path):
    path = tmp_path / "bad.csv"
    frame.head(5).to_csv(path, index=False)
    assert validate_data.main(path, tmp_path / "record.json") is False
    assert not (tmp_path / "record.json").exists()


def test_cleaning_removes_what_it_should(frame):
    dirty = pd.concat([frame, frame.head(3)], ignore_index=True).assign(row_number=1)
    dirty.loc[10, "Fuel_Pressure"] = np.inf
    dirty.loc[11, "Engine_RPM"] = np.nan
    cleaned, log = prepare_data.clean(dirty)
    assert list(cleaned.columns) == config.FEATURES + [config.TARGET]
    assert [step["removed"] for step in log] == [1, 2, 3]


def test_split_is_stratified_and_leak_free(small_split):
    train, test = pd.read_csv(small_split / "train.csv"), pd.read_csv(small_split / "test.csv")
    assert (len(train), len(test)) == (1200, 300)
    assert abs(train[config.TARGET].mean() - test[config.TARGET].mean()) < 0.01
    assert train.merge(test, on=config.FEATURES).empty


def test_changed_dataset_stops_the_run(small_raw, tmp_path):
    (tmp_path / "record.json").write_text(json.dumps({"sha256": "something else"}))
    with pytest.raises(ValueError, match="changed after it was registered"):
        prepare_data.main(small_raw, tmp_path / "record.json", tmp_path)


def test_reading_shared_by_both_parts_stops_the_run(frame, tmp_path):
    # The same readings with both labels are not duplicates, but would leak from train to test.
    twins = pd.concat([frame, frame.assign(Engine_Condition=1 - frame[config.TARGET])])
    twins.to_csv(tmp_path / "twins.csv", index=False)
    (tmp_path / "record.json").write_text(json.dumps({"sha256": config.sha256_of(tmp_path / "twins.csv")}))
    with pytest.raises(ValueError, match="both train and test"):
        prepare_data.main(tmp_path / "twins.csv", tmp_path / "record.json", tmp_path)
