"""Guard-clause tests for src/config.py, src/utils.py and src/preparation_helpers.py."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config as project_config
from src import data_preparation as preparation
from src import preparation_helpers as helpers
from src import utils

ROOT = Path(__file__).resolve().parents[1]
PREPARATION_CONFIG = ROOT / "config" / "data_preparation_config.json"


@pytest.fixture(autouse=True)
def preparation_configuration():
    return preparation.load_configuration(PREPARATION_CONFIG)


def balanced_dataset(rows=40):
    positions = np.arange(rows, dtype=np.float64)
    dataframe = pd.DataFrame(
        {
            feature: positions + (index + 1) * 0.125
            for index, feature in enumerate(helpers.FEATURE_COLUMNS)
        }
    )
    dataframe[helpers.TARGET_COLUMN] = pd.Series([0, 1] * (rows // 2), dtype="int64")
    return dataframe


# ---------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------


def test_load_project_config_errors(tmp_path):
    assert "dataset" in project_config.load_project_config()

    with pytest.raises(project_config.ProjectConfigurationError, match="not found"):
        project_config.load_project_config(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(project_config.ProjectConfigurationError, match="Unable to load"):
        project_config.load_project_config(broken)

    listing = tmp_path / "list.json"
    listing.write_text("[]", encoding="utf-8")
    with pytest.raises(project_config.ProjectConfigurationError, match="JSON object"):
        project_config.load_project_config(listing)

    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({"project": {}}), encoding="utf-8")
    with pytest.raises(project_config.ProjectConfigurationError, match="Missing configuration"):
        project_config.load_project_config(partial)


def test_resolve_project_path(tmp_path, monkeypatch):
    assert project_config.resolve_project_path("data") == ROOT / "data"

    with pytest.raises(project_config.ProjectConfigurationError, match="Invalid relative"):
        project_config.resolve_project_path("../outside")

    (tmp_path / "escape").symlink_to(tmp_path.parent)
    monkeypatch.setattr(project_config, "PROJECT_ROOT", tmp_path)
    with pytest.raises(project_config.ProjectConfigurationError, match="escapes project root"):
        project_config.resolve_project_path("escape/file.csv")


def test_validate_configuration_reports_failed_checks(monkeypatch):
    assert project_config.validate_configuration() is True

    monkeypatch.setattr(project_config, "CV_FOLDS", 1)
    monkeypatch.setattr(project_config, "CLASSIFICATION_THRESHOLD", 1.5)

    with pytest.raises(project_config.ProjectConfigurationError) as raised:
        project_config.validate_configuration()

    assert str(raised.value) == (
        "Configuration validation failed: Valid cross-validation folds, "
        "Valid classification threshold"
    )


# ---------------------------------------------------------------------------
# utils.py
# ---------------------------------------------------------------------------


def test_format_duration_and_timer():
    assert utils.format_duration(1.234) == "1.23 seconds"
    assert utils.format_duration(-5) == "0.00 seconds"

    with utils.execution_timer("ok") as success:
        pass
    assert success["status"] == "SUCCESS"
    assert success["operation"] == "ok"
    assert success["duration_seconds"] >= 0
    assert "completed_at" in success

    with pytest.raises(KeyError):
        with utils.execution_timer("boom") as failure:
            raise KeyError("x")
    assert failure["status"] == "FAILED"


def test_logging_helpers(monkeypatch, capsys):
    with pytest.raises(project_config.ProjectConfigurationError, match="Invalid logging"):
        utils.configure_logging("VERBOSE")

    logger = utils.get_project_logger()
    monkeypatch.setattr(logger, "handlers", [])
    utils.log_message("sensor drift noted", level="warning")

    line = capsys.readouterr().err.strip()
    assert line.endswith("| WARNING  | sensor drift noted")


def test_path_and_directory_guards(tmp_path):
    assert utils.validate_safe_path("child.txt", tmp_path) == tmp_path / "child.txt"

    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(utils.ProjectFileError, match="not a directory"):
        utils.ensure_directory(blocker, tmp_path)

    with pytest.raises(ValueError, match="Chunk size"):
        utils.calculate_file_checksum(blocker, chunk_size=0)


def test_staged_write_removes_partial_destination(tmp_path, monkeypatch):
    destination = tmp_path / "report.txt"

    def failing_copy(source, output):
        output.write(b"partial")
        raise OSError("device full")

    monkeypatch.setattr(utils.shutil, "copyfileobj", failing_copy)

    with pytest.raises(OSError, match="device full"):
        utils.safe_write_text("content", destination, tmp_path)

    assert not destination.exists()
    assert not list(tmp_path.glob(".report_*"))


def test_json_serializer():
    stamp = datetime(2024, 1, 2, tzinfo=timezone.utc)
    payload = {
        "path": Path("a/b"),
        "array": np.array([1, 2]),
        "scalar": np.float64(0.5),
        "when": stamp,
    }

    assert json.loads(json.dumps(payload, default=utils.json_serializer)) == {
        "path": "a/b",
        "array": [1, 2],
        "scalar": 0.5,
        "when": "2024-01-02T00:00:00+00:00",
    }
    with pytest.raises(TypeError, match="Unsupported JSON type: set"):
        utils.json_serializer({1})


def test_ambiguous_column_aliases(monkeypatch):
    aliases = {
        column: list(values) for column, values in utils.COLUMN_ALIASES.items()
    }
    first, second = list(aliases)[:2]
    aliases[second].append(aliases[first][0])
    monkeypatch.setattr(utils, "COLUMN_ALIASES", aliases)

    with pytest.raises(project_config.ProjectConfigurationError, match="Ambiguous"):
        utils.build_column_alias_lookup()


def test_load_csv_dataset_guards(tmp_path):
    header_only = balanced_dataset(2).columns
    blank_header = tmp_path / "blank.csv"
    blank_header.write_text("\n1,2\n")
    with pytest.raises(utils.DatasetValidationError, match="header is missing"):
        utils.load_csv_dataset(blank_header)

    with_blank_lines = tmp_path / "blank_lines.csv"
    frame = balanced_dataset(4)
    with_blank_lines.write_text(
        ",".join(header_only)
        + "\n\n"
        + "\n".join(",".join(map(str, row)) for row in frame.to_numpy())
        + "\n"
    )
    loaded = utils.load_csv_dataset(with_blank_lines)
    assert len(loaded) == 4

    binary = tmp_path / "binary.csv"
    binary.write_bytes(b"a,b\n\xff\xfe,1\n")
    with pytest.raises(utils.DatasetValidationError, match="Unable to load CSV"):
        utils.load_csv_dataset(binary)


def test_quality_and_distribution_guards():
    frame = balanced_dataset(4)

    with pytest.raises(utils.DatasetValidationError, match="Missing sensor feature"):
        utils.generate_data_quality_summary(frame.drop(columns="Engine_RPM"))

    with pytest.raises(utils.DatasetValidationError, match="invalid target"):
        utils.calculate_class_distribution(frame.assign(Engine_Condition=7))

    result = utils.validate_dataset(frame.drop(columns="Fuel_Pressure"))
    assert result["valid"] is False


# ---------------------------------------------------------------------------
# preparation_helpers.py
# ---------------------------------------------------------------------------


def configured_copy(**schema_changes):
    configuration = json.loads(PREPARATION_CONFIG.read_text(encoding="utf-8"))
    configuration["schema"].update(schema_changes)
    return configuration


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"expected_columns": ["a"]}, "Invalid canonical schema"),
        ({"valid_target_values": [0, 2]}, "binary target values"),
    ],
)
def test_configure_preparation_rejects_invalid_schema(changes, match):
    with pytest.raises(helpers.ProjectConfigurationError, match=match):
        helpers.configure_preparation(configured_copy(**changes))


def test_configure_preparation_rejects_feature_count_and_duplicates():
    features = ["a", "b", "c", "d", "e"]
    with pytest.raises(helpers.ProjectConfigurationError, match="six registered"):
        helpers.configure_preparation(
            configured_copy(
                feature_columns=features, expected_columns=features + ["Engine_Condition"]
            )
        )

    duplicated = ["a", "a", "b", "c", "d", "e"]
    with pytest.raises(helpers.ProjectConfigurationError, match="Duplicate canonical"):
        helpers.configure_preparation(
            configured_copy(
                feature_columns=duplicated,
                expected_columns=duplicated + ["Engine_Condition"],
            )
        )


def test_file_and_schema_guards(tmp_path):
    with pytest.raises(FileNotFoundError):
        helpers.validate_file_exists(tmp_path / "missing.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(helpers.DatasetValidationError, match="Empty file"):
        helpers.validate_file_exists(empty)
    assert helpers.validate_file_exists(empty, require_nonempty=False) == empty

    frame = balanced_dataset(4)
    with pytest.raises(TypeError):
        helpers.validate_preparation_schema(frame.to_numpy())
    with pytest.raises(helpers.DatasetValidationError, match="is empty"):
        helpers.validate_preparation_schema(frame.iloc[:0])
    with pytest.raises(helpers.DatasetValidationError, match="Duplicate dataset columns"):
        helpers.validate_preparation_schema(pd.concat([frame, frame[["Engine_RPM"]]], axis=1))
    with pytest.raises(helpers.DatasetValidationError, match="ordering is incorrect"):
        helpers.validate_preparation_schema(frame[frame.columns[::-1]])


def test_series_normalization_guards(monkeypatch):
    with pytest.raises(TypeError, match="pandas Series"):
        helpers.normalize_preparation_sensor_series([1.0])

    with pytest.raises(TypeError, match="Target input"):
        helpers.normalize_preparation_target([0, 1])
    with pytest.raises(helpers.DatasetValidationError, match="Target series is empty"):
        helpers.normalize_preparation_target(pd.Series([], dtype="int64"))
    with pytest.raises(helpers.DatasetValidationError, match="Boolean target"):
        helpers.normalize_preparation_target(pd.Series([True, False], dtype=object))

    real_isna = pd.Series.isna

    def inconsistent_isna(self):
        result = real_isna(self)
        return result if len(result) != 3 else result | True

    monkeypatch.setattr(pd.Series, "isna", inconsistent_isna)
    with pytest.raises(helpers.DatasetValidationError, match="do not reconcile"):
        helpers.normalize_preparation_sensor_series(pd.Series([1.0, 2.0, 3.0]))


def test_feature_group_guards():
    frame = balanced_dataset(4)
    features = frame[helpers.FEATURE_COLUMNS]

    with pytest.raises(TypeError):
        helpers.generate_preparation_feature_group_ids(features.to_numpy())
    with pytest.raises(helpers.DatasetValidationError, match="canonical feature order"):
        helpers.generate_preparation_feature_group_ids(features[features.columns[::-1]])
    with pytest.raises(helpers.DatasetValidationError, match="Infinite values"):
        helpers.generate_preparation_feature_group_ids(features.assign(Engine_RPM=np.inf))


def test_percentage_and_class_distribution():
    assert helpers.calculate_preparation_percentage(1, 4) == 25.0
    assert helpers.calculate_preparation_percentage(0, 0) == 0.0
    with pytest.raises(ValueError, match="finite"):
        helpers.calculate_preparation_percentage(float("nan"), 1)
    with pytest.raises(ValueError, match="negative"):
        helpers.calculate_preparation_percentage(-1, 1)
    with pytest.raises(ValueError, match="zero denominator"):
        helpers.calculate_preparation_percentage(1, 0)

    summary = helpers.summarize_preparation_class_distribution(
        pd.Series([0, 0, 0, 1]), "train"
    )
    assert summary.to_dict("records") == [
        {
            "Dataset": "train",
            "Class": 0,
            "Engine Condition": "Normal",
            "Observation Count": 3,
            "Percentage": 75.0,
        },
        {
            "Dataset": "train",
            "Class": 1,
            "Engine Condition": "Faulty",
            "Observation Count": 1,
            "Percentage": 25.0,
        },
    ]


def unique_groups(count):
    return pd.Series([f"G{index}" for index in range(count)], dtype="object")


def test_partition_input_guards(preparation_configuration):
    split = preparation_configuration["split"]
    target = pd.Series([0, 1] * 20)

    with pytest.raises(helpers.DatasetValidationError, match="lengths differ"):
        helpers.create_preparation_partition_indices(target, unique_groups(39), split)

    groups = unique_groups(40)
    groups[0] = None
    with pytest.raises(helpers.DatasetValidationError, match="missing values"):
        helpers.create_preparation_partition_indices(target, groups, split)

    groups = unique_groups(40)
    groups[0] = "  "
    with pytest.raises(helpers.DatasetValidationError, match="Invalid feature-group"):
        helpers.create_preparation_partition_indices(target, groups, split)

    with pytest.raises(helpers.DatasetValidationError, match="Insufficient class"):
        helpers.create_preparation_partition_indices(
            pd.Series([0] * 39 + [1]), groups.fillna("x").replace("  ", "G0b"), split
        )

    tiny = {**split, "minimum_observations_per_class": 1, "test_fraction": 0.01}
    with pytest.raises(helpers.DatasetValidationError, match="cannot represent both"):
        helpers.create_preparation_partition_indices(
            pd.Series([0, 1, 0, 1]), unique_groups(4), tiny
        )


def test_partition_random_split_failure(preparation_configuration, monkeypatch):
    def failing_split(*args, **kwargs):
        raise ValueError("cannot stratify")

    monkeypatch.setattr(helpers, "train_test_split", failing_split)

    with pytest.raises(helpers.DatasetValidationError, match="cannot stratify"):
        helpers.create_preparation_partition_indices(
            pd.Series([0, 1] * 20), unique_groups(40), preparation_configuration["split"]
        )


def repeated_groups(pairs=20):
    target = pd.Series(np.repeat([0, 1] * (pairs // 2), 2), dtype="int64")
    groups = pd.Series(np.repeat([f"GROUP-{i}" for i in range(pairs)], 2), dtype=object)
    return target, groups


def test_group_aware_configuration_guards(preparation_configuration, monkeypatch):
    split = preparation_configuration["split"]
    target, groups = repeated_groups()

    with pytest.raises(helpers.DatasetValidationError, match="require group-aware"):
        helpers.create_preparation_partition_indices(
            target, groups, {**split, "enable_group_aware_fallback": False}
        )

    with pytest.raises(helpers.ProjectConfigurationError, match="Invalid group-aware"):
        helpers.create_preparation_partition_indices(
            target, groups, {**split, "group_aware_candidate_repeats": 0}
        )

    # Every normal observation shares one feature vector, so no fold
    # can hold out an independent normal group.
    skewed_target = pd.Series([0] * 20 + [1] * 20)
    skewed_groups = pd.Series(["A"] * 20 + ["B"] * 10 + ["C"] * 10, dtype=object)
    with pytest.raises(helpers.DatasetValidationError, match="Insufficient independent"):
        helpers.create_preparation_partition_indices(skewed_target, skewed_groups, split)

    monkeypatch.delitem(helpers.__dict__, "StratifiedGroupKFold")
    with pytest.raises(helpers.ProjectConfigurationError, match="StratifiedGroupKFold"):
        helpers.create_preparation_partition_indices(target, groups, split)


class ScriptedGroupKFold:
    """Group splitter yielding prepared candidate folds."""

    folds = []

    def __init__(self, n_splits, shuffle, random_state):
        self.n_splits = n_splits

    def split(self, X, y, groups):
        yield from self.folds


def test_group_aware_candidates_are_filtered(preparation_configuration, monkeypatch):
    target, groups = repeated_groups()
    everything = np.arange(len(target))
    zeros = np.flatnonzero(target.eq(0).to_numpy())
    ScriptedGroupKFold.folds = [
        (everything, np.array([], dtype=int)),  # empty holdout
        (everything[zeros], np.flatnonzero(target.eq(1).to_numpy())),  # one class
        (everything[:-1], everything[-2:]),  # shared group
    ]
    monkeypatch.setattr(helpers, "StratifiedGroupKFold", ScriptedGroupKFold)
    split = {
        **preparation_configuration["split"],
        "group_aware_candidate_repeats": 1,
    }

    with pytest.raises(helpers.DatasetValidationError, match="No group-aware partition"):
        helpers.create_preparation_partition_indices(target, groups, split)


@pytest.mark.parametrize(
    ("train", "test", "match"),
    [
        ([0, 0, 1, 2], [3], "Duplicate positions"),
        ([0, 1, 2], [2, 3], "positions overlap"),
        ([0, 1], [3], "do not cover"),
    ],
)
def test_selected_partition_validation(
    preparation_configuration, monkeypatch, train, test, match
):
    target = pd.Series([0, 1, 0, 1])
    monkeypatch.setattr(
        helpers,
        "train_test_split",
        lambda positions, **kwargs: (np.array(train), np.array(test)),
    )
    split = {
        **preparation_configuration["split"],
        "minimum_observations_per_class": 1,
        "test_fraction": 0.5,
        "training_fraction": 0.5,
    }

    with pytest.raises(helpers.DatasetValidationError, match=match):
        helpers.create_preparation_partition_indices(target, unique_groups(4), split)


def test_selected_partition_requires_both_classes(preparation_configuration, monkeypatch):
    split = {
        **preparation_configuration["split"],
        "minimum_observations_per_class": 1,
        "test_fraction": 0.5,
        "training_fraction": 0.5,
    }
    monkeypatch.setattr(
        helpers,
        "train_test_split",
        lambda positions, **kwargs: (np.array([0, 2]), np.array([1, 3])),
    )
    with pytest.raises(helpers.DatasetValidationError, match="Both classes"):
        helpers.create_preparation_partition_indices(
            pd.Series([0, 1, 0, 1]), unique_groups(4), split
        )


@pytest.mark.parametrize(
    ("identifiers", "match"),
    [
        ([1, None], "missing values"),
        ([1, np.inf], "must be finite"),
        ([1, 1.5], "must be integral"),
        ([1, -1], "cannot be negative"),
    ],
)
def test_partition_fingerprint_identifier_guards(identifiers, match):
    with pytest.raises(helpers.DatasetValidationError, match=match):
        helpers.calculate_preparation_partition_fingerprint(identifiers)


def write_text(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_persisted_dataset_guards(tmp_path, monkeypatch):
    header = ",".join(helpers.EXPECTED_COLUMNS)
    row = ",".join(["1"] * 6 + ["0"])

    with pytest.raises(helpers.DatasetValidationError, match="Empty file"):
        helpers.load_preparation_persisted_dataset(write_text(tmp_path / "e.csv", ""))
    monkeypatch.setattr(helpers, "validate_file_exists", lambda path, **kw: Path(path))
    with pytest.raises(helpers.DatasetValidationError, match="Persisted dataset is empty"):
        helpers.load_preparation_persisted_dataset(write_text(tmp_path / "e.csv", ""))
    monkeypatch.undo()

    with pytest.raises(helpers.DatasetValidationError, match="header mismatch"):
        helpers.load_preparation_persisted_dataset(
            write_text(tmp_path / "h.csv", "a,b\n1,2\n")
        )
    with pytest.raises(helpers.DatasetValidationError, match="Malformed persisted"):
        helpers.load_preparation_persisted_dataset(
            write_text(tmp_path / "m.csv", f"{header}\n1,2\n")
        )
    with pytest.raises(helpers.DatasetValidationError, match="infinite sensor"):
        helpers.load_preparation_persisted_dataset(
            write_text(tmp_path / "i.csv", f"{header}\ninf,{row[2:]}\n")
        )
    with pytest.raises(helpers.DatasetValidationError):
        helpers.load_preparation_persisted_dataset(
            write_text(tmp_path / "t.csv", f"{header}\n{row[:-1]}x\n")
        )


def test_roundtrip_verification_detects_changes(monkeypatch):
    original = balanced_dataset(4)

    with pytest.raises(helpers.ArtifactIntegrityError):
        helpers.verify_preparation_dataset_roundtrip(
            original, original.assign(Engine_RPM=original["Engine_RPM"] + 1e-9)
        )

    calls = iter(["a", "b"])
    monkeypatch.setattr(
        helpers,
        "generate_preparation_feature_group_ids",
        lambda frame: pd.Series([next(calls)] * len(frame)),
    )
    with pytest.raises(helpers.ArtifactIntegrityError, match="fingerprints changed"):
        helpers.verify_preparation_dataset_roundtrip(original, original.copy())
