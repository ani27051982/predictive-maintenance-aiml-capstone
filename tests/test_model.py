"""Model training and evaluation, on small settings that finish quickly."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src import config, evaluate_model, train_model

QUICK = {
    train_model.BASELINE: (DummyClassifier(), {"strategy": ["most_frequent"]}),
    "Random Forest": (RandomForestClassifier(random_state=1), {"n_estimators": [10], "max_depth": [3, 5]}),
    "XGBoost": (XGBClassifier(n_jobs=1), {"n_estimators": [2], "max_depth": [1], "learning_rate": [0.01]})}


@pytest.fixture(scope="module")
def run(small_split, tmp_path_factory):
    """Train and evaluate in a separate folder, so the real model is never touched."""
    folder = tmp_path_factory.mktemp("run")
    with pytest.MonkeyPatch.context() as patch:
        for module in (train_model, evaluate_model):
            patch.setattr(module, "MODEL_FILE", folder / "models" / "best_model.joblib")
            patch.setattr(module, "REPORTS", folder / "reports")
        patch.setattr(train_model, "METADATA_FILE", folder / "models" / "best_model_metadata.json")
        patch.setattr(train_model, "MLFLOW_DB", folder / "mlruns" / "mlflow.db")
        patch.setattr(evaluate_model, "FIGURES", folder / "figures")
        details = train_model.main(small_split, QUICK)
        results = evaluate_model.main(small_split, explained_rows=40)
    return folder, details, results


def test_every_trial_is_logged(run):
    folder, details, _ = run
    trials = pd.read_csv(folder / "reports" / "tuning_trials.csv")
    assert len(trials) == details["trials"] == 4 and details["mlflow_runs"] == 7


def test_best_model_is_chosen_by_cross_validation(run):
    folder, details, _ = run
    table = pd.read_csv(folder / "reports" / "model_comparison.csv")
    assert details["model"] == table.sort_values("cv_macro_f1").iloc[-1]["model"] != train_model.BASELINE


def test_saved_model_loads_and_predicts(run, small_split):
    folder, details, _ = run
    model = joblib.load(folder / "models" / "best_model.joblib")
    X, _ = train_model.load_split("test.csv", small_split)
    assert details["model_sha256"] == config.sha256_of(folder / "models" / "best_model.joblib")
    assert set(model.predict(X)) <= {0, 1}


def test_changed_split_is_refused(small_split, tmp_path):
    for name in ("manifest.json", "test.csv"):
        (tmp_path / name).write_text((small_split / name).read_text())
    with open(tmp_path / "test.csv", "a") as file:
        file.write("1,1,1,1,1,1,1\n")
    with pytest.raises(ValueError, match="does not match its manifest"):
        train_model.load_split("test.csv", tmp_path)


def test_all_six_algorithms_are_tuned():
    grids = train_model.model_grids(pd.Series([0, 1, 1]))
    trials = {name: int(np.prod([len(v) for v in grid.values()])) for name, (_, grid) in grids.items()}
    assert set(trials) - {train_model.BASELINE} == {"Decision Tree", "Bagging", "Random Forest", "AdaBoost",
                                                    "Gradient Boosting", "XGBoost"}
    assert sum(trials.values()) == 74


def test_evaluation_adds_up(run):
    folder, _, results = run
    assert sum(results["confusion"].values()) == results["test_rows"] == 300
    assert sum(band["engines"] for band in results["risk_bands"]) == 300
    assert results["ranking"][-1]["faults_found"] == 1
    assert json.loads((folder / "reports" / "evaluation.json").read_text()) == results
    assert len(list((folder / "figures").glob("*.png"))) == 5


def test_cost_of_known_decisions():
    y, probability = np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1])
    # One fault of two is missed (cost 5) and one healthy engine of two is flagged (cost 1).
    assert evaluate_model.cost_per_1000(y, probability, 0.5, 5) == 1000 * (0.5 * 0.5 * 5 + 0.5 * 0.5)
    assert evaluate_model.cost_per_1000(y, probability, 0.0, 5) == 500       # inspect every engine
    assert evaluate_model.cost_per_1000(y, probability, 1.0, 5, 0.1) == 500  # inspect none
