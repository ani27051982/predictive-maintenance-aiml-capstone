"""Step 3. Model building: tune six models, log every trial in MLflow and save the best one.

In the GitHub workflow, data/processed/ arrives as the downloaded "prepared-data" artifact.
Run: python -m src.train_model
"""
import json
import os
import time

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")      # quieter console
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")     # send no usage data

import joblib
import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (EXPERIMENT, FEATURES, METADATA_FILE, MLFLOW_DB, MODEL_FILE, PROCESSED, REPORTS,
                        SEED, TARGET, sha256_of)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy", "faulty_recall": "recall", "roc_auc": "roc_auc"}
BASELINE = "Dummy (baseline)"


def load_split(name, folder=PROCESSED):
    """Load one part of the artifact after checking that its fingerprint matches the manifest."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if sha256_of(folder / name) != manifest["files"][name]["sha256"]:
        raise ValueError(f"{name} does not match its manifest.")
    part = pd.read_csv(folder / name)
    return part[FEATURES], part[TARGET]


def model_grids(y_train):
    """The six algorithms named in the brief, plus a baseline, with the settings to try."""
    balance = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        BASELINE: (DummyClassifier(), {"strategy": ["most_frequent"]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {
            "max_depth": [4, 6, 8, 12], "min_samples_leaf": [10, 50], "class_weight": [None, "balanced"]}),
        "Bagging": (BaggingClassifier(random_state=SEED), {
            "n_estimators": [50, 100], "max_samples": [0.5, 1.0], "max_features": [0.7, 1.0]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED), {
            "n_estimators": [150, 300], "max_depth": [None, 10], "min_samples_leaf": [5, 10],
            "max_features": ["sqrt", "log2"], "min_samples_split": [10], "class_weight": ["balanced_subsample"]}),
        "AdaBoost": (AdaBoostClassifier(random_state=SEED), {
            "n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.1, 0.5]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED), {
            "n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]}),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss", tree_method="hist"), {
            "n_estimators": [200, 400], "learning_rate": [0.03, 0.1], "max_depth": [3, 5],
            "scale_pos_weight": [1.0, balance]}),
    }


def scores(model, X, y):
    """Results on data the model has not seen."""
    predicted, probability = model.predict(X), model.predict_proba(X)[:, 1]
    return {"test_macro_f1": f1_score(y, predicted, average="macro"),
            "test_accuracy": accuracy_score(y, predicted),
            "test_faulty_recall": recall_score(y, predicted),
            "test_faulty_precision": precision_score(y, predicted, zero_division=0),
            "test_roc_auc": roc_auc_score(y, probability)}


def tune(name, estimator, grid, train, test):
    """Try every setting with 5-fold cross-validation. Each trial becomes one MLflow run."""
    started = time.time()
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
    search = GridSearchCV(pipeline, {f"model__{k}": v for k, v in grid.items()}, scoring=SCORING,
                          refit="macro_f1", cv=CV, n_jobs=-1, return_train_score=True)
    search.fit(*train)
    table, trials = pd.DataFrame(search.cv_results_), []
    with mlflow.start_run(run_name=name) as parent:
        for number, row in table.iterrows():
            settings = {k: row[f"param_model__{k}"] for k in grid}
            result = {f"cv_{s}": float(row[f"mean_test_{s}"]) for s in SCORING}
            result |= {"cv_macro_f1_std": float(row["std_test_macro_f1"]),
                       "train_macro_f1": float(row["mean_train_macro_f1"])}
            with mlflow.start_run(run_name=f"{name} | trial {number + 1}", nested=True):
                mlflow.log_params(settings)
                mlflow.log_metrics(result)
            trials.append({"model": name, "trial": number + 1, "settings": json.dumps(settings, default=str), **result})
        best = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
        result = {k: v for k, v in trials[search.best_index_].items() if k.startswith(("cv_", "train_"))}
        result |= scores(search.best_estimator_, *test)
        mlflow.log_params({"model": name, "trials": len(trials), **{f"best_{k}": v for k, v in best.items()}})
        mlflow.log_metrics(result)
    summary = {"model": name, "trials": len(trials), **result, "seconds": round(time.time() - started, 1),
               "best_settings": best, "mlflow_run_id": parent.info.run_id}
    print(f"{name:<18} {len(trials):>2} trials  CV macro F1 {result['cv_macro_f1']:.4f}  "
          f"test macro F1 {result['test_macro_f1']:.4f}  ({summary['seconds']:.0f}s)", flush=True)
    return summary, search.best_estimator_, trials


def main(folder=PROCESSED, grids=None):
    train, test = load_split("train.csv", folder), load_split("test.csv", folder)
    MLFLOW_DB.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")
    mlflow.set_experiment(EXPERIMENT)

    summaries, models, trials = [], {}, []
    for name, (estimator, grid) in (grids or model_grids(train[1])).items():
        summary, models[name], tried = tune(name, estimator, grid, train, test)
        summaries.append(summary)
        trials += tried

    # The choice uses cross-validation on the training data only. The test set never decides.
    table = pd.DataFrame(summaries).sort_values("cv_macro_f1", ascending=False)
    winner = table[table["model"] != BASELINE].iloc[0]
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[winner["model"]], MODEL_FILE, compress=3)
    table.drop(columns=["best_settings", "mlflow_run_id", "seconds"]).to_csv(
        REPORTS / "model_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(trials).to_csv(REPORTS / "tuning_trials.csv", index=False, float_format="%.4f")
    metrics = [c for c in table.columns if c.startswith(("cv_", "train_", "test_"))]
    metadata = {
        "model": winner["model"], "settings": winner["best_settings"], "chosen_by": "highest cross-validated macro F1",
        "metrics": {k: round(float(winner[k]), 4) for k in metrics},
        "features": FEATURES, "typical_reading": train[0].median().round(4).to_dict(),
        "training_range": {c: [float(train[0][c].min()), float(train[0][c].max())] for c in FEATURES},
        "train_rows": len(train[0]), "test_rows": len(test[0]), "trials": len(trials),
        "mlflow_runs": len(trials) + len(summaries), "model_sha256": sha256_of(MODEL_FILE)}
    METADATA_FILE.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {winner['model']} ({MODEL_FILE.stat().st_size / 1e6:.1f} MB), {metadata['mlflow_runs']} MLflow runs")
    return metadata


if __name__ == "__main__":
    main()
