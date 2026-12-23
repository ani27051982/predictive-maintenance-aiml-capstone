"""Step 4. Model evaluation: test results, alert level, ranking, explanations and error analysis.

Run: python -m src.evaluate_model
"""
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (brier_score_loss, classification_report, confusion_matrix, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import cross_val_predict
from xgboost import XGBClassifier

from src.config import (FALSE_ALARM_COST, FEATURES, FIGURES, MISSED_FAULT_COST, MODEL_FILE, PROCESSED,
                        REPORTS, SEED)
from src.style import FAULTY, LABELS, NAMES, NEUTRAL, NORMAL, SECOND, WIDTH, use_style
from src.train_model import CV, load_split

LEVELS = np.round(np.arange(0.05, 0.96, 0.01), 2)      # alert levels to compare
BANDS = {"Lower": (0.0, 0.5), "Medium": (0.5, 0.7), "High": (0.7, 1.01)}


def cost_per_1000(y, probability, level, cost_ratio, faulty_share=None):
    """Cost for 1,000 engines, in units of one false alarm. faulty_share re-weights to another fleet."""
    y, alert = np.asarray(y), np.asarray(probability) >= level
    missed = (~alert[y == 1]).mean()
    false_alarm = alert[y == 0].mean()
    share = y.mean() if faulty_share is None else faulty_share
    return 1000 * (share * missed * cost_ratio + (1 - share) * false_alarm)


def alert_levels(y_train, cv_probability, y_test, probability):
    """Cheapest alert level per scenario. Chosen on the training data, then measured on the test data."""
    rows = []
    for share in (round(float(np.mean(y_train)), 4), 0.30, 0.10):
        for ratio in (1, 2, MISSED_FAULT_COST, 10):
            costs = [cost_per_1000(y_train, cv_probability, t, ratio, share) for t in LEVELS]
            level = float(LEVELS[int(np.argmin(costs))])
            alert = probability >= level
            rows.append({"faulty_share": share, "missed_fault_cost": ratio, "alert_level": level,
                         "faults_caught": alert[y_test == 1].mean(), "healthy_flagged": alert[y_test == 0].mean(),
                         "cost_model": cost_per_1000(y_test, probability, level, ratio, share),
                         "cost_inspect_all": 1000 * (1 - share) * FALSE_ALARM_COST,
                         "cost_inspect_none": 1000 * share * ratio})
    return pd.DataFrame(rows)


def ranking(y, probability):
    """If only part of the fleet can be inspected, how many real faults do the riskiest engines hold?"""
    order = np.argsort(-probability)
    y_sorted = np.asarray(y)[order]
    rows = []
    for share in (0.1, 0.2, 0.3, 0.4, 0.5, 1.0):
        top = y_sorted[: int(round(share * len(y_sorted)))]
        rows.append({"inspected": share, "engines": len(top), "really_faulty": top.mean(),
                     "faults_found": top.sum() / y_sorted.sum()})
    return pd.DataFrame(rows)


def risk_bands(y, probability):
    """Share of engines that really were faulty in each risk band shown by the app."""
    rows = []
    for name, (low, high) in BANDS.items():
        inside = (probability >= low) & (probability < high)
        rows.append({"band": name, "from": low, "to": min(high, 1.0), "engines": int(inside.sum()),
                     "really_faulty": float(np.asarray(y)[inside].mean())})
    return pd.DataFrame(rows)


def error_profile(X, y, predicted):
    """Average readings of caught and missed faults, and of cleared and falsely flagged engines."""
    group = np.select([(y == 1) & (predicted == 1), (y == 1) & (predicted == 0), (y == 0) & (predicted == 0)],
                      ["Faults caught", "Faults missed", "Healthy, cleared"], "Healthy, flagged")
    return X.groupby(group).mean().assign(engines=pd.Series(group).value_counts())


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def draw(y, probability, matrix, xgb_probability, bands, rank, levels, values, X_shown):
    """The evaluation charts. Titles and figure numbers are written under each figure in the report."""
    use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained")
    left.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 1.25)
    for (row, col), value in np.ndenumerate(matrix):
        left.text(col, row, f"{value:,}", ha="center", va="center", fontsize=13, fontweight="bold",
                  color="white" if value > matrix.max() * 0.7 else "black")
    left.set(xticks=[0, 1], yticks=[0, 1], xticklabels=LABELS.values(), yticklabels=LABELS.values(),
             xlabel="Model says", ylabel="Really is", title="Confusion matrix (engines)")
    left.grid(False)
    fpr, tpr, _ = roc_curve(y, probability)
    right.plot(fpr, tpr, color=FAULTY, lw=2, label=f"Model (area {roc_auc_score(y, probability):.3f})")
    right.plot([0, 1], [0, 1], "--", color=NEUTRAL, lw=1, label="Guessing (area 0.500)")
    right.set(xlabel="Share of healthy engines flagged", ylabel="Share of faults caught", title="ROC curve")
    right.legend(loc="lower right")
    save(fig, "test_results")

    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    shown = rank[rank["inspected"] < 1]
    bars = left.bar([f"{s:.0%}" for s in shown["inspected"]], shown["really_faulty"] * 100, color=FAULTY)
    left.bar_label(bars, fmt="%.0f%%", padding=2)
    left.axhline(np.mean(y) * 100, color="black", ls="--", lw=1.2, label=f"Picked at random: {np.mean(y):.0%}")
    left.legend(loc="lower center", frameon=True, framealpha=1)
    left.set(xlabel="Share of fleet inspected, riskiest first", ylabel="Really faulty (%)", ylim=(0, 105),
             title="Riskiest engines first")
    bars = right.bar(bands["band"], bands["really_faulty"] * 100, color=[SECOND, "#E3A857", FAULTY])
    right.bar_label(bars, fmt="%.0f%%", padding=2)
    right.set(xlabel="Risk band shown in the app", ylabel="Really faulty (%)", ylim=(0, 105), title="Risk bands")
    save(fig, "ranking_and_bands")

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2), layout="constrained", sharey=True)
    for ax, share in zip(axes, (levels["faulty_share"].max(), 0.10)):
        for ratio, colour, style in ((1, SECOND, "-"), (MISSED_FAULT_COST, FAULTY, "-")):
            costs = [cost_per_1000(y, probability, t, ratio, share) for t in LEVELS]
            ax.plot(LEVELS, costs, style, color=colour, lw=2, label=f"Missed fault costs {ratio}x")
        ax.axhline(1000 * (1 - share), color=NEUTRAL, ls="--", lw=1.2, label="Inspect every engine")
        ax.set(xlabel="Alert level", ylim=(0, 1500), title=f"{share:.0%} of engines faulty")
    axes[0].set_ylabel("Cost per 1,000 engines\n(1 = one false alarm)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=3)
    save(fig, "alert_level_cost")

    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color=NEUTRAL, lw=1, label="Perfect match")
    for name, p, colour in (("Random Forest", probability, FAULTY), ("XGBoost", xgb_probability, NORMAL)):
        real, said = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(said, real, "o-", color=colour, lw=1.8, ms=4.5, label=name)
    ax.set(xlabel="Probability given by the model", ylabel="Share really faulty", xlim=(0.1, 1), ylim=(0.1, 1))
    ax.legend(loc="upper left")
    save(fig, "calibration")

    order = np.argsort(np.abs(values).mean(axis=0))
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained")
    left.barh([NAMES[FEATURES[i]].split(" (")[0] for i in order], np.abs(values).mean(axis=0)[order] * 100, color=NEUTRAL)
    left.set(xlabel="Average effect on fault\nprobability (points)", title="Which sensors matter")
    right.scatter(X_shown["Engine_RPM"], values[:, 0] * 100, s=9, alpha=0.55, color=FAULTY, linewidths=0)
    right.axhline(0, color=NEUTRAL, lw=1)
    right.set(xlabel=NAMES["Engine_RPM"], ylabel="Effect on fault\nprobability (points)", title="Slow engines raise the risk")
    save(fig, "shap_summary")


def main(folder=PROCESSED, explained_rows=600):
    matplotlib.use("Agg")
    X_train, y_train = load_split("train.csv", folder)
    X, y = load_split("test.csv", folder)
    model = joblib.load(MODEL_FILE)
    probability, predicted = model.predict_proba(X)[:, 1], model.predict(X)
    matrix = confusion_matrix(y, predicted)

    # Alert levels are chosen on cross-validated training predictions, never on the test set.
    cv_probability = cross_val_predict(model, X_train, y_train, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    levels = alert_levels(y_train, cv_probability, y.to_numpy(), probability)
    rank, bands = ranking(y, probability), risk_bands(y, probability)

    # XGBoost scored almost the same, so compare how honest the two sets of probabilities are.
    trials = pd.read_csv(REPORTS / "tuning_trials.csv")
    best = trials[trials["model"] == "XGBoost"].sort_values("cv_macro_f1", ascending=False).iloc[0]
    settings = {k: float(v) if k in ("learning_rate", "scale_pos_weight") else int(v)
                for k, v in json.loads(best["settings"]).items()}
    xgb = XGBClassifier(random_state=SEED, eval_metric="logloss", tree_method="hist", **settings).fit(X_train, y_train)
    xgb_probability = xgb.predict_proba(X)[:, 1]

    # SHAP splits each prediction into one contribution per sensor (sample of the test set, for speed).
    X_shown = X.sample(min(explained_rows, len(X)), random_state=SEED)
    forest = model.named_steps["model"]
    values = shap.TreeExplainer(forest).shap_values(X_shown.to_numpy())[:, :, 1]

    report = classification_report(y, predicted, target_names=LABELS.values(), output_dict=True)
    errors = error_profile(X.reset_index(drop=True), y.to_numpy(), predicted)
    results = {
        "model": json.loads((MODEL_FILE.with_name("best_model_metadata.json")).read_text())["model"],
        "test_rows": len(y),
        "confusion": dict(zip(("healthy_cleared", "false_alarms", "missed_faults", "faults_caught"),
                              map(int, matrix.ravel()))),
        "report": report, "roc_auc": float(roc_auc_score(y, probability)),
        "brier": {"Random Forest": float(brier_score_loss(y, probability)),
                  "XGBoost": float(brier_score_loss(y, xgb_probability))},
        "alert_levels": levels.round(4).to_dict("records"), "ranking": rank.round(4).to_dict("records"),
        "risk_bands": bands.round(4).to_dict("records"),
        "shap_mean_points": dict(zip(FEATURES, (np.abs(values).mean(axis=0) * 100).round(2).tolist())),
        "errors": errors.round(2).reset_index(names="group").to_dict("records")}
    (REPORTS / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    draw(y, probability, matrix, xgb_probability, bands, rank, levels, values, X_shown)

    print(classification_report(y, predicted, target_names=LABELS.values(), digits=4))
    print("Riskiest engines first:\n", rank.round(3).to_string(index=False))
    print("\nRisk bands:\n", bands.round(3).to_string(index=False))
    print("\nCheapest alert level:\n", levels.round(3).to_string(index=False))
    print("\nBrier score (lower is better):", {k: round(v, 4) for k, v in results["brier"].items()})
    print("\nAverage readings by outcome:\n", errors.round(2).to_string())
    return results


if __name__ == "__main__":
    main()
