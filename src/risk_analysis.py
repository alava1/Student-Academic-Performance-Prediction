"""Cross-validated analysis focused on detecting the At Risk category.

This is a training-only experiment. It deliberately does not inspect either
previous holdout set. It compares candidate configurations by At Risk recall,
subject to a minimum mean fold precision, with macro-F1 as a tie-breaker.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.preprocessing import CATEGORY_ORDER, prepare_data
from src.train_model import (
    RANDOM_STATE, build_pipeline, build_search_spaces,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
MIN_AT_RISK_PRECISION = 0.25


def at_risk_recall(y_true, y_pred):
    return recall_score(
        y_true, y_pred, labels=["At Risk"], average="macro", zero_division=0
    )


def at_risk_precision(y_true, y_pred):
    return precision_score(
        y_true, y_pred, labels=["At Risk"], average="macro", zero_division=0
    )


def select_risk_sensitive_index(cv_results):
    """Maximise At Risk recall while requiring minimum mean CV precision."""
    precisions = cv_results["mean_test_at_risk_precision"]
    recalls = cv_results["mean_test_at_risk_recall"]
    macro = cv_results["mean_test_macro_f1"]
    balanced = cv_results["mean_test_balanced_accuracy"]
    feasible = [
        i for i, precision in enumerate(precisions)
        if precision >= MIN_AT_RISK_PRECISION
    ]
    candidates = feasible if feasible else list(range(len(precisions)))
    # Recall first; macro-F1 and balanced accuracy break ties.
    return max(
        candidates,
        key=lambda i: (recalls[i], macro[i], balanced[i])
    )


def run_risk_analysis():
    prepared = prepare_data(random_state=2027)
    X_train, y_train = prepared["X_train"], prepared["y_train"]
    folds = min(5, int(y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "macro_f1": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
        "at_risk_recall": make_scorer(at_risk_recall),
        "at_risk_precision": make_scorer(at_risk_precision),
    }

    rows = []
    for model_name, (estimator, grids) in build_search_spaces().items():
        search = GridSearchCV(
            build_pipeline(prepared["preprocessor"], estimator),
            param_grid=grids,
            scoring=scoring,
            refit=select_risk_sensitive_index,
            cv=cv,
            n_jobs=-1,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        index = search.best_index_
        precision = float(search.cv_results_["mean_test_at_risk_precision"][index])
        rows.append({
            "model": model_name,
            "cv_at_risk_recall_mean": float(
                search.cv_results_["mean_test_at_risk_recall"][index]
            ),
            "cv_at_risk_recall_std": float(
                search.cv_results_["std_test_at_risk_recall"][index]
            ),
            "cv_at_risk_precision_mean": precision,
            "cv_macro_f1_mean": float(
                search.cv_results_["mean_test_macro_f1"][index]
            ),
            "cv_balanced_accuracy_mean": float(
                search.cv_results_["mean_test_balanced_accuracy"][index]
            ),
            "precision_constraint_met": precision >= MIN_AT_RISK_PRECISION,
            "selection_rule": (
                "Highest At Risk recall with precision >= "
                f"{MIN_AT_RISK_PRECISION:.2f}; macro-F1 breaks ties"
                if precision >= MIN_AT_RISK_PRECISION
                else "No candidate met precision floor; highest recall selected, "
                     "macro-F1 breaks ties"
            ),
            "best_parameters": json.dumps(search.best_params_, sort_keys=True),
        })

    results = pd.DataFrame(rows).sort_values(
        ["cv_at_risk_recall_mean", "cv_macro_f1_mean"], ascending=False
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "risk_sensitive_cv_comparison.csv"
    results.to_csv(output, index=False)
    print("Training-only risk-sensitive cross-validation comparison:")
    print(results.to_string(index=False))
    print(f"Saved: {output}")
    print(
        "\nImportant: these are cross-validation estimates on the training "
        "partition, not independent test results or evidence of deployment readiness."
    )
    return results


if __name__ == "__main__":
    run_risk_analysis()
