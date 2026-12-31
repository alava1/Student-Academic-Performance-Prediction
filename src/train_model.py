"""Tune classifiers with training-only CV and evaluate on a fresh holdout.

Run from the repository root:
    python -m src.train_model

The earlier seed-42 holdout was inspected during the first experiment. This
revision uses seed 2027 for a new confirmation holdout. It is still one small,
single-dataset evaluation and should be treated as provisional.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import CATEGORY_ORDER, PROJECT_ROOT, prepare_data

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
RANDOM_STATE = 42
HOLDOUT_RANDOM_STATE = 2027


def build_search_spaces():
    """Return modest, documented grids including risk-sensitive class weights."""
    risk_emphasis = {label: (2.0 if label == "At Risk" else 1.0)
                     for label in CATEGORY_ORDER}
    return {
        "Support Vector Machine": (
            SVC(kernel="rbf", random_state=RANDOM_STATE),
            [
                {"classifier__C": [0.1, 1, 10, 30],
                 "classifier__gamma": ["scale", 0.01, 0.1],
                 "classifier__class_weight": ["balanced", risk_emphasis]}
            ],
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
            ),
            [
                {"classifier__max_depth": [None, 8],
                 "classifier__min_samples_leaf": [1, 3],
                 "classifier__max_features": ["sqrt", 0.7],
                 "classifier__class_weight": ["balanced", risk_emphasis]}
            ],
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=4000, random_state=RANDOM_STATE),
            [
                {"classifier__C": [0.1, 1, 10, 30],
                 "classifier__class_weight": ["balanced", risk_emphasis]}
            ],
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            [
                {"classifier__max_depth": [None, 5, 10],
                 "classifier__min_samples_leaf": [1, 3, 5],
                 "classifier__class_weight": ["balanced", risk_emphasis]}
            ],
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            [
                {"classifier__n_neighbors": [5, 9, 15],
                 "classifier__weights": ["uniform", "distance"]}
            ],
        ),
    }


def build_pipeline(preprocessor, estimator):
    return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])


def train_and_evaluate():
    prepared = prepare_data(random_state=HOLDOUT_RANDOM_STATE)
    X_train, X_test = prepared["X_train"], prepared["X_test"]
    y_train, y_test = prepared["y_train"], prepared["y_test"]
    labels = CATEGORY_ORDER

    min_class_count = int(y_train.value_counts().min())
    folds = min(5, min_class_count)
    if folds < 2:
        raise ValueError("Not enough training examples per class for stratified CV.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"}

    rows = []
    searches = {}
    for name, (estimator, grids) in build_search_spaces().items():
        search = GridSearchCV(
            build_pipeline(prepared["preprocessor"], estimator),
            param_grid=grids, scoring=scoring, refit="macro_f1",
            cv=cv, n_jobs=-1, error_score="raise", return_train_score=False
        )
        search.fit(X_train, y_train)
        searches[name] = search
        idx = search.best_index_
        rows.append({
            "model": name,
            "cv_macro_f1_mean": float(search.cv_results_["mean_test_macro_f1"][idx]),
            "cv_macro_f1_std": float(search.cv_results_["std_test_macro_f1"][idx]),
            "cv_balanced_accuracy_mean": float(
                search.cv_results_["mean_test_balanced_accuracy"][idx]
            ),
            "best_parameters": json.dumps(search.best_params_, sort_keys=True),
        })

    comparison = pd.DataFrame(rows).sort_values(
        ["cv_macro_f1_mean", "cv_balanced_accuracy_mean"], ascending=False
    ).reset_index(drop=True)
    selected_name = comparison.iloc[0]["model"]
    selected_model = searches[selected_name].best_estimator_
    predictions = selected_model.predict(X_test)

    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    test_metrics = {
        "selected_model": selected_name,
        "selection_rule": "Highest tuned stratified-CV macro F1 on training data",
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(
            y_test, predictions, labels=labels, average="macro", zero_division=0
        )),
        "classification_report": report,
        "class_order": labels,
        "holdout_random_state": HOLDOUT_RANDOM_STATE,
        "cv_random_state": RANDOM_STATE,
        "cv_folds": folds,
        "best_parameters": searches[selected_name].best_params_,
        "evaluation_note": (
            "Fresh seed-2027 holdout. The earlier seed-42 holdout was inspected "
            "during initial development; this new result is provisional and "
            "requires independent external validation."
        ),
    }
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    confusion = pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels]
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, MODEL_DIR / "best_model.joblib")
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    confusion.to_csv(RESULTS_DIR / "confusion_matrix.csv")
    with (RESULTS_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=2)

    print("\nTuned cross-validation comparison (training data only):")
    print(comparison.to_string(index=False))
    print(f"\nSelected model: {selected_name}")
    print("\nFresh held-out test metrics:")
    print(f"Accuracy:          {test_metrics['accuracy']:.3f}")
    print(f"Balanced accuracy: {test_metrics['balanced_accuracy']:.3f}")
    print(f"Macro F1:           {test_metrics['macro_f1']:.3f}")
    print("\nPer-class test report:")
    print(classification_report(
        y_test, predictions, labels=labels, zero_division=0
    ))
    return comparison, test_metrics


if __name__ == "__main__":
    train_and_evaluate()
