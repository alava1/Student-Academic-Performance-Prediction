"""Compare classifiers using training-only cross-validation and a held-out test set.

Run from the repository root:
    python -m src.train_model

The held-out test set is evaluated only after CV selects the candidate with
the highest mean macro-F1. Generated models and reports remain local (ignored
by Git) unless deliberately published later.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import CATEGORY_ORDER, PROJECT_ROOT, prepare_data

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
RANDOM_STATE = 42


def build_estimators():
    """Return the five requested classifiers and a simple majority baseline."""
    return {
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Dummy Majority Baseline": DummyClassifier(strategy="most_frequent"),
    }


def build_pipeline(preprocessor, estimator):
    """Keep all learned transformations inside the estimator pipeline."""
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", estimator),
    ])


def train_and_evaluate():
    prepared = prepare_data()
    X_train, X_test = prepared["X_train"], prepared["X_test"]
    y_train, y_test = prepared["y_train"], prepared["y_test"]
    labels = CATEGORY_ORDER

    class_counts = y_train.value_counts()
    min_class_count = int(class_counts.min())
    folds = min(5, min_class_count)
    if folds < 2:
        raise ValueError("Not enough training examples per class for stratified CV.")

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"}
    comparison_rows = []
    fitted_candidates = {}

    for name, estimator in build_estimators().items():
        pipeline = build_pipeline(prepared["preprocessor"], estimator)
        cv_result = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=-1, error_score="raise", return_train_score=False
        )
        fitted_candidates[name] = pipeline
        comparison_rows.append({
            "model": name,
            "cv_macro_f1_mean": float(cv_result["test_macro_f1"].mean()),
            "cv_macro_f1_std": float(cv_result["test_macro_f1"].std()),
            "cv_balanced_accuracy_mean": float(
                cv_result["test_balanced_accuracy"].mean()
            ),
            "cv_balanced_accuracy_std": float(
                cv_result["test_balanced_accuracy"].std()
            ),
        })

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["cv_macro_f1_mean", "cv_balanced_accuracy_mean"],
        ascending=False
    ).reset_index(drop=True)

    # Select by training-only cross-validation, not by held-out test performance.
    selected_name = comparison.iloc[0]["model"]
    selected_model = fitted_candidates[selected_name]
    selected_model.fit(X_train, y_train)
    predictions = selected_model.predict(X_test)

    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    test_metrics = {
        "selected_model": selected_name,
        "selection_rule": "Highest mean stratified-CV macro F1 on training data",
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, labels=labels,
                                   average="macro", zero_division=0)),
        "classification_report": report,
        "class_order": labels,
        "random_state": RANDOM_STATE,
        "cv_folds": folds,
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

    print("\nCross-validation comparison (training data only):")
    print(comparison.to_string(index=False))
    print(f"\nSelected model by CV macro-F1: {selected_name}")
    print("\nHeld-out test metrics (one final evaluation):")
    print(f"Accuracy:          {test_metrics['accuracy']:.3f}")
    print(f"Balanced accuracy: {test_metrics['balanced_accuracy']:.3f}")
    print(f"Macro F1:          {test_metrics['macro_f1']:.3f}")
    print("\nPer-class test report:")
    print(classification_report(
        y_test, predictions, labels=labels, zero_division=0
    ))
    print("\nSaved model locally to models/best_model.joblib")
    print("Saved comparison and test reports locally under results/")
    return comparison, test_metrics


if __name__ == "__main__":
    train_and_evaluate()
