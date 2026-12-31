"""Leakage-aware preparation for the UCI Mathematics student dataset.

Prediction point: after the first-period examination.
Target: G3 mapped to the five project-defined performance categories.
G2 and G3 are never used as model input features.
"""

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-mat.csv"
TARGET_COLUMN = "performance_category"
GRADE_COLUMN = "G3"
LEAKAGE_COLUMNS = ("G2", "G3")

CATEGORY_ORDER = ["At Risk", "Poor", "Average", "Good", "Excellent"]


def load_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate the semicolon-delimited Mathematics CSV."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. See data/README.md for its source."
        )

    frame = pd.read_csv(data_path, sep=";")
    required = {"G1", "G2", "G3"}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required grade column(s): "
            + ", ".join(sorted(missing_columns))
        )
    if frame.empty:
        raise ValueError("The dataset contains no student records.")
    if frame[list(required)].isna().any().any():
        raise ValueError("G1, G2 and G3 must not contain missing values.")
    if not frame["G3"].between(0, 20).all():
        raise ValueError("G3 contains values outside the documented 0–20 scale.")

    return frame


def grade_to_category(grade: float) -> str:
    """Map a final G3 score to the documented project category."""
    score = float(grade)
    if not 0 <= score <= 20:
        raise ValueError(f"Final grade must be between 0 and 20; received {grade!r}.")
    if score <= 4:
        return "At Risk"
    if score <= 9:
        return "Poor"
    if score <= 12:
        return "Average"
    if score <= 15:
        return "Good"
    return "Excellent"


def build_features_and_target(
    frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Create predictors and target, excluding post-prediction grade fields."""
    if GRADE_COLUMN not in frame.columns:
        raise ValueError("The source frame must contain G3 to derive the target.")

    y = frame[GRADE_COLUMN].map(grade_to_category).rename(TARGET_COLUMN)
    X = frame.drop(columns=[*LEAKAGE_COLUMNS], errors="ignore").copy()

    if "G1" not in X.columns:
        raise ValueError("G1 must remain available as a first-period predictor.")
    if {"G2", "G3"}.intersection(X.columns):
        raise AssertionError("Leakage columns G2/G3 must not appear in predictors.")

    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """Create reproducible, stratified train/test partitions."""
    counts = y.value_counts()
    if (counts < 2).any():
        rare = counts[counts < 2].to_dict()
        raise ValueError(
            "Stratified splitting requires at least two examples per class. "
            f"Insufficient class counts: {rare}"
        )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Build transformations; fit them only inside a training pipeline."""
    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if not numeric_features and not categorical_features:
        raise ValueError("No usable numeric or categorical predictor columns found.")

    transformers = []
    if numeric_features:
        transformers.append(
            ("numeric", StandardScaler(), numeric_features)
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_data(
    data_path: Path = DEFAULT_DATA_PATH,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, object]:
    """Load, label, split and configure preprocessing without fitting it."""
    frame = load_dataset(data_path)
    X, y = build_features_and_target(frame)
    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=test_size, random_state=random_state
    )
    preprocessor = build_preprocessor(X_train)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_columns": X.columns.tolist(),
        "class_order": CATEGORY_ORDER.copy(),
    }


if __name__ == "__main__":
    prepared = prepare_data()
    print("Dataset preparation completed.")
    print(f"Training records: {len(prepared['X_train'])}")
    print(f"Testing records: {len(prepared['X_test'])}")
    print("\nTraining class distribution:")
    print(prepared["y_train"].value_counts().reindex(CATEGORY_ORDER, fill_value=0))
    print("\nTesting class distribution:")
    print(prepared["y_test"].value_counts().reindex(CATEGORY_ORDER, fill_value=0))
    print("\nPredictor columns:")
    print(", ".join(prepared["feature_columns"]))
    print("\nPreprocessing is configured but not fitted. Fit it inside each "
          "model Pipeline using training data only.")
