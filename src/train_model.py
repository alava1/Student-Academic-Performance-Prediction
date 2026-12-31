"""Model training entry point.

Use the leakage-aware data preparation functions in src.preprocessing.
Model comparison and evaluation will be implemented in the next stage.
"""


def main():
    from src.preprocessing import prepare_data

    prepared = prepare_data()
    print("Data is ready for model training.")
    print(f"Training samples: {len(prepared['X_train'])}")
    print(f"Test samples: {len(prepared['X_test'])}")
    print(
        "Next: build each estimator as a scikit-learn Pipeline with the "
        "returned preprocessor; fit on X_train/y_train only."
    )


if __name__ == "__main__":
    main()
