# Data Preparation and Feature Handling

## Prediction design
The model predicts final Mathematics performance after the first-period examination. The target is G3 mapped to the project-defined five categories. G1 is available as an input. G2 is excluded because it is recorded after the chosen prediction point; G3 is the target and is also excluded from predictors.

## Implemented preparation steps
1. Load the semicolon-delimited Mathematics dataset.
2. Validate required grade columns and the G3 0–20 range.
3. Convert G3 into the five documented target categories.
4. Remove G2 and G3 from the predictor matrix.
5. Split records into 80% training and 20% test sets with stratification and a fixed random seed (42).
6. Identify numeric and categorical columns from the training partition.
7. Configure numeric standardisation and categorical one-hot encoding.

## Leakage prevention
The preprocessing transformer is configured but deliberately **not fitted** in the preparation function. It must be fitted inside a scikit-learn Pipeline using training data only. Each model should receive its own pipeline. The test partition must remain untouched until final evaluation.

## Important feature-availability caveat
The UCI file contains demographic, family, social, school-support and attendance-related variables. Before treating each as a valid predictor in a real deployment, verify that it would genuinely be known at the selected prediction point. The current prototype excludes only G2 and G3 as definite temporal leakage. The project report must document the feature-availability assumption and discuss the possibility that some survey variables were collected later than the first examination.

## Run locally
From the repository root, after installing `requirements.txt`:

```bash
python -m src.preprocessing
```

The script reports the split sizes, class counts and selected feature columns. It does not train a model and does not claim any predictive performance.
