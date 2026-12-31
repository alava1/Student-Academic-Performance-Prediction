# Model Training and Evaluation

## Algorithms and tuning
The experiment compares Support Vector Machine (RBF), Random Forest, Logistic
Regression, Decision Tree and K-Nearest Neighbors. Each model has a small,
predefined hyperparameter grid. For the four models supporting class weights,
the search compares scikit-learn's balanced weighting with a documented
risk-emphasis alternative that assigns the At Risk category twice the base
weight. This is an experiment, not a guarantee of better risk detection.

## Experimental protocol
1. Use a stratified 80/20 split with random state 2027.
2. Tune each candidate using stratified cross-validation on the training
   partition only (up to five folds).
3. Select the candidate with the highest mean CV macro-F1; balanced accuracy
   is reported as a secondary measure.
4. Refit the selected search configuration on the complete training partition.
5. Evaluate once on the new held-out partition.

The original seed-42 holdout was inspected in the first experiment. The
seed-2027 holdout is a fresh confirmation partition, but the overall work
remains exploratory because the dataset is small and repeated development
iterations have occurred. A truly independent school dataset is needed for
strong external validation. Do not claim that this result establishes
deployment readiness.

All learned preprocessing remains inside the scikit-learn Pipeline and is
fitted within each CV training fold. G2 and G3 are excluded as predictors;
absences is excluded because its timing may extend beyond the prediction point.

## Metrics
Report accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1
and a confusion matrix. Macro-F1 and balanced accuracy are important because
the five project-defined target categories are not equally represented.
Pay particular attention to recall for At Risk students; overall accuracy
alone is insufficient.

## Run
```bash
pip install -r requirements.txt
python -m src.train_model
```

## Generated local outputs
- `models/best_model.joblib`
- `results/model_comparison.csv`
- `results/test_metrics.json`
- `results/confusion_matrix.csv`

These outputs are uploaded as a GitHub Actions artifact. The UCI dataset
contains records from two Portuguese schools, not Nigerian schools.
Predictions are advisory and must not be used as the sole basis for
high-stakes educational decisions. Local validation and appropriate
authorisation are required before any real-world use.


## At Risk-focused experiment
Run the separate training-only experiment with:

```bash
python -m src.risk_analysis
```

This experiment compares the same model families and tuning grids using
stratified cross-validation on the training partition only. For each model,
it selects the configuration with the highest mean At Risk recall, subject
to a predeclared mean At Risk precision floor of 0.25; macro-F1 and balanced
accuracy break ties. If no candidate reaches that precision floor, the
highest-recall candidate is still reported but explicitly marked as not
meeting the constraint. The output is
`results/risk_sensitive_cv_comparison.csv`.

This is a diagnostic comparison, not a replacement for the primary model
selection rule and not a new test-set result. Neither previously inspected
holdout is reused. Because the At Risk class is small, fold-level estimates
may be unstable. The precision floor is an experimental trade-off, not a
validated educational policy threshold. A separate, untouched dataset from
local schools is required for external validation.
