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

## Primary model results

The primary selection rule is the highest training-only cross-validation
macro-F1. Random Forest was selected with balanced class weights,
unlimited maximum depth, max_features=0.7 and min_samples_leaf=3.

| Model | CV Macro F1 (mean) | CV Balanced Accuracy (mean) |
|---|---:|---:|
| Random Forest | 55.28% | 56.05% |
| Decision Tree | 53.57% | 54.03% |
| Support Vector Machine | 50.55% | 50.54% |
| Logistic Regression | 47.18% | 47.52% |
| K-Nearest Neighbors | 38.56% | 38.18% |

On the 79-record seed-2027 holdout, the selected Random Forest achieved
48.10% accuracy, 47.87% balanced accuracy and 47.97% macro-F1. Its At Risk
recall was 25.00% (2 of 8 actual At Risk records), with 33.33% precision.
This result shows that At Risk detection remains a weakness despite class
weighting. The holdout is provisional and must not be treated as external
validation.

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

### Results of the At Risk-focused comparison

The Decision Tree configuration ranked first under the risk-focused
selection rule. It achieved mean At Risk recall of **52.38%** (standard
deviation 20.48 percentage points) and mean At Risk precision of **30.30%**.
It met the experiment's 25% precision floor. Its risk-focused mean macro-F1
was 49.66% and balanced accuracy was 54.40%.

| Model | Mean At Risk Recall | Mean At Risk Precision | Precision floor met? |
|---|---:|---:|---|
| Decision Tree | 52.38% | 30.30% | Yes |
| Random Forest | 39.05% | 28.67% | Yes |
| Support Vector Machine | 38.57% | 32.83% | Yes |
| Logistic Regression | 35.71% | 28.78% | Yes |
| K-Nearest Neighbors | 16.19% | 29.05% | Yes |

The risk-focused Decision Tree is an alternative for further investigation,
not a replacement for the primary Random Forest. The two experiments use
different selection objectives and tune separate configurations. The
Decision Tree's 52.38% recall is a training-only cross-validation estimate;
it is not a holdout or independent test score and must not be compared as
though it were directly measured on the Random Forest holdout. Its relatively
large fold-to-fold standard deviation also signals uncertainty, especially
because the At Risk class is small.

The risk-focused comparison is diagnostic, not a replacement for the primary
model selection rule. Neither previously inspected holdout is reused.
The 25% precision floor is an experimental trade-off, not a validated
educational policy threshold. A separate, untouched dataset from local
schools is required for external validation.
