# Project Plan

## Working title
Student Academic Performance Prediction System Using Machine Learning

## Aim
To design and implement a web-based machine-learning system that predicts secondary-school students' final Mathematics performance after their first-period examination, supporting timely academic intervention.

## Agreed scope
- **Population:** Secondary-school students.
- **Subject:** Mathematics.
- **Dataset:** UCI Student Performance Mathematics file (`student-mat.csv`).
- **Prediction point:** After the first-period examination.
- **Predictors:** G1 and other indicators that are genuinely available at that point.
- **Target:** G3 mapped to five project-defined performance categories.
- **Excluded predictors:** G2 (not yet available at prediction time) and G3 (the target).

## Category scheme
| G3 score | Category |
|---:|---|
| 0–4 | At Risk |
| 5–9 | Poor |
| 10–12 | Average |
| 13–15 | Good |
| 16–20 | Excellent |

These are study-specific operational bands, not official UCI labels. The category rationale and target counts are documented in `docs/grade_category_scheme.md`.

## Dataset audit
The Mathematics file contains 395 records and 33 columns, with no missing cells and no exact duplicate rows in the audited copy. G1 ranges from 3 to 19; G3 ranges from 0 to 20. Category counts: At Risk 39; Poor 91; Average 134; Good 91; Excellent 40.

The data come from two Portuguese secondary schools. Results do not establish generalisation to Nigerian schools; local validation would be required before practical deployment.

## Implemented preparation
- CSV loading and required-column/range checks.
- G3-to-category mapping.
- Removal of G2 and G3 from predictors.
- Reproducible stratified 80/20 train/test split (random state 42).
- Numeric standardisation and categorical one-hot encoding configured as a transformer, not fitted before the split.

## Remaining objectives
1. Verify the availability timing of every candidate feature.
2. Train and compare suitable supervised classifiers.
3. Evaluate with macro F1, balanced accuracy, per-class precision/recall, confusion matrix and accuracy.
4. Integrate only an evaluated model into the Flask application.
5. Implement record management, prediction reports and application tests.
6. Document privacy, limitations and need for local validation.

## Research safeguards
- No fabricated experimental results.
- No information recorded after the prediction point may be used as a predictor.
- No direct personal identifiers in model features.
- Follow the dataset's CC BY 4.0 licence and provide attribution.
- Predictions are advisory and must not be the sole basis for disciplinary, admission, promotion or progression decisions.
