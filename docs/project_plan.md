# Project Plan

## Working title
Student Academic Performance Prediction System Using Machine Learning

## Aim
To design and implement a web-based machine-learning system that predicts secondary-school students' final Mathematics performance after their first-period examination, supporting timely academic intervention.

## Agreed scope and prediction design
- **Population:** Secondary-school students.
- **Subject:** Mathematics.
- **Dataset:** UCI Student Performance dataset, Mathematics file (`student-mat.csv`).
- **Prediction point:** After the first-period examination.
- **Eligible inputs:** G1 (first-period grade) and other student indicators genuinely available at that point.
- **Target:** G3 (final-period/final grade), mapped to the five project-defined categories below.
- **Excluded inputs:** G2 (second-period grade), because it is unavailable at the selected prediction point and would cause temporal leakage; G3 is the target and must never be a predictor.

## Five-category target scheme
| G3 score | Category |
|---:|---|
| 0–4 | At Risk |
| 5–9 | Poor |
| 10–12 | Average |
| 13–15 | Good |
| 16–20 | Excellent |

These are project-defined operational bands, not official UCI labels. The threshold of 10/20 marks the pass-level boundary in the dataset's Portuguese grading context; the finer divisions are a transparent study-specific convention. The 0–4 "At Risk" threshold is not an externally validated risk threshold. Full rationale and observed category counts are in `docs/grade_category_scheme.md`.

## Dataset audit
The Mathematics file contains 395 records and 33 columns, with no missing cells and no exact duplicate rows in the audited copy. G1 ranges from 3 to 19; G3 ranges from 0 to 20. Category counts: At Risk 39; Poor 91; Average 134; Good 91; Excellent 40.

The data come from two Portuguese secondary schools. Results on this historical dataset do not establish generalisation to Nigerian schools; local validation would be needed before practical deployment. Dataset provenance and licence are documented in `data/README.md`.

## Objectives
1. Review literature on student academic performance prediction and educational data mining.
2. Audit the UCI Mathematics dataset, codebook, grade distribution and licence.
3. Apply and document the agreed grade-category mapping.
4. Explore and prepare the data using reproducible preprocessing.
5. Train and compare suitable supervised machine-learning classifiers.
6. Evaluate models on held-out data using appropriate metrics.
7. Integrate the selected, evaluated model into a Flask application.
8. Implement student-record management, predictions and reports.
9. Test the application and document limitations, privacy and responsible use.

## Methodology
1. Preserve the original dataset and source attribution.
2. Validate data types, duplicates, missing values and target distribution.
3. Create the categorical target from G3 using the documented mapping.
4. Exclude G2 and G3 from predictors; use only information available at the prediction point.
5. Split data into training and test sets, using stratification where appropriate.
6. Fit all preprocessing steps on training data only.
7. Compare a baseline with Decision Tree, Random Forest, Logistic Regression, Support Vector Machine and K-Nearest Neighbors where suitable.
8. Evaluate with macro F1, balanced accuracy, per-class precision/recall, confusion matrix and accuracy. Report actual results only.
9. Integrate the selected model only after evaluation and testing.

## Research safeguards
- No fabricated experimental results.
- No information recorded after the prediction point may be used as a predictor.
- Do not include direct personal identifiers in model features.
- Use the dataset in accordance with its CC BY 4.0 licence and provide attribution.
- Predictions are advisory and must not be the sole basis for disciplinary, admission, promotion or progression decisions.
- Document dataset provenance, limitations and need for local validation.

## Remaining decisions
1. Confirm the required institutional project format and chapter structure.
2. Confirm any supervisor-required features or evaluation constraints.
