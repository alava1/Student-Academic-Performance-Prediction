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
- **Target:** G3 (final-period/final grade), mapped to performance categories only after the category scheme has been justified.
- **Excluded input:** G2 (second-period grade), because it is unavailable at the selected prediction point and would cause temporal leakage.
- **Intended labels:** Excellent, Good, Average, Poor and At Risk. Numerical boundaries remain undecided pending a documented grading rule and class-frequency assessment.

## Dataset audit completed
The Mathematics file contains 395 records and 33 columns, with no missing cells and no exact duplicate rows in the audited copy. G1 ranges from 3 to 19; G3 ranges from 0 to 20. The observed G3 frequency distribution is documented in `data/README.md`.

The data come from two Portuguese secondary schools. Results on this historical dataset do not establish generalisation to Nigerian schools; local validation would be needed before practical deployment. Dataset provenance and licence are documented in `data/README.md`.

## Objectives
1. Review literature on student academic performance prediction and educational data mining.
2. Audit the UCI Mathematics dataset, codebook, grade distribution and licence.
3. Define and justify the final grade categories.
4. Explore and prepare the data using reproducible preprocessing.
5. Train and compare suitable supervised machine-learning classifiers.
6. Evaluate models on held-out data using appropriate metrics.
7. Integrate the selected, evaluated model into a Flask application.
8. Implement student-record management, predictions and reports.
9. Test the application and document limitations, privacy and responsible use.

## Methodology
1. Preserve the original dataset and source attribution.
2. Check row/column counts, data types, duplicates, missing values and target distribution.
3. Define grade-category boundaries before model fitting; document the rule and class counts.
4. Split data into training and test sets, using stratification where appropriate.
5. Fit all preprocessing steps on training data only.
6. Compare a baseline with Decision Tree, Random Forest, Logistic Regression, Support Vector Machine and K-Nearest Neighbors where suitable.
7. Evaluate with macro F1, balanced accuracy, per-class precision/recall, confusion matrix and accuracy. Report actual results only.
8. Integrate the selected model only after evaluation and testing.

## Research safeguards
- No fabricated experimental results.
- No information recorded after the prediction point may be used as a predictor.
- Do not include direct personal identifiers in model features.
- Use the dataset in accordance with its CC BY 4.0 licence and provide attribution.
- Predictions are advisory and must not be the sole basis for disciplinary, admission, promotion or progression decisions.
- Document dataset provenance, limitations and need for local validation.

## Remaining decisions
1. Approve the five category boundaries and justify them with a grading standard.
2. Confirm the required institutional project format and chapter structure.
3. Confirm any supervisor-required features or evaluation constraints.
