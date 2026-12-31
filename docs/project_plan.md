# Project Plan

## Working title
Student Academic Performance Prediction System Using Machine Learning

## Aim
To design and implement a web-based machine-learning system that predicts secondary-school students' final Mathematics performance after their first-period examination, supporting timely academic intervention.

## Agreed scope and prediction design
- **Population:** Secondary-school students.
- **Subject:** Mathematics.
- **Dataset:** Mathematics records (`student-mat.csv`) from the UCI Student Performance dataset.
- **Prediction point:** After the first-period examination.
- **Eligible inputs:** G1 (first-period grade) and other student indicators that would genuinely be available at that point.
- **Target:** G3 (final-period/final grade), initially retained as a numeric outcome and then mapped to documented performance categories for classification.
- **Excluded input:** G2 (second-period grade), because it is unavailable at the selected prediction point and would cause temporal leakage.
- **Intended categories:** Excellent, Good, Average, Poor and At Risk. Numerical boundaries will be set only after inspecting the dataset's grade distribution and checking a defensible grading scale. If the five-way grouping produces unsupported or very sparse classes, the categories must be revised and the reason documented.

The UCI data were collected from two Portuguese secondary schools. The project must state this limitation clearly: results on this historical dataset do not establish that the model will generalise to Nigerian schools. Local validation would be required before practical deployment.

## Objectives
1. Review literature on student academic performance prediction and educational data mining.
2. Audit the UCI Mathematics dataset, its codebook, grade distribution and licensing.
3. Define and justify the final grade categories.
4. Explore and prepare the data using reproducible preprocessing.
5. Train and compare suitable supervised machine-learning classifiers.
6. Evaluate models on held-out data using appropriate metrics.
7. Integrate the selected, evaluated model into a Flask application.
8. Implement student-record management, predictions and reports.
9. Test the application and document limitations, privacy and responsible use.

## Methodology
1. Download and preserve the original dataset and source citation.
2. Check row/column counts, data types, duplicates, missing values and target distribution.
3. Define grade-category boundaries before model fitting; document the rule and class counts.
4. Split the data into training and test sets, using stratification where appropriate.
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
- Document dataset provenance, limitations and the need for local validation.

## Remaining decisions
1. Confirm the performance-category boundaries after the dataset audit.
2. Confirm the required institutional project format and chapter structure.
3. Confirm whether a supervisor requires any additional features or evaluation constraints.
