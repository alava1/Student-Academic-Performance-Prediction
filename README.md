# Student Academic Performance Prediction System

A web-based academic project that uses machine learning to estimate secondary-school students' final Mathematics performance from information available after the first examination. The system is intended to support timely academic intervention, not to replace teachers' judgement or make high-stakes decisions.

## Agreed project scope
- **Student population:** Secondary-school students.
- **Subject:** Mathematics.
- **Prediction point:** After the first-period examination.
- **Input grade:** G1 (first-period Mathematics grade), together with other eligible student indicators.
- **Outcome:** G3 (final Mathematics grade), converted into one of five project-defined performance categories.
- **Excluded grades:** G2 is excluded because it is recorded after the chosen prediction point; G3 is the target and is never a predictor.
- **Dataset:** UCI Student Performance dataset, Mathematics file (`student-mat.csv`). It contains 395 records from two Portuguese secondary schools and is not representative of Nigerian schools.

## Performance categories

| G3 score | Category |
|---:|---|
| 0–4 | At Risk |
| 5–9 | Poor |
| 10–12 | Average |
| 13–15 | Good |
| 16–20 | Excellent |

These are study-specific operational categories, not official UCI labels. See `docs/grade_category_scheme.md` for rationale and observed class counts.

## Technology
- Python, Flask
- Scikit-learn, Pandas, NumPy
- SQLite
- HTML, CSS, Bootstrap
- Matplotlib

## Project status
The preprocessing pipeline, five-model training experiment and separate At Risk-focused cross-validation experiment are implemented and run successfully in GitHub Actions.

- **Primary model:** Random Forest, selected by training-only cross-validation macro-F1 (55.28%).
- **Primary holdout result:** 48.10% accuracy and 47.97% macro-F1 on 79 records; At Risk recall was 25.00% (2 of 8).
- **Risk-focused alternative:** Decision Tree, with 52.38% mean At Risk recall and 30.30% mean At Risk precision in training-only cross-validation.

These are exploratory results, not evidence of deployment readiness. The cross-validation and holdout figures use different evaluation procedures and must not be compared as if they were measured on the same data. See `docs/model_training_and_evaluation.md` for methodology, detailed results and limitations.

## Setup
1. Create and activate a Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Prepare the data: `python -m src.preprocessing`
4. Run the application: `python app.py`

The preprocessing command validates the CSV, creates the target labels, performs a reproducible stratified 80/20 split and configures transformations. It does not fit preprocessing or train a model.

## Research integrity
- Fit preprocessing only on training data, inside each model pipeline.
- Exclude G2 and G3 from predictors to prevent temporal/target leakage.
- Verify that every other predictor would genuinely be available at the prediction point.
- Report actual metrics from reproducible experiments only.
- Protect student data and use anonymised records.
- Treat predictions as decision support, not definitive labels or the sole basis for high-stakes decisions.
- Obtain authorised Nigerian school data and perform independent local validation before considering real-world use.

## Dataset attribution
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licensed under CC BY 4.0.
