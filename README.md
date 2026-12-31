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
The repository contains the dataset, category definition and a leakage-aware preprocessing pipeline. Model training and evaluation are the next implementation stage. No model performance is claimed yet.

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

## Dataset attribution
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licensed under CC BY 4.0.
