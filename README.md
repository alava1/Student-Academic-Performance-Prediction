# Student Academic Performance Prediction System

A Flask-based academic prototype that uses machine learning to estimate secondary-school students' final Mathematics performance from information available after the first examination. It is intended to support timely academic intervention, not to replace teachers' judgement or make high-stakes decisions.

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
- Scikit-learn, Pandas, NumPy, Joblib
- SQLite (database groundwork)
- HTML, CSS, Bootstrap planned for styling; current interface uses responsive HTML/CSS
- Matplotlib for analysis

## Current project status
The Flask prediction interface is implemented. It presents the dataset's eligible input fields, validates submitted values, loads the locally trained scikit-learn pipeline and displays the predicted performance category with supportive guidance.

- **Primary model:** Random Forest, selected by training-only cross-validation macro-F1 (55.28%).
- **Primary holdout result:** 48.10% accuracy and 47.97% macro-F1 on 79 records; At Risk recall was 25.00% (2 of 8).
- **Risk-focused alternative:** Decision Tree, with 52.38% mean At Risk recall and 30.30% mean At Risk precision in training-only cross-validation.

These are exploratory results, not evidence of deployment readiness. Cross-validation and holdout figures use different evaluation procedures and must not be compared as if measured on the same data. See `docs/model_training_and_evaluation.md` for methodology and limitations.

## Run locally

1. Clone or download the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Train the primary model locally (creates the ignored model file):

   ```bash
   python -m src.train_model
   ```

5. Start the Flask application:

   ```bash
   python app.py
   ```

6. Open `http://127.0.0.1:5000` in your browser.

The model file is not committed to Git. The first training run is therefore required on each new local setup. You can set `MODEL_PATH` to use a model file stored elsewhere.

## Research integrity and limitations
- Fit preprocessing only on training data, inside each model pipeline.
- Exclude G2, G3 and absences from predictors to avoid temporal/target leakage.
- Verify that every other predictor would genuinely be available at the prediction point.
- The interface validates values against the observed ranges and categories in the source dataset.
- Do not enter real student-identifiable information into this prototype; records are not saved by the prediction route.
- Treat predictions as decision support, not definitive labels or the sole basis for high-stakes decisions.
- The model was trained on historical records from two Portuguese schools, not Nigerian schools. Obtain authorised local data and perform independent Nigerian validation before considering real-world use.

## Dataset attribution
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licensed under CC BY 4.0.
