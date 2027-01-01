# Student Academic Performance Prediction System

A Flask-based academic prototype that estimates secondary-school students' final Mathematics performance from information intended to be available after the first examination. It supports educator review; it does not replace teacher judgement or make high-stakes decisions.

## Scope
- Population: secondary-school students; subject: Mathematics.
- Prediction point: after the first-period examination.
- Input includes G1 (first-period grade) and other provisional student indicators.
- Target: G3, mapped into five project-defined performance categories.
- G2 is excluded as a later-period grade; G3 is the target; absences is excluded because its timing may extend beyond the prediction point.
- Dataset: UCI Student Performance Mathematics file, 395 records from two Portuguese secondary schools. It is not representative of Nigerian schools.

## Performance categories
| G3 score | Category |
|---:|---|
| 0–4 | At Risk |
| 5–9 | Poor |
| 10–12 | Average |
| 13–15 | Good |
| 16–20 | Excellent |

These are project-defined operational bands, not official UCI labels.

## Technology
Python, Flask, scikit-learn, Pandas, NumPy, Joblib, SQLite, HTML and responsive CSS. GitHub Actions automates tests and model experiments.

## Current implementation
- Responsive input form with range and category validation.
- Trained scikit-learn pipeline integration.
- Prediction category and supportive explanatory text.
- Session-based CSRF validation on POST requests.
- Optional SQLite history, requiring explicit opt-in.
- The database stores only timestamp, predicted category and model label; student inputs and identifiers are not stored.
- Local history can be cleared.

## Model results
- Primary model: Random Forest, selected by training-only CV macro-F1 (55.28%).
- Holdout (79 records): 48.10% accuracy, 47.87% balanced accuracy, 47.97% macro-F1; At Risk recall 25.00% (2 of 8).
- Risk-focused alternative: Decision Tree, 52.38% mean At Risk recall and 30.30% mean precision in training-only CV.

These are exploratory results, not evidence of deployment readiness. The risk-focused Decision Tree CV result is not a holdout result. The model is not externally validated for Nigerian schools. See docs/model_training_and_evaluation.md.

## Run locally
1. Clone the repository and open its root folder.
2. Create and activate a Python virtual environment.
3. Install dependencies: pip install -r requirements.txt
4. Train the model: python -m src.train_model
5. Run automated tests: python -m unittest discover -s tests -v
6. Start the app: python app.py
7. Open http://127.0.0.1:5000

The model file is generated locally and is not committed to Git. Set MODEL_PATH to use a different model file. Set SECRET_KEY to a strong random value before deployment. Set DATABASE_PATH to choose the SQLite database location.

## Research report
A five-chapter working draft is available at docs/final_year_project_report.md. Replace its institutional placeholders and follow the department's prescribed structure and referencing style before submission.

## Research integrity and limitations
- Preprocessing is fitted inside training pipelines.
- G2, G3 and absences are excluded from predictors.
- Verify that all remaining predictors are genuinely available at prediction time.
- Do not enter identifiable real student information.
- Predictions are advisory and must not be the sole basis for high-stakes decisions.
- The model uses data from two Portuguese schools. Obtain authorised local data and perform independent Nigerian validation before any real-world use.
- No Nigerian field deployment or formal human-participant usability study has been conducted.

## Dataset attribution
Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. CC BY 4.0.


## Supporting documentation
- Five-chapter report draft: docs/final_year_project_report.md
- System architecture and data flow: docs/system_design.md
- User guide: docs/user_manual.md
- Software test plan and acceptance checklist: docs/test_plan.md
