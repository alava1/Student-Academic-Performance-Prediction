# User Manual

## Purpose
The application demonstrates a machine-learning estimate of final secondary-school Mathematics performance after the first-period examination. It is an academic prototype, not a validated student screening or decision system.

## 1. Install and start
1. Install Python 3.11 or a compatible version.
2. Open a terminal in the repository folder.
3. Create and activate a virtual environment.
4. Install packages with: pip install -r requirements.txt
5. Generate the local model with: python -m src.train_model
6. Start the website with: python app.py
7. Open http://127.0.0.1:5000 in a browser.

The model file is generated locally and is not included in the Git repository. If the website reports that the model is missing, run the training command and restart the application.

## 2. Generate a prediction
1. Open the home page.
2. Enter the required information in the form.
3. Use the displayed ranges and options. The form validates each entry.
4. Enter the student's first-period Mathematics grade in G1.
5. Submit the form.
6. Review the category and supportive guidance.

The categories are At Risk, Poor, Average, Good and Excellent. They are project-defined labels derived from the final-grade bands in the report.

## 3. Optional local history
The checkbox for anonymous history is optional and unchecked by default. If selected, the app stores only:
- timestamp,
- predicted category,
- model label.

It does not save the submitted predictor values, student name or student identifier. The local history panel displays recent saved summaries. Use Clear local history to remove all entries in the local database.

## 4. Important cautions
- The training data came from two schools in Portugal.
- The model has not been validated on Nigerian school data.
- The model's At Risk recall on the holdout was 25%; many actual At Risk records were missed.
- A prediction can be wrong and must not be treated as a fact.
- Do not enter identifiable real student information into this academic prototype.
- Do not use predictions as the sole basis for admission, discipline, placement, promotion or access to support.
- A qualified educator must review any result and consider the learner's full circumstances.

## 5. Configuration
- MODEL_PATH: path to the locally trained Joblib model.
- DATABASE_PATH: path to the SQLite history database.
- MODEL_VERSION: descriptive label for the model in saved history.
- SECRET_KEY: set a strong random value before any deployment.
- FLASK_DEBUG: set to 1 only for local development; keep disabled for deployment.

This application has not undergone production security review. Do not expose it publicly with the development secret key or use it as a school-wide service without security, privacy, ethics and external-validation work.
