# Student Academic Performance Prediction System

A web-based academic project that will use machine learning to analyse student academic indicators and estimate performance categories. The system is intended to support early academic intervention, not to replace teachers' judgement or make high-stakes decisions about students.

## Proposed technology
- Python
- Flask
- Scikit-learn
- Pandas and NumPy
- SQLite
- HTML, CSS and Bootstrap
- Matplotlib

## Planned capabilities
1. Secure administrator access.
2. Student record management.
3. Academic data entry and validation.
4. Model training and evaluation using a documented dataset.
5. Performance prediction with an explanation of the result's limitations.
6. Summary reports and visualisations.

## Project status
**Initial scaffold created.** The dataset, target definition, model selection and measured evaluation results have not yet been finalised. No prediction performance is claimed at this stage.

## Repository structure
```
app.py
config.py
requirements.txt
data/
  README.md
docs/
  project_plan.md
models/
  README.md
src/
  __init__.py
  database.py
  preprocessing.py
  train_model.py
  predict.py
templates/
  index.html
static/
  css/style.css
```

## Setup
1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `python app.py`
4. Open the local address printed in the terminal.

The initial application is a scaffold. Model training and live predictions will be enabled after the dataset and target variable are approved.

## Research integrity
- Do not use synthetic or illustrative records as real research evidence.
- Keep training, validation and test data separate.
- Avoid data leakage by excluding variables that would only be known after the prediction point.
- Report actual metrics from reproducible experiments.
- Protect student data and use anonymised records where possible.
- Predictions should be treated as decision support, not definitive labels.
