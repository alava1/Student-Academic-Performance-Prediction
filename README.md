# Student Academic Performance Prediction System

A web-based academic project that uses machine learning to estimate secondary-school students' final Mathematics performance from information available after the first examination. The system is intended to support timely academic intervention, not to replace teachers' judgement or make high-stakes decisions.

## Agreed project scope
- **Student population:** Secondary-school students.
- **Subject:** Mathematics.
- **Prediction point:** After the first-period examination.
- **Input grade:** G1 (first-period Mathematics grade), together with other eligible student indicators.
- **Outcome:** G3 (final Mathematics grade), converted into an academic performance category after the grade bands have been justified and documented.
- **G2:** Excluded from model inputs because it is recorded after the chosen prediction point.
- **Dataset:** UCI Student Performance dataset, Mathematics file (`student-mat.csv`). The dataset describes students from two Portuguese secondary schools; it is a research dataset, not a representative sample of Nigerian schools.

The intended display categories are Excellent, Good, Average, Poor and At Risk. Their numerical boundaries are **not yet fixed**. We will inspect the grade distribution and document a defensible grading rule before training. We will not invent thresholds or assume that all five categories are sufficiently represented.

## Dataset source
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licensed under CC BY 4.0. See the [official UCI dataset page](https://archive.ics.uci.edu/dataset/320/student).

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
4. Model training and evaluation using the documented dataset.
5. Performance-category prediction with clear limitations.
6. Summary reports and visualisations.

## Project status
**Initial scaffold created; project scope selected.** The dataset must still be downloaded, audited and explored. No model has been trained and no prediction performance is claimed.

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

The initial application is a scaffold. Model training and live predictions will be enabled after the dataset audit and target-category definition.

## Research integrity
- Do not use synthetic or illustrative records as real research evidence.
- Split data before fitting preprocessing steps.
- Exclude variables that would only be known after the prediction point (notably G2).
- Report actual metrics from reproducible experiments.
- Protect student data and use anonymised records where possible.
- Treat predictions as decision support, not definitive labels.
