# Project Plan

## Working title
Student Academic Performance Prediction System Using Machine Learning

## Aim
To design and implement a web-based system that analyses selected student academic indicators and predicts an appropriately defined academic performance outcome to support timely academic intervention.

## Objectives
1. Review literature on student academic performance prediction and educational data mining.
2. Identify a suitable dataset and define a prediction target and prediction point.
3. Prepare and explore the data using reproducible preprocessing.
4. Train and compare suitable supervised machine-learning models.
5. Evaluate the selected model on held-out data using appropriate metrics.
6. Integrate the validated model into a Flask application.
7. Provide student-record management and prediction reports.
8. Test the application and document limitations, privacy and responsible use.

## Scope
The proposed system focuses on prediction from approved academic indicators. The final target, input variables, user roles and performance categories will be fixed after reviewing the available dataset and academic requirements.

## Methodology outline
- Dataset audit and data dictionary.
- Exploratory data analysis.
- Train/validation/test split before model fitting.
- Preprocessing fitted on training data only.
- Baseline model and comparison models.
- Appropriate classification or regression metrics, depending on the target.
- Integration only after model evaluation.
- Functional and usability testing.

## Research safeguards
- No fabricated experimental results.
- No use of information recorded after the prediction point.
- No direct identifiers in model features.
- Predictions are advisory and must not be used as the sole basis for disciplinary, admission or progression decisions.
- Dataset provenance, consent/permission and limitations must be documented.

## Decisions still required
1. Institution and academic level the project represents.
2. Dataset source and permission to use it.
3. Prediction target (for example, final grade band or final examination score).
4. Timing of prediction (early semester, mid-semester or end of term).
5. Required project format and chapter structure.
