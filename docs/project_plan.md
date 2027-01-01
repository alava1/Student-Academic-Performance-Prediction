# Project Plan

## Working title
Student Academic Performance Prediction System Using Machine Learning

## Aim
To design and implement a web-based machine-learning system that estimates secondary-school students' final Mathematics performance after their first-period examination, supporting timely educator review.

## Completed scope
- Secondary-school population; Mathematics subject.
- UCI Student Performance Mathematics dataset, 395 records from two Portuguese schools.
- Prediction point after the first-period examination.
- G1 and other provisional student indicators as predictors.
- G3 mapped to five project-defined categories.
- G2 and G3 excluded from predictors; absences excluded because its timing may extend beyond the prediction point.
- Five classifier comparison, primary holdout evaluation and separate At Risk-focused CV experiment.
- Flask web form, validation, model loading and prediction display.
- SQLite anonymous prediction-summary history, saved only with explicit opt-in; submitted features and identifiers are not stored.
- Automated tests and GitHub Actions training/test workflow.
- Five-chapter working report in docs/final_year_project_report.md.

## Category scheme
| G3 score | Category |
|---:|---|
| 0–4 | At Risk |
| 5–9 | Poor |
| 10–12 | Average |
| 13–15 | Good |
| 16–20 | Excellent |

These are project-defined operational bands, not official UCI labels.

## Evaluation summary
Random Forest selected by training-only CV macro-F1 (55.28%). Holdout: 48.10% accuracy, 47.87% balanced accuracy, 47.97% macro-F1; At Risk recall 25.00% (2 of 8). A separate risk-focused Decision Tree achieved 52.38% mean At Risk recall and 30.30% mean precision in training-only CV; this is not a holdout result.

## Remaining academic responsibilities
- Replace report placeholders with supervisor and department information.
- Confirm the institution's chapter structure, citation style and formatting requirements.
- Verify availability timing for all questionnaire predictors.
- Obtain supervisor review of research questions, categories and report.
- Do not claim Nigerian validation or field usability testing; neither has been conducted.

## Research safeguards
No fabricated experiments or human-participant findings. No direct identifiers in model features or anonymous history table. Follow the UCI CC BY 4.0 licence and cite the source. Predictions are advisory only and must not be the sole basis for high-stakes decisions. Obtain authorisation, ethics approval and informed consent before future use of real student data.
