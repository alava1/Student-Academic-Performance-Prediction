# Model Training and Evaluation

## Algorithms
The experiment compares five classifiers:
- Decision Tree
- Random Forest (300 trees)
- Logistic Regression
- Support Vector Machine (RBF kernel)
- K-Nearest Neighbors (5 neighbours)

A DummyClassifier majority-class baseline is also included. Class weighting is used for Decision Tree, Random Forest, Logistic Regression and SVM to help address uneven class frequencies. KNN is retained as an unweighted reference model.

## Experimental protocol
1. Use the fixed, stratified 80/20 train/test split (random state 42).
2. Compare candidates using stratified cross-validation on the training partition only (up to five folds, reduced only if a class has too few training examples).
3. Select the candidate with the highest mean cross-validation macro-F1; balanced accuracy breaks ties.
4. Refit that candidate on the complete training partition.
5. Evaluate the selected model once on the held-out test partition.

The held-out test set is not used to select the winning model. Each estimator is wrapped in a scikit-learn Pipeline so the scaler and one-hot encoder are fitted independently within each cross-validation training fold.

## Metrics
Report accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1 and a confusion matrix. Macro-F1 and balanced accuracy are important because the five target categories are not equally represented.

## Run
```bash
pip install -r requirements.txt
python -m src.train_model
```

## Generated local outputs
- `models/best_model.joblib`
- `results/model_comparison.csv`
- `results/test_metrics.json`
- `results/confusion_matrix.csv`

These generated files are ignored by Git by default. Run the experiment in the project environment before reporting any performance figures. The repository implementation itself does not imply that training has been run or that a model has achieved a particular score.

## Feature availability
G2 and G3 are excluded because they are not valid predictors at the prediction point. `absences` is also excluded because the source field may represent an accumulated count that includes absences after the first examination. Other background and survey fields are provisionally treated as available; the report should verify their collection timing and document this assumption. The source data are from two Portuguese schools, so Nigerian deployment would require local data and validation.
