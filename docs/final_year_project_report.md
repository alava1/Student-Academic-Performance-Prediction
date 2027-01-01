# STUDENT ACADEMIC PERFORMANCE PREDICTION SYSTEM USING MACHINE LEARNING
## Final-Year Project Report — Working Draft

**Student:** Lawal Yunusa  
**Programme:** Bachelor of Computer Applications  
**Institution:** Hindustan Institute of Technology and Science  
**Department:** [Insert department]  
**Registration number:** [Insert registration number]  
**Supervisor:** [Insert supervisor's name]  
**Academic session:** [Insert session]

> Submission note: This report is a research-grounded working draft assembled from the implemented repository and recorded experiments. Replace bracketed details, apply institutional formatting and obtain supervisor review. It does not claim Nigerian field deployment or a human-participant usability study.

# ABSTRACT
The timely identification of students who may experience academic difficulty can help educators consider supportive interventions before final assessment outcomes are known. This project designs and implements a web-based Student Academic Performance Prediction System using machine learning. The system estimates secondary-school students' final Mathematics performance after the first-period examination and presents the estimate through a Flask web application. The study uses the Mathematics component of the UCI Student Performance dataset, containing 395 records from two Portuguese secondary schools. The final grade (G3) is mapped into five project-defined categories: At Risk, Poor, Average, Good and Excellent. The first-period grade (G1) and selected demographic, family, school and social attributes are used as predictors. G2 and G3 are excluded from the feature matrix because G2 is unavailable at the defined prediction time and G3 is the target; absences is also excluded because its timing may extend beyond the prediction point. Numeric variables are standardised and categorical variables one-hot encoded inside scikit-learn pipelines. Five classifiers—Random Forest, Decision Tree, Support Vector Machine, Logistic Regression and K-Nearest Neighbours—are compared using stratified cross-validation on training data. Random Forest is selected by mean macro-F1. On a 79-record holdout partition, it achieves 48.10% accuracy, 47.87% balanced accuracy and 47.97% macro-F1; recall for the At Risk category is 25.00% (2 of 8 actual At Risk cases). A separate training-only risk-focused experiment selects a Decision Tree with mean At Risk recall of 52.38% and mean precision of 30.30%, subject to an experimental 25% precision floor. The selected model is integrated into a responsive Flask application with input validation and optional SQLite storage of anonymised prediction summaries. The system does not store submitted student features or identifiers. Results remain exploratory because of the small, geographically limited dataset and weak At Risk holdout recall. The prototype is not validated for Nigerian schools and should not be used for high-stakes decisions without authorised local data, independent validation and educator oversight.

**Keywords:** Academic performance prediction, educational data mining, machine learning, Random Forest, Flask, student support, classification.

# CHAPTER ONE: INTRODUCTION

## 1.1 Background of the Study
Education systems generate information about learners through examinations, attendance records, school reports and interactions with educational services. These records can provide evidence about learning progress, but information is often reviewed after an assessment period has ended. When signs of difficulty are identified late, the time available for academic support may be limited. A system that estimates likely academic performance before the final examination may help educators review students who could benefit from additional explanation, practice, counselling or other appropriate support.

Educational data mining applies data analysis and computational methods to educational information. Machine learning is one approach within this field. It enables a computer system to learn statistical patterns from historical examples and use those patterns to estimate an outcome for a new observation. Research reviews describe the use of classification, regression, decision trees, Random Forest, support vector machines and other methods for student performance prediction (López-Zambrano, Lara Torralbo and Romero, 2021; Namoun and Alshanqiti, 2021).

This project develops a prototype for predicting secondary-school students' final Mathematics performance after the first-period examination. It uses the first-period Mathematics grade (G1) together with selected student and school characteristics to estimate a category for the final Mathematics grade (G3). The prediction is intended as an early support signal rather than a definitive judgement about a learner.

The project uses the UCI Student Performance dataset, which contains academic, demographic, social and school-related attributes for students from two Portuguese secondary schools (Cortez, 2008). The Mathematics subset used in this implementation contains 395 records. Because the data were collected in Portugal, the model cannot be assumed to represent Nigerian students or schools. Local validation is necessary before any practical Nigerian use.

## 1.2 Statement of the Problem
Teachers and school administrators may have limited time and resources to identify learners who need additional academic support. Reviewing performance manually can be challenging when student records contain multiple attributes and many learners are assessed within the same period. A final examination result may reveal academic difficulty only after an opportunity for earlier intervention has passed.

A machine-learning system may assist by estimating a likely performance category using information available before the final examination. However, prediction systems can produce incorrect classifications, overlook students who need support, or reflect patterns that do not generalise to a different school population. A useful academic prototype must define its prediction point, avoid using information that would not yet be available, compare suitable algorithms, report class-specific performance and communicate its limitations clearly.

The problem addressed is the absence, within the scope of this prototype, of an integrated web-based tool that demonstrates how historical student information can be processed and used to estimate final Mathematics performance early enough to support educator review.

## 1.3 Aim of the Study
To design and implement a web-based Student Academic Performance Prediction System using machine learning that estimates secondary-school students' final Mathematics performance after the first-period examination.

## 1.4 Objectives of the Study
1. Examine and prepare a secondary-school student performance dataset for machine-learning analysis.
2. Define performance categories from the final Mathematics grade.
3. Train and compare selected supervised machine-learning classification algorithms.
4. Evaluate the selected models using accuracy, balanced accuracy, macro-F1, class-specific precision and recall, and a confusion matrix.
5. Integrate the selected prediction pipeline into a Flask web application.
6. Implement input validation and privacy-conscious optional storage of prediction summaries.
7. Document dataset limitations and identify requirements for future local validation.

## 1.5 Research Questions
1. How can historical student information be prepared to predict final Mathematics performance after the first examination period?
2. Which selected classification algorithm provides the strongest overall cross-validation macro-F1 on training data?
3. How well does the selected model classify the five project-defined categories on a held-out test partition?
4. How can the trained model be integrated into a web application to support educator review?
5. What limitations must be addressed before the prototype can be considered for use in Nigerian schools?

## 1.6 Significance of the Study
Academically, the project demonstrates a machine-learning workflow involving data preparation, feature handling, model comparison, evaluation and web integration. It illustrates why temporal leakage, class imbalance and external validity matter in educational prediction. For educators, the prototype demonstrates a possible way of organising early performance estimates for review. A prediction could prompt a conversation or closer look at a student's learning needs; it must not be used to label, punish, exclude or make a high-stakes decision about a student. For future researchers, the project provides a documented baseline and identifies the need for more representative, authorised and locally collected school data.

## 1.7 Scope of the Study
The study is limited to secondary-school student records, Mathematics, the UCI Student Performance Mathematics dataset, prediction after the first-period examination, five project-defined final-grade categories, five supervised classification algorithms and a Flask web application with optional local storage of anonymous prediction summaries. It does not include deployment in a Nigerian school, live integration with school information systems, student identity management, automatic intervention decisions or proof that the model improves educational outcomes.

## 1.8 Limitations of the Study
The dataset contains 395 Mathematics records from two Portuguese schools. It is relatively small and may not represent other schools, regions, languages, curricula or assessment practices. The At Risk category contains 39 records in the complete dataset and only eight in the holdout partition, making recall estimates unstable. Some demographic and questionnaire attributes may not be collected at the exact prediction time in a real school; their availability must be verified. The model's holdout performance is moderate, and At Risk recall is low. No external validation on Nigerian school data has been conducted.

## 1.9 Definition of Key Terms
- Academic performance: A student's measured achievement in a subject, represented here by the final Mathematics grade.
- Machine learning: Computational methods that learn statistical patterns from data to make predictions.
- Educational data mining: Application of data analysis methods to information generated in educational settings.
- Predictor: An input variable used by a model to estimate an outcome.
- Target variable: The outcome a model is trained to predict.
- Classification: Assignment of an observation to a discrete category.
- Temporal data leakage: Use of information that would not have been available at the intended prediction time.
- Macro-F1: Arithmetic mean of class-level F1 scores, giving each class equal weight.
- At Risk: Project-defined category assigned to final grades from 0 to 4 on the dataset's 0–20 scale.

# CHAPTER TWO: LITERATURE REVIEW

## 2.1 Introduction
This chapter reviews concepts and research relevant to predicting student academic performance. It discusses educational data mining, machine-learning classification, common algorithms, early prediction, evaluation metrics and the dataset adopted for the project.

## 2.2 Educational Data Mining
Educational data mining discovers useful patterns from data generated in educational environments. Such data may include examination grades, attendance, learner characteristics, learning-management-system activity and interactions with instructional resources. The goal is not simply to calculate a score but to understand patterns that may inform teaching, learning support and educational planning.

Namoun and Alshanqiti (2021) reviewed 62 studies on predicting student performance using data mining and learning analytics. They reported that classification and regression approaches were frequently used, with assessment grades, online learning activity and student-related factors among commonly examined predictors. López-Zambrano et al. (2021) reviewed early prediction studies and observed the use of decision trees, Random Forest and support vector machines. Their review also emphasised that prediction timing and the educational system affect which variables are available.

## 2.3 Machine Learning for Student Performance Prediction
Machine-learning algorithms can be trained using historical examples where input attributes and outcomes are known. In supervised classification, each training example has a target category. The model learns relationships between predictors and target labels and assigns a category to a new record.

Student performance prediction can be framed as regression or classification. Regression estimates a numerical grade, while classification estimates a category such as low, average or high performance. This project uses classification because it presents results in five categories intended to be easier to interpret in an early-support interface.

Cortez and Silva (2008) studied student achievement in Portuguese secondary schools and compared data-mining methods for predicting Mathematics and Portuguese performance. Their work used school reports and questionnaire attributes and considered the effect of previous period grades. The UCI repository makes the Student Performance dataset available for research and teaching. It notes that G1 and G2 are strongly related to G3, but using G2 would not be appropriate for this project's first-period prediction point (UCI Machine Learning Repository, n.d.).

## 2.4 Classification Algorithms
**Random Forest:** An ensemble method that combines predictions from multiple decision trees. Aggregation can reduce the instability associated with an individual tree. It achieved the highest mean cross-validation macro-F1 in the primary experiment.

**Decision Tree:** Predicts a category through a sequence of feature-based rules and is relatively interpretable. A separate risk-focused experiment selected a Decision Tree because it achieved the highest mean At Risk recall under the experiment's precision constraint. Its cross-validation variability was substantial.

**Support Vector Machine:** Identifies a decision boundary that separates classes in feature space. The RBF kernel allows nonlinear boundaries. Feature scaling is important for SVM performance.

**Logistic Regression:** Estimates class probabilities using a linear combination of input variables. It is commonly used as a classification baseline.

**K-Nearest Neighbours:** Classifies a record according to labels of nearby training examples. Its performance can be affected by feature scaling, irrelevant variables and the neighbour count.

## 2.5 Early Prediction and Temporal Leakage
A prediction task must specify when a prediction is intended to be made. A model intended to provide an estimate after the first examination must only use variables available at that point. Using a later examination grade gives the model future information and can make evaluation misleading.

This project uses G1 as the available first-period grade and excludes G2 because it is associated with a later assessment period. G3 is the final outcome and is excluded from predictors. Absences is also excluded because the aggregate count may extend beyond the prediction time. Other questionnaire variables are included provisionally, but their actual collection time must be verified before practical use.

## 2.6 Model Evaluation Metrics
Accuracy measures the proportion of all predictions that are correct. It can be misleading when categories contain different numbers of examples. Balanced accuracy averages recall across classes. Precision measures the proportion of predictions for a category that are correct. Recall measures the proportion of actual members of a category that the model identifies. F1-score combines precision and recall through their harmonic mean. Macro-F1 averages class-level F1 scores equally.

This project reports accuracy, balanced accuracy, macro-F1 and per-class precision and recall. A confusion matrix shows how actual categories are distributed across predicted categories. Recall for At Risk receives particular attention because missed cases may not be flagged for educator review.

## 2.7 Review of Related Studies
Cortez and Silva (2008) demonstrated data-mining algorithms for secondary-school performance prediction and highlighted the relevance of previous assessment grades and other student characteristics. Namoun and Alshanqiti (2021) reviewed predictive analytics in education and discussed commonly used input variables and modelling approaches. López-Zambrano et al. (2021) focused on early prediction and found that the timing of available information is important. These studies provide a foundation but do not establish that a model trained on Portuguese data will perform similarly in Nigeria.

## 2.8 Research Gap
Research into academic performance prediction is extensive, but predictive performance depends on dataset characteristics, prediction timing and educational context. This project addresses an implementation gap by combining an explicitly timed prediction workflow, comparative classification and a web-based interface. Its contribution is a reproducible academic prototype and transparent account of limitations, not a validated Nigerian prediction model.

## 2.9 Conceptual Framework
**Input:** G1 and selected student, family, social and school attributes available at the intended prediction time.  
**Process:** Data validation, target categorisation, stratified splitting, feature preprocessing, model training, cross-validation, model selection and prediction.  
**Output:** An estimated category—At Risk, Poor, Average, Good or Excellent—displayed with supportive guidance for educator review.  
**Feedback:** Educator review and, in future work, authorised local data collection and model reassessment.

# CHAPTER THREE: SYSTEM ANALYSIS AND METHODOLOGY

## 3.1 Introduction
This chapter describes the development methodology, data source, system requirements, data preparation, model training, evaluation, architecture and implementation technologies.

## 3.2 Development Methodology
The project follows an iterative experimental development approach: problem definition, dataset inspection, preprocessing, model development, evaluation, web integration and testing. Each stage is documented in the repository to support reproducibility.

## 3.3 Data Source and Description
The project uses the Mathematics file from the UCI Student Performance dataset. The repository describes 649 records across Mathematics and Portuguese datasets from two Portuguese secondary schools. The Mathematics file used here contains 395 records and 33 original columns. Variables include school, student demographics, family background, social information, study time and examination grades. The source reports no missing values (UCI Machine Learning Repository, n.d.). The source is licensed under Creative Commons Attribution 4.0 and is credited to Cortez (2008). The data are geographically limited and are not a substitute for a representative Nigerian dataset.

## 3.4 Target Variable and Category Mapping
The final Mathematics grade G3 is recorded on a 0–20 scale and converted into five project-defined classes:

| G3 score | Category |
|---:|---|
| 0–4 | At Risk |
| 5–9 | Poor |
| 10–12 | Average |
| 13–15 | Good |
| 16–20 | Excellent |

These bands are operational definitions created for this project, not official UCI labels. The dataset's Portuguese grading context commonly treats 10 as a pass threshold; finer divisions are project-specific. The complete dataset contains 39 At Risk, 91 Poor, 134 Average, 91 Good and 40 Excellent records.

## 3.5 Feature Selection and Leakage Prevention
The model uses G1 and selected student, family, social and school-related attributes. G2 is excluded because it represents the second-period grade and is not available at the selected prediction point. G3 is excluded because it defines the target. Absences is excluded because the recorded total may extend beyond the prediction time.

The exact collection time of every questionnaire attribute is not established by the public dataset description. Their inclusion is an assumption for this prototype. A real school implementation would require a feature-availability audit and exclusion of any variable collected after the prediction time.

## 3.6 Data Preprocessing
The data are loaded from a semicolon-delimited CSV file. The preparation code validates the presence of grade columns, checks the final-grade range and rejects empty data. The target is mapped to five categories. Data are divided into training and test partitions using a stratified 80:20 split with random state 2027 for the primary experiment.

Numeric features are standardised using StandardScaler. Categorical features are encoded using OneHotEncoder with unknown categories ignored. Both transformations are fitted inside scikit-learn pipelines during cross-validation and model fitting to prevent validation-fold or holdout information from influencing preprocessing.

## 3.7 Algorithms and Hyperparameter Tuning
Five classifiers are compared: Random Forest, Decision Tree, Support Vector Machine with an RBF kernel, Logistic Regression and K-Nearest Neighbours. Each algorithm has a documented, limited hyperparameter grid. Stratified cross-validation uses up to five folds, depending on the smallest class count in the training data. The primary model is selected using mean cross-validation macro-F1, with balanced accuracy as a secondary measure.

A separate experiment selects configurations using mean At Risk recall, subject to a mean precision floor of 0.25. This threshold is an experimental design choice, not a validated educational policy.

## 3.8 System Requirements
**Functional requirements:** display a web form; validate required values and allowed ranges/categories; load the trained pipeline; return one of five categories; display supportive explanatory text; optionally save an anonymous prediction summary after opt-in; display recent summaries; and allow local history to be cleared.

**Non-functional requirements:** responsive interface; rejection of invalid or unexpected values; session-based CSRF protection; no storage of student inputs or identifiers; reproducible training; clear limitation warnings; and understandable setup errors when the model file is missing.

## 3.9 System Architecture
The system consists of a browser interface, Flask application, input-validation and prediction modules, a saved scikit-learn pipeline and a SQLite database. The browser sends form values to Flask. The application validates input, loads the model and requests a category prediction. The result is returned to the browser. If the user explicitly selects the history option, only the prediction category, timestamp and model label are stored.

Architecture flow:

```
User / Educator
      |
Responsive HTML Form
      |
Flask Application
      +---- Input Validation
      |          |
      |     Feature DataFrame
      |          |
      |     Trained sklearn Pipeline
      |          |
      |     Predicted Category ---> Result Page
      |
      +---- Optional opt-in ---> SQLite Anonymous History
                                  (timestamp, category, model label)
```

## 3.10 Database Design
The SQLite database contains a prediction_history table:

| Field | Type | Purpose |
|---|---|---|
| id | INTEGER PRIMARY KEY | Unique row identifier |
| created_at | TEXT | Database timestamp |
| predicted_category | TEXT | One of the five categories |
| model_version | TEXT | Label identifying the model used |

The database excludes student names, registration numbers and submitted feature values. A record is saved only when the user selects the opt-in checkbox. The local history is not a secure multi-user school records system.

## 3.11 Implementation Technologies
Python is the core language. Pandas and NumPy support data handling. Scikit-learn provides preprocessing, pipelines, cross-validation and classifiers. Joblib saves and loads the model. Flask provides web routing. SQLite stores anonymous prediction summaries. HTML and CSS provide the interface. GitHub Actions automates tests, training and experiment artifact storage.

## 3.12 Testing Strategy
Unit tests cover grade-category boundaries, rejection of out-of-range grades, exclusion of post-prediction fields, form rendering, valid and invalid submissions, missing-model handling, CSRF validation, opt-in history storage and history clearing. An end-to-end integration test submits a sample record through the Flask test client using the real model generated by the training workflow. GitHub Actions executes tests before and after model training so that the real-model test runs when the model file exists.

## 3.13 Ethical and Privacy Considerations
The prototype is intended for academic demonstration. It should not receive identifiable real student records. The optional history feature stores only a predicted category, timestamp and model label, and requires explicit user selection. A prediction is uncertain and must be reviewed by an educator. It must not be the sole basis for admissions, discipline, class placement, progression or denial of support. Future local studies involving students should follow institutional ethics and data-protection requirements and obtain necessary permissions.

# CHAPTER FOUR: SYSTEM IMPLEMENTATION, RESULTS AND DISCUSSION

## 4.1 Introduction
This chapter presents the implemented system, model evaluation and software testing evidence. Reported model results are those recorded in the repository's experiment documentation and generated workflow artifacts.

## 4.2 Implementation Summary
The Flask application presents a responsive form based on the predictor columns used by the trained model. Numeric fields have range checks derived from the training dataset, while categorical fields provide allowed choices. Submitted values are validated and converted into a one-row Pandas DataFrame in the original feature order. The saved scikit-learn pipeline is loaded from the configured model path and used to predict a category.

The result page displays the predicted category and supportive guidance. The interface explains that the model was trained on Portuguese data and is not validated for Nigerian schools. Optional SQLite history records only an anonymous summary after opt-in; raw input features are not stored.

## 4.3 Model Comparison
The primary model-selection experiment uses training-only stratified cross-validation and selects the candidate with the highest mean macro-F1.

| Model | Mean CV Macro-F1 | Mean CV Balanced Accuracy |
|---|---:|---:|
| Random Forest | 55.28% | 56.05% |
| Decision Tree | 53.57% | 54.03% |
| Support Vector Machine | 50.55% | 50.54% |
| Logistic Regression | 47.18% | 47.52% |
| K-Nearest Neighbours | 38.56% | 38.18% |

Random Forest achieved the highest mean cross-validation macro-F1 and was selected as the primary model. This comparison is based on cross-validation within the training partition and is not the same as performance on the holdout test set.

## 4.4 Primary Holdout Evaluation
The selected Random Forest was evaluated on a stratified holdout of 79 records using the seed-2027 split.

| Metric | Result |
|---|---:|
| Accuracy | 48.10% |
| Balanced accuracy | 47.87% |
| Macro-F1 | 47.97% |
| At Risk precision | 33.33% |
| At Risk recall | 25.00% |
| At Risk F1-score | 28.57% |

The model correctly identified 2 of the 8 actual At Risk records in the holdout and missed the other six, which were classified as Poor. This is a material limitation. Although the model demonstrates end-to-end prediction, its At Risk recall is too weak to support operational screening without further development and external validation.

## 4.5 At Risk-Focused Experiment
A separate training-only cross-validation experiment selected configurations using mean At Risk recall, subject to a mean precision floor of 25%.

| Model | Mean At Risk Recall | Mean At Risk Precision |
|---|---:|---:|
| Decision Tree | 52.38% | 30.30% |
| Random Forest | 39.05% | 28.67% |
| Support Vector Machine | 38.57% | 32.83% |
| Logistic Regression | 35.71% | 28.78% |
| K-Nearest Neighbours | 16.19% | 29.05% |

The Decision Tree achieved the highest mean At Risk recall in this experiment. Its recall standard deviation was 20.48 percentage points, indicating substantial variation between folds. These are training-only cross-validation estimates, not independent test results. The risk-focused Decision Tree is an alternative for further investigation, not a proven replacement for the primary Random Forest. The 25% precision floor is an experimental trade-off rather than an established policy threshold.

## 4.6 Discussion of Findings
The results show that the tested algorithms learned some predictive signal, but overall holdout performance remained moderate. Random Forest ranked first under the primary macro-F1 selection rule. However, its At Risk recall of 25% means that most actual At Risk records in the small holdout were not identified. This demonstrates why overall accuracy alone is insufficient for educational prediction.

The separate Decision Tree experiment produced a higher cross-validation estimate for At Risk recall, but fold-to-fold variability was high. This suggests a direction for further research rather than a definitive solution. Future evaluation should use a larger dataset and an untouched external test set from the intended school population.

## 4.7 Software Testing Results
The GitHub Actions workflow associated with commit 84b48445dd40a405755ce4c35e92bfabb8667fed completed successfully. The workflow reported successful dependency installation, automated unit tests, model training and evaluation, the Flask test using the newly trained model, risk-focused cross-validation and experiment artifact upload. The automated suite includes preprocessing checks, web-form and prediction-route tests, privacy-history tests, CSRF checks and a real-model integration test. This demonstrates that the code passed automated checks in the configured CI environment; it does not replace usability testing with teachers or students.

## 4.8 Limitations of the Implemented System
1. The dataset is limited to two Portuguese schools.
2. The Mathematics subset contains only 395 records.
3. The At Risk class is small, and holdout recall is low.
4. Feature collection timing is not verified for every questionnaire variable.
5. The model has not been externally validated using Nigerian school data.
6. The interface has been tested automatically, but no formal usability study with educators or students has been conducted.
7. The local SQLite history is not designed for concurrent multi-user school deployment.
8. Model predictions are estimates and may be wrong.

# CHAPTER FIVE: SUMMARY, CONCLUSION AND RECOMMENDATIONS

## 5.1 Summary
This project designed and implemented a web-based system for estimating secondary-school students' final Mathematics performance after the first-period examination. The UCI Mathematics dataset was inspected and prepared, and the final grade was converted into five project-defined categories. Five machine-learning classifiers were trained and compared using stratified cross-validation. Random Forest was selected by mean macro-F1 and integrated into a Flask application. The application validates input values, returns a category estimate, displays supportive guidance and optionally stores anonymous prediction summaries in SQLite after user opt-in.

## 5.2 Conclusion
The project demonstrates that a machine-learning classification pipeline can be integrated into a web application to estimate student academic performance using information intended to be available before the final examination. The primary Random Forest achieved 48.10% accuracy and 47.97% macro-F1 on the held-out test partition. However, its 25.00% recall for the At Risk category indicates that the current model misses many students in that category. A separate Decision Tree experiment showed a higher training-only cross-validation estimate for At Risk recall, but substantial variability remains.

The system fulfils the academic objective of producing a working prototype and documenting a comparative modelling experiment. It does not establish a reliable operational tool for Nigerian schools. It should be regarded as a proof of concept requiring improved data, independent validation, educator involvement and careful governance.

## 5.3 Recommendations
1. Collect a larger, representative and authorised Mathematics dataset from Nigerian secondary schools.
2. Verify that every predictor is available at the exact time when prediction is intended.
3. Evaluate models using school-level or time-based external validation where feasible.
4. Investigate false negatives in the At Risk category and assess cost-sensitive learning without an unacceptably high false-positive burden.
5. Report per-class precision, recall, F1-score and calibration rather than relying on accuracy alone.
6. Involve teachers and education specialists in defining meaningful categories and interpreting predictions.
7. Conduct a formal usability evaluation before introducing the system into school workflows.
8. Apply ethics approval, consent, data minimisation, access control and retention policies before handling real student data.
9. Do not use a predicted category as the sole basis for admissions, discipline, promotion, placement or access to support.
10. Retrain and monitor the model only when adequate, authorised and representative data become available.

## 5.4 Suggestions for Further Research
Future work may investigate ordinal classification, grade regression, probability calibration, explainable machine learning and fairness analysis across student groups. Research could compare models using local school data and investigate whether early predictions, when interpreted by educators, improve access to appropriate support. Any claimed educational benefit should be established through a properly designed evaluation rather than inferred from predictive metrics.

# REFERENCES
Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T.

Cortez, P., & Silva, A. M. G. (2008). Using data mining to predict secondary school student performance. Proceedings of the 5th Annual Future Business Technology Conference (FUBUTEC 2008), 5–12.

López-Zambrano, J., Lara Torralbo, J. A., & Romero, C. (2021). Early prediction of student learning performance through data mining: A systematic review. Psicothema, 33(3), 456–465. https://doi.org/10.7334/psicothema2021.62.

Namoun, A., & Alshanqiti, A. (2021). Predicting student performance using data mining and learning analytics techniques: A systematic literature review. Applied Sciences, 11(1), 237. https://doi.org/10.3390/app11010237.

UCI Machine Learning Repository. (n.d.). Student Performance. https://archive.ics.uci.edu/dataset/320/student.

# APPENDIX A: CORE SYSTEM TESTS
The repository includes automated tests for grade-category boundaries and invalid grade rejection; exclusion of G2, G3 and absences from predictors; Flask home-page rendering and form submission; input validation and missing-model handling; explicit opt-in for anonymous prediction history; CSRF token enforcement; clearing local history; and end-to-end prediction through the Flask test client using the trained model.

# APPENDIX B: REPRODUCIBILITY
From the repository root:

```bash
python -m venv .venv
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.train_model
python -m unittest discover -s tests -v
python -m src.risk_analysis
python app.py
```

Open http://127.0.0.1:5000 in a browser. The model is generated locally and is not committed as a binary file. Set SECRET_KEY to a strong random value before deployment. Do not deploy the prototype for real student decisions without external validation and a formal privacy and security review.
