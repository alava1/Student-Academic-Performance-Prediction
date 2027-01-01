# System Design and Diagrams

## 1. Context diagram

```mermaid
flowchart LR
    E[Educator / Research User] -->|Enters student attributes| W[Flask Web Application]
    W -->|Prediction request| M[Trained ML Pipeline]
    M -->|Predicted category| W
    W -->|Result and guidance| E
    W -->|Opt-in summary only| DB[(SQLite History)]
    DB -->|Recent anonymous summaries| W
```

## 2. Application component diagram

```mermaid
flowchart TD
    A[Browser: HTML and CSS] --> B[Flask Routes]
    B --> C[CSRF Validation]
    C --> D[Input Validation]
    D --> E[One-row Pandas DataFrame]
    E --> F[Joblib Model Loader]
    F --> G[Scikit-learn Pipeline]
    G --> H[Predicted Category]
    H --> I[Result Template]
    H -->|Only if user opts in| J[(SQLite prediction_history)]
    J --> K[Local History View]
```

## 3. Prediction process

```mermaid
flowchart TD
    A([Start]) --> B[Open prediction form]
    B --> C[Enter eligible student attributes]
    C --> D{All values valid?}
    D -- No --> E[Show validation message]
    E --> C
    D -- Yes --> F[Load trained pipeline]
    F --> G{Model file available?}
    G -- No --> H[Show training/setup instruction]
    G -- Yes --> I[Predict performance category]
    I --> J[Display estimate and guidance]
    J --> K{User opted to save summary?}
    K -- Yes --> L[Save timestamp, category and model label]
    K -- No --> M[Do not save record]
    L --> N([End])
    M --> N
```

## 4. Database entity relationship diagram

```mermaid
erDiagram
    PREDICTION_HISTORY {
        INTEGER id PK
        TEXT created_at
        TEXT predicted_category
        TEXT model_version
    }
```

The database is intentionally minimal. It does not contain student names, identifiers or submitted predictor values. Records are created only when the user explicitly opts in. This local audit table is not a multi-user student information system.

## 5. Model pipeline

```mermaid
flowchart LR
    A[Raw predictor columns] --> B[ColumnTransformer]
    B --> C[Numeric: StandardScaler]
    B --> D[Categorical: OneHotEncoder]
    C --> E[Combined transformed features]
    D --> E
    E --> F[Random Forest Classifier]
    F --> G[One of five project categories]
```

## 6. Prediction timing and leakage controls

- G1 is retained because it is the first-period Mathematics grade.
- G2 is excluded because it is a later-period grade.
- G3 is excluded from predictors because it defines the target.
- absences is excluded because its aggregate count may include time after the first-period prediction point.
- Availability timing of remaining questionnaire variables is not proven by the source data description and must be checked before local deployment.
