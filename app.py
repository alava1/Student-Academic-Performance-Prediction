"""Flask interface for the student academic performance prototype."""
from pathlib import Path
import hmac
import secrets
import joblib
import pandas as pd
from flask import Flask, abort, redirect, render_template, request, session, url_for
from config import Config
from src.database import clear_history, get_recent_predictions, init_db, save_prediction
from src.preprocessing import EXCLUDED_PREDICTORS, load_dataset
from src.predict import predict_performance

app = Flask(__name__)
app.config.from_object(Config)

FIELD_LABELS = {
    "school": "School", "sex": "Student sex", "age": "Age",
    "address": "Home area", "famsize": "Family size", "Pstatus": "Parents' cohabitation status",
    "Medu": "Mother's education level", "Fedu": "Father's education level",
    "Mjob": "Mother's occupation", "Fjob": "Father's occupation",
    "reason": "Reason for choosing this school", "guardian": "Student's guardian",
    "traveltime": "Travel time to school", "studytime": "Weekly study time",
    "failures": "Past class failures", "schoolsup": "Extra school support",
    "famsup": "Family educational support", "paid": "Extra paid classes",
    "activities": "Extracurricular activities", "nursery": "Attended nursery school",
    "higher": "Wants higher education", "internet": "Internet access at home",
    "romantic": "In a romantic relationship", "famrel": "Family relationship quality",
    "freetime": "Free time after school", "goout": "Going out with friends",
    "Dalc": "Workday alcohol consumption indicator", "Walc": "Weekend alcohol consumption indicator",
    "health": "Self-reported health", "G1": "First-period Mathematics grade",
}
GUIDANCE = {
    "At Risk": "The model estimates a higher likelihood of a very low final grade. Consider timely, supportive academic follow-up.",
    "Poor": "The model estimates that the final grade may be below the project's satisfactory range. Additional learning support may help.",
    "Average": "The model estimates performance within the project's average range. Continue monitoring progress.",
    "Good": "The model estimates performance within the project's good range. Encourage consistent study habits.",
    "Excellent": "The model estimates performance within the project's excellent range. Continue providing appropriate academic challenges.",
}


def get_form_fields():
    frame = load_dataset()
    fields = []
    for name in frame.drop(columns=list(EXCLUDED_PREDICTORS), errors="ignore").columns:
        series = frame[name]
        field = {"name": name, "label": FIELD_LABELS.get(name, name), "help": ""}
        if pd.api.types.is_numeric_dtype(series):
            low, high = int(series.min()), int(series.max())
            field.update({"kind": "number", "min": low, "max": high, "default": int(series.median())})
            if name == "G1":
                field["help"] = "Enter the first-period Mathematics grade (0–20 scale)."
            elif name in {"Medu", "Fedu"}:
                field["help"] = "0 = none; 1 = primary; 2 = lower secondary; 3 = upper secondary; 4 = higher education."
            elif name == "studytime":
                field["help"] = "1 = less than 2 hours; 2 = 2–5 hours; 3 = 5–10 hours; 4 = more than 10 hours per week."
            elif name in {"Dalc", "Walc"}:
                field["help"] = "Self-reported scale from 1 (very low) to 5 (very high); not a diagnosis."
            else:
                field["help"] = f"Use a value from {low} to {high}, matching the dataset scale."
        else:
            options = sorted(series.dropna().astype(str).unique().tolist())
            field.update({"kind": "select", "options": options, "default": options[0]})
        fields.append(field)
    return fields


def build_input_record(form, fields):
    record, errors = {}, []
    allowed = {field["name"] for field in fields}
    unexpected = set(form.keys()) - allowed - {"csrf_token", "save_history"}
    if unexpected:
        errors.append("The form contains unexpected fields. Reload and try again.")
    for field in fields:
        name, raw = field["name"], form.get(field["name"], "").strip()
        if not raw:
            errors.append(f"{field['label']} is required.")
            continue
        if field["kind"] == "number":
            try:
                value = int(raw)
            except ValueError:
                errors.append(f"{field['label']} must be a whole number.")
                continue
            if not field["min"] <= value <= field["max"]:
                errors.append(f"{field['label']} must be between {field['min']} and {field['max']}.")
                continue
            record[name] = value
        elif raw not in field["options"]:
            errors.append(f"Choose a valid option for {field['label']}.")
        else:
            record[name] = raw
    if errors:
        raise ValueError(" ".join(errors))
    return pd.DataFrame([record], columns=[field["name"] for field in fields])


def load_trained_model():
    path = Path(app.config["MODEL_PATH"])
    if not path.is_file():
        raise FileNotFoundError("The trained model is not installed. Run 'python -m src.train_model' from the project folder, then restart the app.")
    return joblib.load(path)


def csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@app.before_request
def prepare_request():
    init_db(app.config["DATABASE_PATH"])
    if request.method == "POST":
        supplied, expected = request.form.get("csrf_token", ""), session.get("_csrf_token", "")
        if not expected or not hmac.compare_digest(supplied, expected):
            abort(400, description="The form security token is missing or invalid. Reload the page.")


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": csrf_token}


@app.get("/")
def index():
    return render_template("index.html", fields=get_form_fields(), result=None, error=None,
                           form_data={}, history=get_recent_predictions(app.config["DATABASE_PATH"]))


@app.post("/predict")
def predict():
    fields, form_data = get_form_fields(), request.form.to_dict()
    try:
        record = build_input_record(request.form, fields)
        prediction = str(predict_performance(record, load_trained_model())[0])
        if prediction not in GUIDANCE:
            raise ValueError("The model returned an unknown performance category.")
        if request.form.get("save_history") == "yes":
            save_prediction(app.config["DATABASE_PATH"], prediction,
                            app.config.get("MODEL_VERSION", "random-forest-primary"))
        result = {"category": prediction, "description": GUIDANCE[prediction]}
        return render_template("index.html", fields=fields, result=result, error=None,
                               form_data=form_data,
                               history=get_recent_predictions(app.config["DATABASE_PATH"]))
    except (ValueError, FileNotFoundError, OSError, AttributeError) as exc:
        return render_template("index.html", fields=fields, result=None, error=str(exc),
                               form_data=form_data,
                               history=get_recent_predictions(app.config["DATABASE_PATH"])), (
                                   400 if isinstance(exc, ValueError) else 503)


@app.post("/history/clear")
def history_clear():
    clear_history(app.config["DATABASE_PATH"])
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=app.config["DEBUG"])
