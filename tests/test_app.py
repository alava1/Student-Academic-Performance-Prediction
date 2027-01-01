"""Tests for Flask predictions, anonymous history and CSRF protection."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import app as flask_app
from src.database import get_recent_predictions, init_db, save_prediction


class FakeModel:
    def predict(self, features):
        self.features = features
        return ["Average"]


class PredictionAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        flask_app.app.config.update(TESTING=True, DATABASE_PATH=str(Path(self.temp_dir.name) / "test.db"), SECRET_KEY="unit-test-secret")
        self.client = flask_app.app.test_client()
        init_db(flask_app.app.config["DATABASE_PATH"])

    def tearDown(self):
        self.temp_dir.cleanup()

    def form_payload(self):
        self.client.get("/")
        fields = flask_app.get_form_fields()
        payload = {f["name"]: (str(f["default"]) if f["kind"] == "number" else f["default"]) for f in fields}
        with self.client.session_transaction() as session:
            payload["csrf_token"] = session.get("_csrf_token")
        return payload

    def test_home_page_displays_form(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Generate a prediction", response.data)
        self.assertIn(b"First-period Mathematics grade", response.data)

    def test_valid_submission_returns_prediction(self):
        with patch("app.load_trained_model", return_value=FakeModel()):
            response = self.client.post("/predict", data=self.form_payload())
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"MODEL ESTIMATE", response.data)
        self.assertIn(b"Average", response.data)

    def test_opt_in_saves_only_anonymous_summary(self):
        payload = self.form_payload()
        payload["save_history"] = "yes"
        with patch("app.load_trained_model", return_value=FakeModel()):
            response = self.client.post("/predict", data=payload)
        self.assertEqual(response.status_code, 200)
        rows = get_recent_predictions(flask_app.app.config["DATABASE_PATH"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["predicted_category"], "Average")
        self.assertNotIn("G1", rows[0])

    def test_history_is_not_saved_without_opt_in(self):
        with patch("app.load_trained_model", return_value=FakeModel()):
            self.client.post("/predict", data=self.form_payload())
        self.assertEqual(get_recent_predictions(flask_app.app.config["DATABASE_PATH"]), [])

    def test_invalid_category_is_rejected(self):
        payload = self.form_payload()
        categorical = next(f for f in flask_app.get_form_fields() if f["kind"] == "select")
        payload[categorical["name"]] = "not-a-valid-option"
        response = self.client.post("/predict", data=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Choose a valid option", response.data)

    def test_missing_model_shows_setup_instruction(self):
        with patch("app.load_trained_model", side_effect=FileNotFoundError("Train the model first.")):
            response = self.client.post("/predict", data=self.form_payload())
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Train the model first", response.data)

    def test_missing_csrf_token_is_rejected(self):
        self.assertEqual(self.client.post("/history/clear", data={}).status_code, 400)

    def test_history_clear_requires_valid_token_and_removes_rows(self):
        database = flask_app.app.config["DATABASE_PATH"]
        save_prediction(database, "Good", "test-model")
        payload = self.form_payload()
        response = self.client.post("/history/clear", data={"csrf_token": payload["csrf_token"]})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(get_recent_predictions(database), [])


if __name__ == "__main__":
    unittest.main()
