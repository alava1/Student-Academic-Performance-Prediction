"""Tests for the Flask prediction interface."""
import unittest
from unittest.mock import patch

import app as flask_app


class FakeModel:
    def predict(self, features):
        self.features = features
        return ["Average"]


class PredictionAppTests(unittest.TestCase):
    def setUp(self):
        flask_app.app.config.update(TESTING=True)
        self.client = flask_app.app.test_client()

    def test_home_page_displays_form(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Generate a prediction", response.data)
        self.assertIn(b"First-period Mathematics grade", response.data)

    def test_valid_submission_returns_prediction(self):
        fields = flask_app.get_form_fields()
        payload = {
            field["name"]: (
                str(field["default"]) if field["kind"] == "number"
                else field["default"]
            )
            for field in fields
        }
        with patch("app.load_trained_model", return_value=FakeModel()):
            response = self.client.post("/predict", data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"MODEL ESTIMATE", response.data)
        self.assertIn(b"Average", response.data)

    def test_invalid_category_is_rejected(self):
        fields = flask_app.get_form_fields()
        payload = {
            field["name"]: (
                str(field["default"]) if field["kind"] == "number"
                else field["default"]
            )
            for field in fields
        }
        categorical = next(field for field in fields if field["kind"] == "select")
        payload[categorical["name"]] = "not-a-valid-option"
        response = self.client.post("/predict", data=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Choose a valid option", response.data)

    def test_missing_model_shows_setup_instruction(self):
        fields = flask_app.get_form_fields()
        payload = {
            field["name"]: (
                str(field["default"]) if field["kind"] == "number"
                else field["default"]
            )
            for field in fields
        }
        with patch("app.load_trained_model", side_effect=FileNotFoundError("Train the model first.")):
            response = self.client.post("/predict", data=payload)
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Train the model first", response.data)


if __name__ == "__main__":
    unittest.main()
