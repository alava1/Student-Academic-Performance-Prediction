"""Prediction interface for the trained and validated model."""


def predict_performance(features, model):
    """Return a model prediction for a validated feature record."""
    return model.predict(features)
