"""Small, explicit prediction interface for the trained sklearn pipeline."""


def predict_performance(features, model):
    """Return predicted project category for one validated feature record."""
    if len(features) != 1:
        raise ValueError("Submit exactly one student record at a time.")
    prediction = model.predict(features)
    if len(prediction) != 1:
        raise ValueError("The model returned an unexpected number of predictions.")
    return prediction
