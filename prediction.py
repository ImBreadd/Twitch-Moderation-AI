ALLOWED = 0
BANNABLE = 1
LABELS = {ALLOWED: "allowed", BANNABLE: "bannable"}


def predict_label(model, features):
    """Classify a single vectorized message and return ALLOWED or BANNABLE.

    Raises ValueError if the model returns anything other than one 0 or 1.
    """
    predictions = model.predict(features)
    if len(predictions) != 1:
        raise ValueError(f"Expected 1 prediction, got {len(predictions)}")

    # Check before converting, as int() would silently turn 0.5 into 0.
    # Labels can be floats (0.0/1.0) because the CSV has missing values.
    prediction = predictions[0]
    if prediction not in LABELS:
        raise ValueError(f"Unexpected prediction: {prediction!r}")
    return int(prediction)
