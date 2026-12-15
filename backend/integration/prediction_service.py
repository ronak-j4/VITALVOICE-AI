import math
import numpy as np
import pandas as pd

from integration.hf_model_loader import model_loader, FEATURE_NAMES


def predict_parkinsons(features: dict):

    if not isinstance(features, dict):
        raise TypeError("Features must be supplied as a dictionary.")

    missing = set(FEATURE_NAMES) - set(features.keys())
    extra = set(features.keys()) - set(FEATURE_NAMES)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    if extra:
        raise ValueError(f"Unexpected features: {sorted(extra)}")

    values = {}

    for name in FEATURE_NAMES:

        value = features[name]

        if isinstance(value, bool):
            raise ValueError(f"{name} must be numeric.")

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

        values[name] = value

    model_loader.load()

    input_data = pd.DataFrame(
        [[values[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES
    )

    prediction = int(model_loader.model.predict(input_data)[0])

    decision_score = float(model_loader.model.decision_function(input_data)[0])

    if not math.isfinite(decision_score):
        raise RuntimeError("Non-finite model score.")

    if prediction not in (0, 1):
        raise RuntimeError("Unexpected prediction class.")

    return {
        "prediction": prediction,
        "classification": (
            "Parkinson's-associated pattern"
            if prediction == 1
            else "Healthy-control pattern"
        ),
        "decision_score": round(decision_score, 6),
        "score_type": "SVM decision function, not probability",
        "model_version": model_loader.metadata.get("model_version", "v0.1"),
        "clinical_status": ("Research prototype; not a diagnostic tool"),
    }
