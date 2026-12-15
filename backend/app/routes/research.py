import logging
import math
from threading import Lock
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, StrictFloat, StrictInt
from app.core.deps import get_current_user
from integration.hf_model_loader import FEATURE_NAMES

router = APIRouter(prefix="/research", tags=["Research ML"])
_lock = Lock()

class FeatureRequest(BaseModel):
    features: dict[str, StrictFloat | StrictInt]

@router.post("/parkinsons/predict-features")
def predict(body: FeatureRequest, user=Depends(get_current_user)):
    if set(body.features) != set(FEATURE_NAMES) or not all(math.isfinite(v) for v in body.features.values()):
        raise HTTPException(422, "Exactly 22 named finite acoustic features are required.")
    try:
        from integration.prediction_service import predict_parkinsons
        with _lock:
            return predict_parkinsons(body.features)
    except Exception:
        logging.getLogger(__name__).exception("Research inference unavailable")
        raise HTTPException(503, "Research model unavailable; personal monitoring remains operational.")
