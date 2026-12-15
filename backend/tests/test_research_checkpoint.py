import pytest
from fastapi import HTTPException
from app.routes.research import predict, FeatureRequest
from integration.hf_model_loader import FEATURE_NAMES

def test_research_rejects_incomplete_features():
    with pytest.raises(HTTPException) as exc:
        predict(FeatureRequest(features={}), user=None)
    assert exc.value.status_code == 422

def test_research_feature_contract():
    assert len(set(FEATURE_NAMES)) == 22
