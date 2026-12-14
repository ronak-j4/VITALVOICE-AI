from types import SimpleNamespace
from app.services.baseline_service import BaselineService
from app.services.triage_service import TriageService
from app.services.explanation_service import ExplanationService


def test_finite_baseline_and_provisional_abstention():
    service = BaselineService()
    stats = service.compute_baseline_stats([{'pitch_mean': 150}, {'pitch_mean': float('nan')}])
    assert stats['pitch_mean']['recordings_used'] == 1
    row = SimpleNamespace(feature_name='pitch_mean', median=150, mad=0, scale_floor=2, status='provisional')
    assert not service.compare({'pitch_mean': 210}, [row])['available']
    row.status = 'established'
    assert not service.compare({'pitch_mean': None}, [row])['available']
    assert 'pitch_mean' in service.compare({'pitch_mean': 210}, [row])['deviating_features']


def test_quality_abstention_and_emergency_override():
    service = TriageService()
    args = dict(baseline_comparison={}, ml_results={}, quality_passed=False)
    result = service.evaluate(**args)
    assert result['level'] == 'insufficient_quality'
    explanation = ExplanationService().generate(quality={'passed': False}, features={}, ml_results={}, baseline_comparison={}, triage=result)
    assert 'No acoustic assessment' in explanation['summary']
    assert service.evaluate(**args, latest_symptoms={'facial_drooping': True})['level'] == 'emergency'
