from app.services import gemini_service
from app.services.explanation_service import ExplanationService


def test_gemini_allowlist_and_fallback(monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    assert gemini_service.select_recording_tip(True, False) is None
    monkeypatch.setenv('GEMINI_API_KEY', 'test')
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {'candidates': [{'content': {'parts': [{'text': self.choice}]}}]}
    response = Response()
    monkeypatch.setattr(gemini_service.httpx, 'post', lambda *a, **k: response)
    response.choice = 'quiet'
    assert gemini_service.select_recording_tip(False, False) == gemini_service.TIPS['quiet']
    response.choice = 'invented diagnosis'
    assert gemini_service.select_recording_tip(True, True) is None


def test_emergency_never_calls_gemini(monkeypatch):
    def fail(*args): raise AssertionError('external call on emergency')
    monkeypatch.setattr('app.services.explanation_service.select_recording_tip', fail)
    result = ExplanationService().generate(quality={'passed': False}, features={}, ml_results={},
        baseline_comparison={}, triage={'level': 'emergency', 'recommendation': 'Seek immediate care'})
    assert result['triage_level'] == 'emergency'
    assert result['recording_tip_source'] == 'deterministic'
