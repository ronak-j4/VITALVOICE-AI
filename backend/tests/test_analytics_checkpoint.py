from datetime import datetime, timedelta, timezone
from app.services.analytics_service import build_analytics


def rows(n, spacing=1):
    return [{'time': datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i*spacing),
             'eligible': i < 5, 'features': {'pitch_mean': 150 + i}} for i in range(n)]


def test_analytics_alignment_and_reference():
    data = rows(6)
    data[-1]['features']['pitch_mean'] = float('nan')
    result = build_analytics(data)
    assert len(result['timestamps']) == len(result['features']['pitch_mean']) == 6
    assert result['heatmap']['pitch_mean'][-1] is None
    assert result['heatmap']['pitch_mean'][2] == 0
    assert result['forecasts']['pitch_mean']['status'] == 'insufficient_history'


def test_forecast_requires_longitudinal_history():
    assert build_analytics(rows(10, 0))['forecasts']['pitch_mean']['status'] == 'insufficient_history'
    forecast = build_analytics(rows(10))['forecasts']['pitch_mean']
    assert forecast['status'] == 'experimental'
    assert forecast['value'] == 160
    assert build_analytics([])['features'] == {}
