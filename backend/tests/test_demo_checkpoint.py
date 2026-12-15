from app.routes import demo

def test_synthetic_history_is_isolated():
    data = demo.history(user=None)
    assert data['synthetic'] and data['recording_count'] == 12
    assert data['forecasts']['pitch_mean']['status'] == 'experimental'

def test_schema():
    assert len(demo.research_schema(user=None)['features']) == 22
