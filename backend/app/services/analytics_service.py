"""Protocol-specific descriptive acoustic analytics, not medical predictions."""
from datetime import timedelta
import numpy as np
from app.services.baseline_service import BASELINE_TRACKED_FEATURES, DEFAULT_SCALE_FLOORS


def build_analytics(observations, required=5):
    observations = sorted(observations, key=lambda row: row['time'])
    timestamps = [row['time'].isoformat() for row in observations]
    features, heatmap, forecasts = {}, {}, {}
    for key in BASELINE_TRACKED_FEATURES:
        values = [row['features'].get(key) for row in observations]
        values = [float(v) if v is not None and np.isfinite(v) else None for v in values]
        if not any(v is not None for v in values):
            continue
        features[key] = values
        reference = [v for row, v in zip(observations, values) if row['eligible'] and v is not None][:required]
        if len(reference) == required:
            median = float(np.median(reference))
            mad = float(np.median(np.abs(np.asarray(reference) - median)))
            scale = max(mad, DEFAULT_SCALE_FLOORS[key])
            heatmap[key] = [None if v is None else round(0.6745 * (v - median) / scale, 3) for v in values]
        else:
            heatmap[key] = [None] * len(values)
        # Aggregate repeated recordings per calendar day; do not extrapolate same-day sessions.
        daily = {}
        for row, v in zip(observations, values):
            if v is not None:
                daily.setdefault(row['time'].date(), []).append(v)
        days = sorted(daily)
        if sum(len(v) for v in daily.values()) < 10 or len(days) < 5 or (days[-1] - days[0]).days < 7:
            forecasts[key] = {'status': 'insufficient_history'}
            continue
        x = np.asarray([(day - days[0]).days for day in days], dtype=float)
        y = np.asarray([np.median(daily[day]) for day in days])
        slope, intercept = np.polyfit(x, y, 1)
        predicted = float(intercept + slope * (x[-1] + 1))
        if not np.isfinite(predicted) or (key != 'hnr' and predicted < 0) or (key == 'pause_ratio' and predicted > 1):
            forecasts[key] = {'status': 'out_of_range'}
            continue
        forecasts[key] = {'status': 'experimental', 'date': (days[-1] + timedelta(days=1)).isoformat(),
                          'value': round(predicted, 4), 'slope_per_day': round(float(slope), 4)}
    return {'timestamps': timestamps, 'features': features, 'heatmap': heatmap, 'forecasts': forecasts,
            'recording_count': len(observations), 'reference_method': 'first eligible measurements in selected history',
            'disclaimer': 'Descriptive acoustic changes only. Experimental extrapolation is not a health prediction.'}
