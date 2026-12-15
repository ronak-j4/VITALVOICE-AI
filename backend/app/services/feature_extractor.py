from typing import Dict, Tuple
import numpy as np
from scipy.fft import rfft, rfftfreq, dct
from scipy.signal import find_peaks

from app.services.audio_processor import ProcessedAudio


FEATURE_UNITS: Dict[str, str] = {
    "pitch_mean": "Hz",
    "pitch_min": "Hz",
    "pitch_max": "Hz",
    "jitter": "%",
    "shimmer": "%",
    "hnr": "dB",
    "rms_energy": "amplitude",
    "zero_crossing_rate": "rate",
    "pause_ratio": "ratio",
    "speech_rate": "onsets/s",
    "mfcc_mean_1": "coeff",
    "mfcc_mean_2": "coeff",
    "mfcc_mean_3": "coeff",
}


class FeatureExtractor:
    """
    Member 4 integration boundary: acoustic feature extraction.
    Uses NumPy/SciPy DSP out of the box and delegates to praat-parselmouth if installed.
    """

    def extract(self, audio: ProcessedAudio, task_type: str = "sustained_vowel") -> Tuple[Dict[str, float], Dict[str, str]]:
        samples = audio.samples.astype(np.float64)
        sr = audio.sample_rate

        if len(samples) < max(2, int(0.04 * sr)) or not np.all(np.isfinite(samples)):
            return {}, FEATURE_UNITS

        # Basic energy & ZCR
        rms_energy = float(np.sqrt(np.mean(samples ** 2) + 1e-12))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(samples))).astype(np.float64)))

        # Frame-level pause ratio & speech onset rate
        frame_len = max(1, int(0.025 * sr))
        n_frames = max(1, len(samples) // frame_len)
        frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        floor, peak = np.percentile(frame_rms, [20, 85])
        silence_thresh = max(float(floor * 1.8 if floor < 0.35 * peak else peak * 0.25), 0.004)
        speech_mask = frame_rms > silence_thresh
        pause_ratio = float(1.0 - np.mean(speech_mask))

        # Approximate speech rate via voiced energy transitions for non-sustained tasks
        transitions = int(np.sum(np.diff(speech_mask.astype(int)) == 1))
        speech_rate = float(transitions / max(audio.duration, 1.0)) if task_type != "sustained_vowel" else 0.0

        # Pitch, Jitter, Shimmer, HNR (Praat Parselmouth if available, else autocorrelation DSP)
        praat_vals = self._try_parselmouth(samples, sr)
        if praat_vals is not None:
            pitch_mean, pitch_min, pitch_max, jitter, shimmer, hnr = praat_vals
        else:
            pitch_mean, pitch_min, pitch_max, jitter, shimmer, hnr = self._dsp_pitch_and_perturbation(samples, sr)

        # Compact spectral envelope summary (3 log-band coefficients analogous to low-order MFCCs)
        mfcc_1, mfcc_2, mfcc_3 = self._spectral_coeffs(samples, sr)

        features = {
            "pitch_mean": pitch_mean,
            "pitch_min": pitch_min,
            "pitch_max": pitch_max,
            "jitter": jitter,
            "shimmer": shimmer,
            "hnr": hnr,
            "rms_energy": round(rms_energy, 5),
            "zero_crossing_rate": round(zcr, 5),
            "pause_ratio": round(pause_ratio, 4),
            "speech_rate": round(speech_rate, 3),
            "mfcc_mean_1": mfcc_1,
            "mfcc_mean_2": mfcc_2,
            "mfcc_mean_3": mfcc_3,
        }
        if task_type != "sustained_vowel":
            for key in ("jitter", "shimmer", "hnr"):
                features.pop(key, None)
        return {k: round(float(v), 5) for k, v in features.items()
                if v is not None and np.isfinite(v)}, FEATURE_UNITS

    def _try_parselmouth(self, samples: np.ndarray, sr: int):
        try:
            import parselmouth  # type: ignore

            snd = parselmouth.Sound(samples, sampling_frequency=sr)
            pitch = snd.to_pitch(pitch_floor=75.0, pitch_ceiling=500.0)
            f0_vals = pitch.selected_array["frequency"]
            f0_vals = f0_vals[f0_vals > 0]
            if len(f0_vals) < 3:
                return None
            point_proc = parselmouth.praat.call(snd, "To PointProcess (periodic, cc)", 75.0, 500.0)
            jitter = parselmouth.praat.call(point_proc, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100.0
            shimmer = parselmouth.praat.call(
                [snd, point_proc], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
            ) * 100.0
            harmonicity = parselmouth.praat.call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
            hnr = parselmouth.praat.call(harmonicity, "Get mean", 0, 0)
            return (
                float(np.mean(f0_vals)),
                float(np.min(f0_vals)),
                float(np.max(f0_vals)),
                float(jitter),
                float(shimmer),
                float(hnr),
            )
        except Exception:
            return None

    def _dsp_pitch_and_perturbation(self, samples: np.ndarray, sr: int):
        frame_len = int(0.04 * sr)
        hop = int(0.01 * sr)
        min_lag = max(1, int(sr / 400.0))
        max_lag = min(frame_len - 1, int(sr / 75.0))

        f0_list = []
        amp_list = []
        hnr_list = []

        for start in range(0, max(1, len(samples) - frame_len), hop):
            frame = samples[start : start + frame_len]
            energy = float(np.mean(frame ** 2))
            if energy < 1e-5:
                continue
            windowed = frame - np.mean(frame)
            acf = np.correlate(windowed, windowed, mode="full")[len(windowed) - 1 :]
            if acf[0] <= 1e-12:
                continue
            acf_norm = acf / acf[0]
            segment = acf_norm[min_lag:max_lag]
            if len(segment) == 0:
                continue
            peaks, _ = find_peaks(acf_norm)
            candidates = peaks[(peaks >= min_lag) & (peaks < max_lag)]
            if not len(candidates):
                continue
            peak_idx = int(candidates[np.argmax(acf_norm[candidates])] - min_lag)
            peak_val = float(segment[peak_idx])
            if peak_val > 0.6:
                lag = min_lag + peak_idx
                f0_list.append(sr / lag)
                amp_list.append(float(np.sqrt(energy)))
                ratio = min(0.999, max(0.001, peak_val))
                hnr_list.append(10.0 * np.log10(ratio / (1.0 - ratio)))

        if len(f0_list) < 2:
            return (None,) * 6
        return float(np.mean(f0_list)), float(np.min(f0_list)), float(np.max(f0_list)), None, None, None

    def _spectral_coeffs(self, samples: np.ndarray, sr: int) -> Tuple[float, float, float]:
        n = int(0.025 * sr)
        hop = int(0.01 * sr)
        frames = np.lib.stride_tricks.sliding_window_view(samples, n)[::hop]
        frames = frames[np.sqrt(np.mean(frames ** 2, axis=1)) > 0.004]
        if not len(frames):
            return None, None, None
        nfft = 512 if n <= 512 else 2 ** int(np.ceil(np.log2(n)))
        power = np.abs(rfft(frames * np.hanning(n), n=nfft, axis=1)) ** 2
        freq = rfftfreq(nfft, 1 / sr)
        mel = lambda f: 2595 * np.log10(1 + f / 700)
        edges = 700 * (10 ** (np.linspace(mel(0), mel(sr / 2), 28) / 2595) - 1)
        filters = np.maximum(0, np.minimum(
            (freq[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
            (edges[2:, None] - freq[None, :]) / (edges[2:, None] - edges[1:-1, None])))
        coeffs = dct(np.log(np.maximum(power @ filters.T, 1e-12)), type=2, norm="ortho", axis=1)
        return tuple(np.mean(coeffs[:, 1:4], axis=0))
