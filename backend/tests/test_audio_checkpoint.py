import shutil
import subprocess
import wave
import numpy as np
import pytest
from app.services.audio_processor import AudioProcessor, ProcessedAudio
from app.services.feature_extractor import FeatureExtractor
from app.services.quality_checker import QualityChecker


def signal(seconds=3, frequency=150):
    return (0.4 * np.sin(2*np.pi*frequency*np.arange(int(seconds*16000))/16000)).astype(np.float32)


def audio(x):
    return ProcessedAudio(x, 16000, len(x)/16000, 1, 'wav')


def test_short_and_silence():
    assert not QualityChecker().evaluate(audio(signal(.01))).passed
    assert FeatureExtractor().extract(audio(signal(.01)))[0] == {}
    assert 'pitch_mean' not in FeatureExtractor().extract(audio(np.zeros(48000)))[0]


def test_tone():
    x = audio(signal())
    assert QualityChecker().evaluate(x).passed
    features, _ = FeatureExtractor().extract(x)
    assert features['pitch_mean'] == pytest.approx(150, abs=3)
    assert features['pause_ratio'] < .1
    assert all(np.isfinite(v) for v in features.values())
    assert 'jitter' not in FeatureExtractor().extract(x, 'connected_speech')[0]


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='FFmpeg unavailable')
def test_browser_audio(tmp_path):
    wav = tmp_path / 'tone.wav'
    with wave.open(str(wav), 'wb') as f:
        f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        f.writeframes((signal()*32767).astype('<i2').tobytes())
    webm = tmp_path / 'tone.webm'
    subprocess.run(['ffmpeg','-v','error','-i',str(wav),'-c:a','libopus',str(webm)],check=True)
    decoded = AudioProcessor().load_and_preprocess(str(webm))
    assert decoded.sample_rate == 16000
    assert decoded.duration == pytest.approx(3, abs=.1)
    assert FeatureExtractor().extract(decoded)[0]['pitch_mean'] == pytest.approx(150, abs=3)
