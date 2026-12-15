from dataclasses import dataclass
from math import gcd
from pathlib import Path
import struct
import subprocess
import wave
import numpy as np
from scipy.signal import resample_poly


TARGET_SAMPLE_RATE = 16000


@dataclass
class ProcessedAudio:
    samples: np.ndarray
    sample_rate: int
    duration: float
    channels: int
    source_format: str


class AudioProcessor:
    """Member 4 integration boundary: audio loading, mono conversion, resampling to 16 kHz."""

    SUPPORTED_FORMATS = {"wav", "webm", "ogg", "mp3", "m4a"}

    def load_and_preprocess(self, file_path: str, target_sr: int = TARGET_SAMPLE_RATE) -> ProcessedAudio:
        path = Path(file_path)
        ext = path.suffix.lower().lstrip(".")
        if ext not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported audio format: .{ext}")

        if ext == "wav":
            samples, sr, channels = self._read_wav(path)
        else:
            samples, sr, channels = self._read_ffmpeg(path, target_sr)

        # Convert to mono
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)

        samples = samples.astype(np.float32)
        if len(samples) == 0 or not np.all(np.isfinite(samples)):
            raise ValueError("Audio file contains no samples")

        # Resample to 16 kHz
        if sr != target_sr and sr > 0:
            factor = gcd(sr, target_sr)
            up = target_sr // factor
            down = sr // factor
            samples = resample_poly(samples, up, down).astype(np.float32)
            sr = target_sr

        duration = float(len(samples) / sr) if sr > 0 else 0.0
        return ProcessedAudio(
            samples=samples,
            sample_rate=sr,
            duration=round(duration, 3),
            channels=1,
            source_format=ext,
        )

    def _read_wav(self, path: Path) -> tuple[np.ndarray, int, int]:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sampwidth == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 3:
            # 24-bit PCM
            triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            vals = np.array(
                [struct.unpack("<i", bytes(t) + (b"\xff" if t[2] & 0x80 else b"\x00"))[0] for t in triplets],
                dtype=np.float32,
            )
            data = vals / 8388608.0
        elif sampwidth == 4:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if channels > 1:
            data = data.reshape(-1, channels)
        return data, sr, channels

    def _read_ffmpeg(self, path: Path, target_sr: int) -> tuple[np.ndarray, int, int]:
        # Bound decoded output even for highly compressed input.
        try:
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                 "-map", "0:a:0", "-t", "121", "-ac", "1", "-ar", str(target_sr),
                 "-f", "f32le", "pipe:1"],
                capture_output=True, check=True, timeout=20,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Audio decoding failed; check format and FFmpeg installation") from exc
        return np.frombuffer(result.stdout, dtype="<f4"), target_sr, 1
