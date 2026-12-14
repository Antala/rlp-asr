import io
from pathlib import Path

import numpy as np
import pytest
import soundfile


def sine(seconds: float, sample_rate: int = 16000, channels: int = 1) -> np.ndarray:
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = (0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    if channels == 1:
        return tone
    return np.stack([tone] * channels, axis=1)


def wav_bytes(seconds: float, sample_rate: int = 16000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, sine(seconds, sample_rate, channels), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@pytest.fixture
def write_wav(tmp_path: Path):
    def write(name: str, seconds: float, sample_rate: int = 16000, channels: int = 1) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wav_bytes(seconds, sample_rate, channels))
        return path

    return write
