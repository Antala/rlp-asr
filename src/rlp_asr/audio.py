"""Loading audio as the 16 kHz mono float32 that the CTC models expect."""

from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile
import soxr

TARGET_SAMPLE_RATE = 16000
# Omnilingual CTC models accept clips under 40 s only.
MAX_CLIP_SECONDS = 40


class ClipTooLongError(ValueError):
    pass


class UnreadableAudioError(ValueError):
    pass


def load_audio(source: Path | BinaryIO) -> np.ndarray:
    """Read any libsndfile format, downmix to mono and resample to 16 kHz."""
    try:
        samples, sample_rate = soundfile.read(source, dtype="float32", always_2d=True)
    except soundfile.LibsndfileError as error:
        raise UnreadableAudioError(error.error_string) from None
    mono = samples.mean(axis=1)
    if sample_rate == TARGET_SAMPLE_RATE:
        return np.ascontiguousarray(mono)
    return soxr.resample(mono, sample_rate, TARGET_SAMPLE_RATE).astype(np.float32)


def duration_seconds(samples: np.ndarray) -> float:
    return len(samples) / TARGET_SAMPLE_RATE


def check_clip_length(samples: np.ndarray) -> None:
    duration = duration_seconds(samples)
    if duration >= MAX_CLIP_SECONDS:
        raise ClipTooLongError(f"clip is {duration:.1f} s; the model needs clips under {MAX_CLIP_SECONDS} s, split it first")
