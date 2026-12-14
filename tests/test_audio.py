import numpy as np
import pytest

from rlp_asr.audio import (
    MAX_CLIP_SECONDS,
    TARGET_SAMPLE_RATE,
    ClipTooLongError,
    check_clip_length,
    load_audio,
)


def test_load_audio_keeps_16k_mono_unchanged(write_wav):
    samples = load_audio(write_wav("a.wav", 1.0))
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert len(samples) == TARGET_SAMPLE_RATE


def test_load_audio_resamples_and_downmixes(write_wav):
    samples = load_audio(write_wav("b.wav", 2.0, sample_rate=44100, channels=2))
    assert samples.ndim == 1
    assert len(samples) == pytest.approx(2 * TARGET_SAMPLE_RATE, abs=2)


def test_clip_under_limit_passes():
    check_clip_length(np.zeros(TARGET_SAMPLE_RATE * 39, dtype=np.float32))


def test_clip_at_limit_is_refused_with_its_duration():
    samples = np.zeros(TARGET_SAMPLE_RATE * MAX_CLIP_SECONDS, dtype=np.float32)
    with pytest.raises(ClipTooLongError, match="40.0 s"):
        check_clip_length(samples)
