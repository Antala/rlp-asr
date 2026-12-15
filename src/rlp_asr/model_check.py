"""Checking that a local sherpa-onnx Omnilingual CTC model directory is complete and decodes."""

from pathlib import Path

import numpy as np

from rlp_asr.audio import TARGET_SAMPLE_RATE
from rlp_asr.models import model_directory_files
from rlp_asr.transcribe import SherpaOnnxRecogniser


def check_model(directory: Path, threads: int = 1) -> str:
    """The model's transcript of a generated 1 s tone; raises if a file is missing or the model does not load."""
    # TODO: compare the model's output dimension with tokens.txt once export (step 5 of #5) has onnx to read it.
    model, tokens = model_directory_files(directory)
    try:
        recogniser = SherpaOnnxRecogniser(model, tokens, threads)
    except RuntimeError as error:
        raise ValueError(f"{model} does not load: {error}") from None

    time = np.arange(TARGET_SAMPLE_RATE) / TARGET_SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    return recogniser.transcribe(tone)
