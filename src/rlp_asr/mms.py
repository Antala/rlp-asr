"""Meta MMS-1B-all with the Western Kayah adapter.

The weights are CC-BY-NC 4.0: use them for internal evaluation only and never
redistribute them or make them a required dependency. Install with `uv sync --extra mms`.
"""

import numpy as np

from rlp_asr.audio import TARGET_SAMPLE_RATE

MODEL_ID = "facebook/mms-1b-all"
ADAPTER = "kyu"


class MmsRecogniser:
    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(MODEL_ID, target_lang=ADAPTER)
        self._model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, target_lang=ADAPTER, ignore_mismatched_sizes=True)
        self._model.eval()

    def transcribe(self, samples: np.ndarray) -> str:
        inputs = self._processor(samples, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
        with self._torch.no_grad():
            logits = self._model(**inputs).logits
        ids = self._torch.argmax(logits, dim=-1)[0]
        return self._processor.decode(ids).strip()
