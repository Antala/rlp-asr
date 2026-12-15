import io
from pathlib import Path

import numpy as np
import onnx
import pytest
import soundfile
from onnx import TensorProto, helper, numpy_helper


def sine(seconds: float, sample_rate: int = 16000, channels: int = 1) -> np.ndarray:
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = (0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    if channels == 1:
        return tone
    return np.stack([tone] * channels, axis=1)


TINY_TOKENS = ["<blank>", "<pad>", "</s>", "ꤊ", "ꤋ", "<unk>"]


def write_tiny_model(directory: Path, dominant: int = 3, vocab_size: int | None = len(TINY_TOKENS)) -> Path:
    """A model in the sherpa Omnilingual CTC shape, x (N, samples) to logits (N, T, V), that emits only token `dominant`.

    A strided Conv1d gives one frame per 20 ms, and with zero weights its bias makes `dominant` win every frame.
    `vocab_size` is the metadata value written, or None to leave it out.
    """
    weights = np.zeros((len(TINY_TOKENS), 1, 320), np.float32)
    bias = np.zeros(len(TINY_TOKENS), np.float32)
    bias[dominant] = 10.0
    nodes = [
        helper.make_node("Unsqueeze", ["x", "channel_axis"], ["channels"]),
        helper.make_node("Conv", ["channels", "weights", "bias"], ["frames"], kernel_shape=[320], strides=[320]),
        helper.make_node("Transpose", ["frames"], ["logits"], perm=[0, 2, 1]),
    ]
    graph = helper.make_graph(
        nodes, "tiny-ctc",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "num_samples"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", "T", len(TINY_TOKENS)])],
        [numpy_helper.from_array(weights, "weights"), numpy_helper.from_array(bias, "bias"),
         numpy_helper.from_array(np.array([1], np.int64), "channel_axis")],
    )
    # IR 8 and opset 14 load in the onnxruntime that sherpa-onnx bundles.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)
    metadata = {"model_type": "omnilingual-asr", "version": "1", "sample_rate": "16000"}
    if vocab_size is not None:
        metadata["vocab_size"] = str(vocab_size)
    helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)

    directory.mkdir(parents=True, exist_ok=True)
    onnx.save(model, directory / "model.int8.onnx")
    (directory / "tokens.txt").write_text("".join(f"{token} {index}\n" for index, token in enumerate(TINY_TOKENS)), encoding="utf-8")
    return directory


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
