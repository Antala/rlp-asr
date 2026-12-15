"""Exporting a fine-tuned checkpoint to the int8 ONNX model and tokens.txt that sherpa-onnx and the app load.

The recipe is sherpa-onnx's own `scripts/omnilingual-asr/export-onnx.py`. Exporting needs the train extra.
"""

import json
import shutil
import tempfile
from pathlib import Path

from rlp_asr.audio import TARGET_SAMPLE_RATE
from rlp_asr.fine_tune import SPEAKERS_FILE, TRAINING_FILE, VOCABULARY_FILE, import_train_extra

MODEL_FILE = "model.int8.onnx"
TOKENS_FILE = "tokens.txt"
RUN_FILES = ("config.json", VOCABULARY_FILE, TRAINING_FILE, SPEAKERS_FILE)
OPSET = 14


def tokens_text(vocabulary: dict[str, int]) -> str:
    """The vocabulary as sherpa's tokens.txt: one `token id` line per id, in id order."""
    ids = sorted(vocabulary.values())
    if ids != list(range(len(vocabulary))):
        raise ValueError(f"the vocabulary's ids are not 0 to {len(vocabulary) - 1}, each once")
    return "".join(f"{token} {index}\n" for token, index in sorted(vocabulary.items(), key=lambda item: item[1]))


def output_dimension(model: Path) -> int:
    """The size of the model's last output axis, the number of tokens it scores per frame."""
    onnx = import_train_extra("onnx")
    shape = onnx.load(model, load_external_data=False).graph.output[0].type.tensor_type.shape
    return shape.dim[-1].dim_value


def check_output_dimension(model: Path, tokens: int) -> None:
    outputs = output_dimension(model)
    if outputs != tokens:
        raise ValueError(f"{model.name} has {outputs} outputs per frame but there are {tokens} tokens")


def export_onnx(run: Path, destination: Path, metadata: dict[str, str]) -> None:
    """The checkpoint as an fp32 ONNX graph from raw samples, x (N, samples), to logits (N, frames, tokens)."""
    torch = import_train_extra("torch")
    transformers = import_train_extra("transformers")
    onnx = import_train_extra("onnx")

    class RawSamples(torch.nn.Module):
        # Pass samples through unnormalised: sherpa-onnx normalises each clip to zero mean and unit variance at runtime.
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model(input_values=x.unsqueeze(1)).logits

    model = transformers.OmniASRForCTC.from_pretrained(run).eval()
    with torch.no_grad():
        torch.onnx.export(RawSamples(model), (torch.rand(1, 10 * TARGET_SAMPLE_RATE),), destination, dynamo=False,
                          opset_version=OPSET, input_names=["x"], output_names=["logits"],
                          dynamic_axes={"x": {0: "N", 1: "num_samples"}, "logits": {0: "N", 1: "num_frames"}})
    graph = onnx.load(destination)
    del graph.metadata_props[:]
    for key, value in metadata.items():
        graph.metadata_props.add(key=key, value=value)
    onnx.save(graph, destination)


def export(run: Path, out: Path) -> int:
    """Write `model.int8.onnx`, `tokens.txt` and copies of the run's `training.json` and `speakers.txt` into `out`.

    Returns the token count.
    """
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; export writes into a new directory")
    missing = [name for name in RUN_FILES if not (run / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run} is not a fine-tune run: it has no {' or '.join(missing)}")
    vocabulary = json.loads((run / VOCABULARY_FILE).read_text(encoding="utf-8"))
    tokens = tokens_text(vocabulary)
    record = json.loads((run / TRAINING_FILE).read_text(encoding="utf-8"))
    for name in ("torch", "transformers", "onnx"):
        import_train_extra(name)
    quantization = import_train_extra("onnxruntime.quantization")

    metadata = {"vocab_size": str(len(vocabulary)), "model_type": "omnilingual-asr", "version": "1",
                "sample_rate": str(TARGET_SAMPLE_RATE), "model_author": "Refugee Language Project",
                "url": "https://github.com/Antala/rlp-asr", "comment": f"fine-tuned from {record['base']}"}
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        fp32 = Path(staging) / "model.onnx"
        export_onnx(run, fp32, metadata)
        quantization.quantize_dynamic(model_input=fp32, model_output=out / MODEL_FILE, op_types_to_quantize=["MatMul"],
                                      weight_type=quantization.QuantType.QUInt8)
    check_output_dimension(out / MODEL_FILE, len(vocabulary))
    (out / TOKENS_FILE).write_text(tokens, encoding="utf-8")
    for name in (TRAINING_FILE, SPEAKERS_FILE):
        shutil.copyfile(run / name, out / name)
    return len(vocabulary)
