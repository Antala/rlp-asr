"""Exporting a tiny fine-tuned OmniASRForCTC and decoding it with sherpa-onnx; needs the train extra (`make test-train`)."""

import onnx
import pytest

from rlp_asr.cli import main
from test_fine_tune import TINY_VOCABULARY
from test_fine_tune_train import write_mixed_train_split, write_tiny_base

pytestmark = pytest.mark.train


def test_export_writes_a_model_sherpa_decodes_with_its_tokens_and_training_record(tmp_path, capsys):
    run = tmp_path / "run"
    assert main(["fine-tune", str(write_mixed_train_split(tmp_path / "d")), "--base", str(write_tiny_base(tmp_path / "base")),
                 "--out", str(run), "--steps", "1", "--device", "cpu"]) == 0
    out = tmp_path / "export"
    capsys.readouterr()

    assert main(["export", str(run), "--out", str(out)]) == 0

    assert sorted(path.name for path in out.iterdir()) == ["model.int8.onnx", "speakers.txt", "tokens.txt", "training.json"]
    assert (out / "speakers.txt").read_bytes() == (run / "speakers.txt").read_bytes()
    lines = (out / "tokens.txt").read_text(encoding="utf-8").splitlines()
    assert lines == [f"{token} {index}" for token, index in sorted(TINY_VOCABULARY.items(), key=lambda item: item[1])]
    assert (out / "training.json").read_bytes() == (run / "training.json").read_bytes()
    model = onnx.load(out / "model.int8.onnx")
    metadata = {prop.key: prop.value for prop in model.metadata_props}
    assert set(metadata) == {"onnx.infer", "vocab_size", "model_type", "version", "sample_rate", "model_author", "url", "comment"}
    assert (metadata["vocab_size"], metadata["model_type"], metadata["sample_rate"]) == (str(len(TINY_VOCABULARY)),
                                                                                        "omnilingual-asr", "16000")
    assert [opset.version for opset in model.opset_import if opset.domain in ("", "ai.onnx")] == [14]
    assert any(node.op_type == "MatMulInteger" for node in model.graph.node)
    assert "decoded a generated 1 s tone" in capsys.readouterr().out
