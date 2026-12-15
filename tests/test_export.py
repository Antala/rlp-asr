import json
import sys
from pathlib import Path

import pytest

from rlp_asr import export
from rlp_asr.cli import build_parser, main
from test_fine_tune import TINY_VOCABULARY


def write_run(directory: Path) -> Path:
    """A run directory holding the files export reads before it needs torch; the weights are never loaded here."""
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "vocab.json").write_text(json.dumps(TINY_VOCABULARY, ensure_ascii=False), encoding="utf-8")
    (directory / "training.json").write_text(json.dumps({"base": "base", "train_split_sha256": "a" * 64}), encoding="utf-8")
    (directory / "speakers.txt").write_text("spk-000001\n", encoding="utf-8")
    return directory


@pytest.fixture
def without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)


def test_tokens_are_written_as_token_and_id_in_id_order():
    vocabulary = {"ꤋ": 2, "<s>": 0, " ": 1}
    assert export.tokens_text(vocabulary) == "<s> 0\n  1\nꤋ 2\n"


@pytest.mark.parametrize("vocabulary", [{"<s>": 0, "ꤊ": 2}, {"<s>": 0, "ꤊ": 0}, {"<s>": 1}])
def test_a_vocabulary_whose_ids_are_not_0_to_n_is_refused(vocabulary):
    with pytest.raises(ValueError, match="ids"):
        export.tokens_text(vocabulary)


@pytest.mark.parametrize("missing", ["vocab.json", "training.json", "speakers.txt", "config.json"])
def test_export_refuses_a_run_missing_a_file(missing, tmp_path, without_torch, capsys):
    run = write_run(tmp_path / "run")
    (run / missing).unlink()
    assert main(["export", str(run), "--out", str(tmp_path / "out")]) == 1
    assert missing in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_export_refuses_an_output_directory_that_is_not_empty(tmp_path, without_torch, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "model.int8.onnx").write_bytes(b"earlier export")
    assert main(["export", str(write_run(tmp_path / "run")), "--out", str(out)]) == 1
    assert "not empty" in capsys.readouterr().err
    assert (out / "model.int8.onnx").read_bytes() == b"earlier export"


def test_export_without_the_train_extra_names_the_install_command(tmp_path, without_torch, capsys):
    assert main(["export", str(write_run(tmp_path / "run")), "--out", str(tmp_path / "out")]) == 1
    assert "uv sync --extra train" in capsys.readouterr().err


def test_export_requires_an_output_directory():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["export", "runs/first"])


def test_a_model_whose_output_dimension_differs_from_its_tokens_is_refused(tmp_path):
    from conftest import TINY_TOKENS, write_tiny_model

    model = write_tiny_model(tmp_path / "model") / "model.int8.onnx"
    assert export.output_dimension(model) == len(TINY_TOKENS)
    with pytest.raises(ValueError, match=f"{len(TINY_TOKENS)} outputs.*{len(TINY_TOKENS) + 1} tokens"):
        export.check_output_dimension(model, len(TINY_TOKENS) + 1)
