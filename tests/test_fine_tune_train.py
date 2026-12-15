"""Training a tiny random OmniASRForCTC on generated tones; needs the train extra (`make test-train`)."""

import json
from pathlib import Path

import pytest

from rlp_asr.cli import main
from test_fine_tune import TINY_VOCABULARY, write_train_split

pytestmark = pytest.mark.train


def write_tiny_base(directory: Path) -> Path:
    """A randomly initialised OmniASRForCTC small enough to train on a CPU in seconds, with its vocabulary."""
    from transformers import OmniASRCTCConfig, OmniASRForCTC

    audio = {"model_type": "omniasr_audio", "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
             "num_attention_heads": 4, "num_conv_pos_embedding_groups": 4, "conv_dim": [32] * 7, "layerdrop": 0.0}
    config = OmniASRCTCConfig(vocab_size=len(TINY_VOCABULARY), audio_config=audio)
    OmniASRForCTC(config).save_pretrained(directory)
    (directory / "vocab.json").write_text(json.dumps(TINY_VOCABULARY, ensure_ascii=False), encoding="utf-8")
    return directory


def test_fine_tune_lowers_the_loss_and_writes_a_loadable_checkpoint(tmp_path, capsys):
    from transformers import OmniASRForCTC

    train_split = write_train_split(tmp_path / "d")
    base = write_tiny_base(tmp_path / "base")
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "8", "--lr", "3e-3",
                 "--batch-seconds", "4", "--device", "cpu"]) == 0

    losses = [float(line.split("\t")[1].removeprefix("loss ")) for line in capsys.readouterr().out.splitlines()
              if line.startswith("step ")]
    assert len(losses) == 8
    assert losses[-1] < losses[0] / 2
    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert record["device"] == "cpu" and record["final_loss"] == pytest.approx(losses[-1], abs=1e-4)
    assert json.loads((out / "vocab.json").read_text(encoding="utf-8")) == TINY_VOCABULARY
    assert OmniASRForCTC.from_pretrained(out).config.vocab_size == len(TINY_VOCABULARY)
