"""Training a tiny random OmniASRForCTC on generated tones; needs the train extra (`make test-train`)."""

import json
from pathlib import Path

import pytest
import soundfile

from conftest import sine
from rlp_asr.cli import main
from test_fine_tune import TINY_VOCABULARY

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


def write_mixed_train_split(directory: Path) -> Path:
    """Tones of two lengths with invented texts of different lengths, so a batch pads both audio and labels."""
    clips = [(0.5, "ꤊ"), (1.5, "ꤊꤋ ꤋꤊ"), (0.5, "ꤋꤊ"), (1.5, "ꤋ ꤊꤊ")]
    (directory / "audio").mkdir(parents=True)
    rows = []
    for number, (seconds, text) in enumerate(clips):
        file_name = f"audio/clip-{number}.flac"
        soundfile.write(directory / file_name, sine(seconds), 16000, format="FLAC", subtype="PCM_16")
        rows.append({"file_name": file_name, "text": text, "speaker": f"spk-{number:06x}", "duration_s": seconds})
    (directory / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return directory / "train.jsonl"


def test_fine_tune_lowers_the_loss_and_writes_a_loadable_checkpoint(tmp_path, capsys):
    from transformers import OmniASRForCTC

    train_split = write_mixed_train_split(tmp_path / "d")
    base = write_tiny_base(tmp_path / "base")
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "8", "--lr", "3e-3",
                 "--batch-seconds", "6", "--device", "cpu"]) == 0

    losses = [float(line.split("\t")[1].removeprefix("loss ")) for line in capsys.readouterr().out.splitlines()
              if line.startswith("step ")]
    assert len(losses) == 8
    assert losses[-1] < losses[0] / 2
    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert record["device"] == "cpu" and record["final_loss"] == pytest.approx(losses[-1], abs=1e-4)
    assert json.loads((out / "vocab.json").read_text(encoding="utf-8")) == TINY_VOCABULARY
    assert OmniASRForCTC.from_pretrained(out).config.vocab_size == len(TINY_VOCABULARY)
