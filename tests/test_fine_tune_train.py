"""Training a tiny random OmniASRForCTC on generated tones; needs the train extra (`make test-train`)."""

import json
from pathlib import Path

import pytest
import soundfile

from conftest import sine
from rlp_asr.cli import main
from rlp_asr.fine_tune import learning_rate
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


def changed_weights(base: Path, run: Path) -> set[str]:
    from safetensors.torch import load_file

    before, after = load_file(base / "model.safetensors"), load_file(run / "model.safetensors")
    return {name for name in before if not before[name].equal(after[name])}


FEATURE_ENCODER = "model.audio_tower.subsampling.conv_layers."


@pytest.mark.parametrize(("options", "encoder_changes"), [([], False), (["--no-freeze-feature-encoder"], True)])
def test_fine_tune_leaves_a_frozen_feature_encoder_unchanged(options, encoder_changes, tmp_path):
    train_split = write_mixed_train_split(tmp_path / "d")
    base = write_tiny_base(tmp_path / "base")
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "3", "--lr", "3e-3",
                 "--batch-seconds", "6", "--device", "cpu", *options]) == 0

    changed = changed_weights(base, out)
    assert any(name.startswith(FEATURE_ENCODER) for name in changed) == encoder_changes
    assert any(name.startswith("ctc_head.") for name in changed)
    assert any(name.startswith("model.audio_tower.layers.") for name in changed)


def test_fine_tune_trains_and_saves_without_dropout(tmp_path):
    from transformers import OmniASRCTCConfig, OmniASRForCTC

    base = tmp_path / "base"
    write_tiny_base(base)
    config = OmniASRCTCConfig.from_pretrained(base)
    config.audio_config.hidden_dropout = config.audio_config.activation_dropout = config.audio_config.layerdrop = 0.1
    OmniASRForCTC.from_pretrained(base, config=config).save_pretrained(base)
    out = tmp_path / "run"
    assert main(["fine-tune", str(write_mixed_train_split(tmp_path / "d")), "--base", str(base), "--out", str(out),
                 "--steps", "1", "--batch-seconds", "6", "--device", "cpu"]) == 0

    audio = OmniASRCTCConfig.from_pretrained(out).audio_config
    assert (audio.hidden_dropout, audio.activation_dropout, audio.attention_dropout, audio.layerdrop) == (0, 0, 0, 0)


def write_mixed_test_split(directory: Path) -> Path:
    """Two held-out tones beside the training split, with invented texts."""
    rows = []
    for number, (seconds, text) in enumerate([(1.0, "ꤊꤋ"), (0.5, "ꤋ")]):
        file_name = f"audio/held-out-{number}.flac"
        soundfile.write(directory / file_name, sine(seconds), 16000, format="FLAC", subtype="PCM_16")
        rows.append({"file_name": file_name, "text": text, "speaker": f"spk-held-{number}", "duration_s": seconds})
    (directory / "test.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return directory / "test.jsonl"


def read_scalars(directory: Path) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(directory))
    events.Reload()
    return {tag: [(event.step, event.value) for event in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def available_devices() -> list[str]:
    # Runs at collection, so `make test` without the train extra must still collect this file.
    try:
        import torch
    except ImportError:
        return ["cpu"]
    return ["cpu", *(["mps"] if torch.backends.mps.is_available() else [])]


@pytest.mark.parametrize("device", available_devices())
def test_fine_tune_logs_training_and_held_out_scalars_for_tensorboard(device, tmp_path):
    train_split = write_mixed_train_split(tmp_path / "d")
    test_split = write_mixed_test_split(tmp_path / "d")
    base = write_tiny_base(tmp_path / "base")
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "5", "--lr", "3e-3",
                 "--batch-seconds", "6", "--device", device, "--eval-every", "2", "--eval", str(test_split)]) == 0

    scalars = read_scalars(out / "tensorboard")
    training_tags = ["train/loss", "train/learning_rate", "train/seconds_per_step"]
    memory_tags = ["memory/allocated_gb", "memory/driver_gb"] if device != "cpu" else []
    for tag in [*training_tags, *memory_tags]:
        assert [step for step, _ in scalars[tag]] == [1, 2, 3, 4, 5], tag
    assert [value for _, value in scalars["train/learning_rate"]] == pytest.approx(
        [learning_rate(step, 5, 3e-3, 0.1) for step in range(1, 6)])
    for tag in ["held_out/character_error_rate", "held_out/word_error_rate"]:
        assert [step for step, _ in scalars[tag]] == [0, 2, 4, 5], tag
    assert set(scalars) == {*training_tags, *memory_tags, "held_out/character_error_rate", "held_out/word_error_rate"}

    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert record["held_out"]["character_error_rate"] == pytest.approx(scalars["held_out/character_error_rate"][-1][1])
    event_bytes = b"".join(path.read_bytes() for path in (out / "tensorboard").iterdir())
    rows = [json.loads(line) for line in (tmp_path / "d" / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    for secret in [str(tmp_path), *(row["text"] for row in rows), *(row["speaker"] for row in rows),
                   *(row["file_name"] for row in rows)]:
        assert secret.encode() not in event_bytes


def write_varied_train_split(directory: Path) -> Path:
    """Tones of many lengths, so nearly every batch has a shape of its own."""
    (directory / "audio").mkdir(parents=True)
    rows = []
    for number in range(16):
        seconds = 1.0 + number * 0.45
        file_name = f"audio/clip-{number}.flac"
        soundfile.write(directory / file_name, sine(seconds), 16000, format="FLAC", subtype="PCM_16")
        rows.append({"file_name": file_name, "text": "ꤊꤋ", "speaker": f"spk-{number:06x}", "duration_s": seconds})
    (directory / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return directory / "train.jsonl"


def test_fine_tune_on_mps_does_not_accumulate_memory_across_batch_shapes(tmp_path):
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("needs Apple MPS")
    train_split = write_varied_train_split(tmp_path / "d")
    base = write_tiny_base(tmp_path / "base")
    before = torch.mps.driver_allocated_memory()
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "30",
                 "--batch-seconds", "16", "--device", "mps"]) == 0
    assert torch.mps.driver_allocated_memory() - before < 256 * 2**20


@pytest.fixture
def unlimited_mps_memory_afterwards():
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("needs Apple MPS")
    yield
    torch.mps.set_per_process_memory_fraction(0.0)


def test_fine_tune_on_mps_stops_with_one_error_line_at_the_memory_limit(tmp_path, capsys, unlimited_mps_memory_afterwards):
    train_split = write_varied_train_split(tmp_path / "d")
    base = write_tiny_base(tmp_path / "base")
    out = tmp_path / "run"
    capsys.readouterr()
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "2",
                 "--max-memory-gb", "0.001", "--device", "mps"]) == 1

    errors = [line for line in capsys.readouterr().err.splitlines() if line.startswith("error:")]
    assert len(errors) == 1
    assert errors[0].startswith("error: training needed more than the 0.001 GB that --max-memory-gb allows on mps")
    assert not out.exists()
