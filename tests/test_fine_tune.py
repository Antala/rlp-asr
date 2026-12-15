import json
import os
from pathlib import Path

import pytest
import soundfile

from conftest import sine
from rlp_asr import fine_tune
from rlp_asr.cli import build_parser, main
from rlp_asr.fine_tune import TrainingResult, length_batches
from rlp_asr.split import digest_rows, split_dataset
from test_split import SPEAKERS, write_dataset

TINY_VOCABULARY = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, " ": 4, "ꤊ": 5, "ꤋ": 6}


def write_base(directory: Path) -> Path:
    """A base model directory holding only the vocabulary, which is all the checks before training read."""
    directory.mkdir(parents=True)
    (directory / "vocab.json").write_text(json.dumps(TINY_VOCABULARY, ensure_ascii=False), encoding="utf-8")
    return directory


def write_train_split(directory: Path) -> Path:
    split_dataset(write_dataset(directory, SPEAKERS), 0.2)
    return directory / "train.jsonl"


def rewrite_rows(train_split: Path, change) -> None:
    rows = [json.loads(line) for line in train_split.read_text(encoding="utf-8").splitlines()]
    change(rows)
    train_split.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def fake_train(monkeypatch):
    calls = []

    def train(base, revision, clips, out, settings):
        calls.append({"base": base, "clips": clips, "settings": settings})
        return TrainingResult(device="cpu", losses=[9.0, 4.0], seconds=2.0)

    monkeypatch.setattr("rlp_asr.fine_tune.train", train)
    return calls


def test_fine_tune_writes_training_record_without_speakers_or_text(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    base = write_base(tmp_path / "base")
    out = tmp_path / "runs" / "first"
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "2"]) == 0

    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in train_split.read_text(encoding="utf-8").splitlines()]
    assert record == {
        "base": "base", "base_revision": None, "train_split_sha256": digest_rows(train_split.parent, rows),
        "clips": len(rows), "hours": sum(row["duration_s"] for row in rows) / 3600,
        "steps": 2, "learning_rate": 1e-5, "batch_seconds": 60.0, "accumulate": 1, "seed": 0,
        "device": "cpu", "seconds": 2.0, "seconds_per_step": 1.0, "final_loss": 4.0,
    }
    written = (out / "training.json").read_text(encoding="utf-8")
    assert not any(row["speaker"] in written or row["text"] in written for row in rows)
    assert [clip.labels for clip in fake_train[0]["clips"]] == [[5, 6]] * len(rows)
    assert "ꤊ" not in capsys.readouterr().out


def test_fine_tune_disables_hub_telemetry(tmp_path, fake_train, monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    base = write_base(tmp_path / "base")
    main(["fine-tune", str(write_train_split(tmp_path / "d")), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "1"])
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_fine_tune_refuses_characters_outside_the_base_vocabulary(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    rewrite_rows(train_split, lambda rows: rows[0].update(text="ꤊ꤮ꤋ꤀"))
    base = write_base(tmp_path / "base")
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "1"]) == 1
    error = capsys.readouterr().err
    assert "U+A900" in error and "U+A92E" in error
    assert "ꤊ" not in error
    assert not fake_train
    assert not (tmp_path / "run").exists()


def test_fine_tune_refuses_clips_of_40_seconds_or_more(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    rows = [json.loads(line) for line in train_split.read_text(encoding="utf-8").splitlines()]
    soundfile.write(train_split.parent / rows[0]["file_name"], sine(40.0), 16000, format="FLAC", subtype="PCM_16")
    base = write_base(tmp_path / "base")
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "1"]) == 1
    error = capsys.readouterr().err
    assert rows[0]["file_name"] in error and "40" in error
    assert not fake_train


def test_fine_tune_refuses_an_output_directory_that_is_not_empty(tmp_path, fake_train, capsys):
    out = tmp_path / "run"
    out.mkdir()
    (out / "model.safetensors").write_bytes(b"earlier run")
    base = write_base(tmp_path / "base")
    assert main(["fine-tune", str(write_train_split(tmp_path / "d")), "--base", str(base), "--out", str(out), "--steps", "1"]) == 1
    assert "not empty" in capsys.readouterr().err
    assert not fake_train


def test_fine_tune_requires_steps(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["fine-tune", "train.jsonl", "--base", "b", "--out", "o"])


def test_fine_tune_defaults():
    arguments = build_parser().parse_args(["fine-tune", "train.jsonl", "--base", "b", "--out", "o", "--steps", "5"])
    assert (arguments.lr, arguments.batch_seconds, arguments.accumulate, arguments.device) == (1e-5, 60.0, 1, "auto")


def test_length_batches_group_similar_lengths_within_the_budget():
    durations = [10.0, 2.0, 9.0, 3.0, 50.0]
    batches = length_batches(durations, batch_seconds=20.0)
    assert sorted(index for batch in batches for index in batch) == [0, 1, 2, 3, 4]
    assert batches == [[1, 3], [2, 0], [4]]
    assert all(max(durations[index] for index in batch) * len(batch) <= 20.0 for batch in batches if len(batch) > 1)


def test_training_batches_cycle_through_every_batch_each_epoch():
    batches = [[0], [1], [2]]
    stream = fine_tune.epochs(batches, seed=0)
    first, second = [next(stream) for _ in range(3)], [next(stream) for _ in range(3)]
    assert sorted(first) == sorted(second) == batches


def test_fine_tune_refuses_an_empty_training_split(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    train_split.write_text("", encoding="utf-8")
    base = write_base(tmp_path / "base")
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "1"]) == 1
    assert "no clips" in capsys.readouterr().err
    assert not fake_train


def test_a_missing_train_extra_names_the_install_command():
    with pytest.raises(ValueError, match="uv sync --extra train"):
        fine_tune.import_train_extra("rlp_asr_no_such_module")


@pytest.mark.parametrize("option", ["--steps", "--accumulate"])
def test_fine_tune_refuses_counts_below_one(option):
    arguments = ["fine-tune", "train.jsonl", "--base", "b", "--out", "o", "--steps", "5"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([*arguments, option, "0"])
