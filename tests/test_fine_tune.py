import json
import os
import sys
import types
from pathlib import Path

import pytest
import soundfile

from conftest import sine
from rlp_asr import fine_tune
from rlp_asr.cli import build_parser, main
from rlp_asr.fine_tune import TrainingResult, length_batches
from rlp_asr.scoring import ClipScore, ScoreResult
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

    def train(base, revision, clips, out, settings, held_out=None):
        calls.append({"base": base, "clips": clips, "settings": settings, "held_out": held_out})
        score = ScoreResult([ClipScore("0", 1, 10, 1, 2)]) if held_out else None
        return TrainingResult(device="mps", losses=[9.0, 4.0], seconds=2.0, max_memory_gb=32.0, held_out=score)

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
        "steps": 2, "learning_rate": 1e-6, "batch_seconds": 60.0, "accumulate": 1, "warmup_fraction": 0.1,
        "freeze_feature_encoder": True, "dropout": 0.0, "seed": 0,
        "device": "mps", "max_memory_gb": 32.0, "seconds": 2.0, "seconds_per_step": 1.0, "final_loss": 4.0,
        "base_training": [], "held_out": None,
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
    assert (arguments.lr, arguments.batch_seconds, arguments.accumulate, arguments.device) == (1e-6, 60.0, 1, "auto")
    assert arguments.max_memory_gb is None
    assert (arguments.eval_every, arguments.eval) == (None, None)
    assert (arguments.warmup_fraction, arguments.freeze_feature_encoder) == (0.1, True)


def test_fine_tune_passes_the_schedule_and_freezing_to_training(tmp_path, fake_train):
    train_split = write_train_split(tmp_path / "d")
    base = write_base(tmp_path / "base")
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "1",
                 "--warmup-fraction", "0", "--no-freeze-feature-encoder"]) == 0
    settings = fake_train[0]["settings"]
    assert (settings.warmup_fraction, settings.freeze_feature_encoder) == (0.0, False)
    record = json.loads((tmp_path / "run" / "training.json").read_text(encoding="utf-8"))
    assert (record["warmup_fraction"], record["freeze_feature_encoder"]) == (0.0, False)


@pytest.mark.parametrize("value", ["1", "1.5", "-0.1", "some"])
def test_fine_tune_refuses_a_warmup_fraction_outside_zero_to_one(value):
    arguments = ["fine-tune", "train.jsonl", "--base", "b", "--out", "o", "--steps", "5"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([*arguments, "--warmup-fraction", value])


def test_learning_rate_warms_up_linearly_then_decays_linearly_towards_zero():
    rates = [fine_tune.learning_rate(step, steps=10, peak=1.0, warmup_fraction=0.2) for step in range(1, 11)]
    assert rates == pytest.approx([0.5, 1.0, 1.0, 7 / 8, 6 / 8, 5 / 8, 4 / 8, 3 / 8, 2 / 8, 1 / 8])


def test_learning_rate_without_warm_up_starts_at_the_peak():
    rates = [fine_tune.learning_rate(step, steps=4, peak=2e-5, warmup_fraction=0.0) for step in range(1, 5)]
    assert rates == pytest.approx([2e-5, 1.5e-5, 1e-5, 0.5e-5])


def test_learning_rate_warm_up_shorter_than_a_step_is_none():
    assert fine_tune.learning_rate(1, steps=3, peak=1.0, warmup_fraction=0.1) == pytest.approx(1.0)


def test_fine_tune_passes_the_memory_limit_to_training(tmp_path, fake_train):
    train_split = write_train_split(tmp_path / "d")
    base = write_base(tmp_path / "base")
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "1",
                 "--max-memory-gb", "24"]) == 0
    assert fake_train[0]["settings"].max_memory_gb == 24.0


@pytest.mark.parametrize("value", ["0", "-1", "lots"])
def test_fine_tune_refuses_a_memory_limit_that_is_not_positive(value):
    arguments = ["fine-tune", "train.jsonl", "--base", "b", "--out", "o", "--steps", "5"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([*arguments, "--max-memory-gb", value])


@pytest.mark.parametrize(("requested", "device_bytes", "limit"), [
    (None, 107.52 * 2**30, 32.0),
    (None, 16e9, 8.0),
    (24.0, 107.52 * 2**30, 24.0),
])
def test_memory_limit_defaults_to_half_the_device_at_most_32_gb(requested, device_bytes, limit):
    assert fine_tune.memory_limit_gb(requested, device_bytes) == limit


def test_memory_limit_refuses_more_than_the_device_has():
    with pytest.raises(ValueError, match="--max-memory-gb 200"):
        fine_tune.memory_limit_gb(200.0, 100e9)


def test_memory_fraction_is_the_limit_over_the_device_memory():
    assert fine_tune.memory_fraction(24.0, 96e9) == 0.25


@pytest.mark.parametrize(("error", "expected"), [
    (RuntimeError("MPS backend out of memory (MPS allocated: 21.05 GiB)"), True),
    (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), True),
    (RuntimeError("expected a tensor"), False),
])
def test_out_of_memory_errors_are_recognised(error, expected):
    assert fine_tune.is_out_of_memory(error) is expected


def test_fine_tune_stops_with_one_error_line_and_no_record_when_memory_runs_out(tmp_path, monkeypatch, capsys):
    def train(base, revision, clips, out, settings, held_out=None):
        (out / "tensorboard").mkdir(parents=True)
        (out / "tensorboard" / "events.out.tfevents.0").write_bytes(b"steps before the failure")
        raise fine_tune.MemoryLimitError(24.0, "mps", 60.0)

    monkeypatch.setattr("rlp_asr.fine_tune.train", train)
    train_split = write_train_split(tmp_path / "d")
    base = write_base(tmp_path / "base")
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "1"]) == 1

    error = capsys.readouterr().err
    assert error.count("\n") == 1 and error.startswith("error: ")
    assert "--max-memory-gb" in error and "--batch-seconds" in error
    assert not out.exists()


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


def write_base_run(directory: Path, speakers: list[str]) -> Path:
    """A base that an earlier run produced: its vocabulary, training record and speaker list."""
    base = write_base(directory)
    (base / "training.json").write_text(json.dumps({"train_split_sha256": "b" * 64, "base_training": ["a" * 64]}))
    (base / "speakers.txt").write_text("".join(f"{speaker}\n" for speaker in speakers), encoding="utf-8")
    return base


def test_fine_tune_lists_the_splits_speakers_sorted_and_once_each(tmp_path, fake_train):
    train_split = write_train_split(tmp_path / "d")
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(write_base(tmp_path / "base")), "--out", str(out),
                 "--steps", "1"]) == 0
    speakers = sorted({json.loads(line)["speaker"] for line in train_split.read_text(encoding="utf-8").splitlines()})
    assert (out / "speakers.txt").read_text(encoding="utf-8") == "".join(f"{speaker}\n" for speaker in speakers)


def test_fine_tune_lists_the_speakers_behind_a_base_built_by_an_earlier_run(tmp_path, fake_train):
    train_split = write_train_split(tmp_path / "d")
    base = write_base_run(tmp_path / "base", ["spk-earlier", SPEAKERS[0]])
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(out), "--steps", "1"]) == 0
    split_speakers = {json.loads(line)["speaker"] for line in train_split.read_text(encoding="utf-8").splitlines()}
    assert (out / "speakers.txt").read_text(encoding="utf-8").splitlines() == sorted(
        split_speakers | {"spk-earlier", SPEAKERS[0]})


def test_fine_tune_refuses_a_base_run_with_no_speaker_list(tmp_path, fake_train, capsys):
    base = write_base_run(tmp_path / "base", [])
    (base / "speakers.txt").unlink()
    out = tmp_path / "run"
    assert main(["fine-tune", str(write_train_split(tmp_path / "d")), "--base", str(base), "--out", str(out),
                 "--steps", "1"]) == 1
    assert "speakers.txt" in capsys.readouterr().err
    assert not fake_train and not out.exists()


def test_fine_tune_refuses_a_clip_with_no_speaker(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    rewrite_rows(train_split, lambda rows: rows[0].pop("speaker"))
    assert main(["fine-tune", str(train_split), "--base", str(write_base(tmp_path / "base")), "--out",
                 str(tmp_path / "run"), "--steps", "1"]) == 1
    assert "speaker" in capsys.readouterr().err
    assert not fake_train


def test_fine_tune_records_the_training_splits_of_a_base_built_by_earlier_runs(tmp_path, fake_train):
    base = write_base_run(tmp_path / "base", [])
    out = tmp_path / "run"
    assert main(["fine-tune", str(write_train_split(tmp_path / "d")), "--base", str(base), "--out", str(out), "--steps", "1"]) == 0
    assert json.loads((out / "training.json").read_text())["base_training"] == ["b" * 64, "a" * 64]


def test_fine_tune_refuses_clips_too_short_for_the_model(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    rows = [json.loads(line) for line in train_split.read_text(encoding="utf-8").splitlines()]
    soundfile.write(train_split.parent / rows[0]["file_name"], sine(0.02), 16000, format="FLAC", subtype="PCM_16")
    base = write_base(tmp_path / "base")
    assert main(["fine-tune", str(train_split), "--base", str(base), "--out", str(tmp_path / "run"), "--steps", "1"]) == 1
    error = capsys.readouterr().err
    assert rows[0]["file_name"] in error and "0.025" in error
    assert not fake_train


@pytest.fixture
def fake_hub(monkeypatch):
    """A stand-in for huggingface_hub that records the model ids asked for, so no test reaches huggingface.co."""
    requested = []

    class Info:
        sha = "c" * 40

    def model_info(model_id):
        requested.append(model_id)
        return Info()

    def hf_hub_download(model_id, file_name, revision):
        path = Path(os.environ["FAKE_HUB"]) / file_name
        path.write_text(json.dumps(TINY_VOCABULARY, ensure_ascii=False), encoding="utf-8")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(model_info=model_info, hf_hub_download=hf_hub_download))
    return requested


@pytest.mark.parametrize("base", ["./missing", "{tmp}/missing", "{tmp}/a-file", "runs/mistyped", "a-file"])
def test_fine_tune_never_sends_a_local_path_to_the_hub(base, tmp_path, fake_train, fake_hub, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "a-file").write_text("not a model")
    train_split = write_train_split(tmp_path / "d")
    base = base.format(tmp=tmp_path)
    assert main(["fine-tune", str(train_split), "--base", base, "--out", str(tmp_path / "run"), "--steps", "1"]) == 1
    assert "not a directory" in capsys.readouterr().err
    assert not fake_hub and not fake_train


def test_fine_tune_pins_a_hub_base_to_its_current_commit(tmp_path, fake_train, fake_hub, monkeypatch):
    monkeypatch.setenv("FAKE_HUB", str(tmp_path))
    out = tmp_path / "run"
    base = "hf-audio/omniasr-ctc-300m-v2"
    assert main(["fine-tune", str(write_train_split(tmp_path / "d")), "--base", base, "--out", str(out), "--steps", "1"]) == 0
    assert fake_hub == [base]
    record = json.loads((out / "training.json").read_text())
    assert (record["base"], record["base_revision"], record["base_training"]) == (base, "c" * 40, [])


def test_padded_labels_fill_with_the_index_the_ctc_loss_ignores():
    assert fine_tune.padded_labels([[5], [5, 4, 6]]) == [[5, -100, -100], [5, 4, 6]]


def test_fine_tune_scores_the_held_out_split_and_records_its_final_rates(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    test_split = train_split.parent / "test.jsonl"
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(write_base(tmp_path / "base")), "--out", str(out),
                 "--steps", "2", "--eval-every", "1", "--eval", str(test_split)]) == 0

    rows = [json.loads(line) for line in test_split.read_text(encoding="utf-8").splitlines()]
    held_out = fake_train[0]["held_out"]
    assert fake_train[0]["settings"].eval_every == 1
    assert held_out.texts == [row["text"] for row in rows] and len(held_out.samples) == len(rows)
    assert held_out.vocabulary == TINY_VOCABULARY
    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert record["held_out"] == {"every": 1, "test_split_sha256": digest_rows(test_split.parent, rows),
                                  "clips": len(rows), "character_error_rate": 0.1, "word_error_rate": 0.5}
    assert "eval_every" not in record
    written = (out / "training.json").read_text(encoding="utf-8")
    assert not any(row["speaker"] in written or row["text"] in written or row["file_name"] in written for row in rows)


@pytest.mark.parametrize("options", [["--eval-every", "5"], ["--eval", "test.jsonl"]])
def test_fine_tune_needs_eval_every_and_eval_together(options, tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    out = tmp_path / "run"
    assert main(["fine-tune", str(train_split), "--base", str(write_base(tmp_path / "base")), "--out", str(out),
                 "--steps", "2", *options]) == 1
    assert "--eval-every and --eval" in capsys.readouterr().err
    assert not fake_train and not out.exists()


def test_fine_tune_refuses_eval_every_below_one():
    arguments = ["fine-tune", "train.jsonl", "--base", "b", "--out", "o", "--steps", "5", "--eval", "test.jsonl"]
    with pytest.raises(SystemExit):
        build_parser().parse_args([*arguments, "--eval-every", "0"])


def test_fine_tune_refuses_a_held_out_clip_with_nothing_to_score(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    test_split = train_split.parent / "test.jsonl"
    rewrite_rows(test_split, lambda rows: rows[0].update(text=" ؟ "))
    assert main(["fine-tune", str(train_split), "--base", str(write_base(tmp_path / "base")), "--out",
                 str(tmp_path / "run"), "--steps", "2", "--eval-every", "1", "--eval", str(test_split)]) == 1
    assert "nothing to score" in capsys.readouterr().err
    assert not fake_train


def test_fine_tune_refuses_a_held_out_clip_too_long_for_the_model(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    test_split = train_split.parent / "test.jsonl"
    row = json.loads(test_split.read_text(encoding="utf-8").splitlines()[0])
    soundfile.write(train_split.parent / row["file_name"], sine(40.0), 16000, format="FLAC", subtype="PCM_16")
    assert main(["fine-tune", str(train_split), "--base", str(write_base(tmp_path / "base")), "--out",
                 str(tmp_path / "run"), "--steps", "2", "--eval-every", "1", "--eval", str(test_split)]) == 1
    assert row["file_name"] in capsys.readouterr().err
    assert not fake_train


def test_an_interrupted_run_keeps_its_event_files(tmp_path, monkeypatch):
    def train(base, revision, clips, out, settings, held_out=None):
        (out / "tensorboard").mkdir(parents=True)
        (out / "tensorboard" / "events.out.tfevents.0").write_bytes(b"steps before the interrupt")
        raise KeyboardInterrupt

    monkeypatch.setattr("rlp_asr.fine_tune.train", train)
    out = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        main(["fine-tune", str(write_train_split(tmp_path / "d")), "--base", str(write_base(tmp_path / "base")),
              "--out", str(out), "--steps", "1"])
    assert (out / "tensorboard" / "events.out.tfevents.0").is_file()


def test_a_failed_run_leaves_an_empty_output_directory_it_was_given(tmp_path, monkeypatch, capsys):
    def train(base, revision, clips, out, settings, held_out=None):
        (out / "tensorboard").mkdir(parents=True)
        raise fine_tune.MemoryLimitError(24.0, "mps", 60.0)

    monkeypatch.setattr("rlp_asr.fine_tune.train", train)
    out = tmp_path / "run"
    out.mkdir()
    assert main(["fine-tune", str(write_train_split(tmp_path / "d")), "--base", str(write_base(tmp_path / "base")),
                 "--out", str(out), "--steps", "1"]) == 1
    assert out.is_dir() and not any(out.iterdir())


@pytest.mark.parametrize(("ids", "text"), [
    ([0, 5, 5, 0, 5, 4, 4, 6, 1, 1], "ꤊꤊ ꤋ"),
    ([0, 0, 1], ""),
    ([5, 2, 3, 6], "ꤊꤋ"),
])
def test_ctc_text_collapses_repeats_and_drops_blank_and_special_tokens(ids, text):
    tokens = {index: token for token, index in TINY_VOCABULARY.items()}
    assert fine_tune.ctc_text(ids, tokens) == text


def test_fine_tune_refuses_an_empty_held_out_split(tmp_path, fake_train, capsys):
    train_split = write_train_split(tmp_path / "d")
    test_split = train_split.parent / "test.jsonl"
    test_split.write_text("", encoding="utf-8")
    assert main(["fine-tune", str(train_split), "--base", str(write_base(tmp_path / "base")), "--out",
                 str(tmp_path / "run"), "--steps", "2", "--eval-every", "1", "--eval", str(test_split)]) == 1
    assert "no clips" in capsys.readouterr().err
    assert not fake_train
