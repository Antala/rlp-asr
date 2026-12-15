import json
from datetime import date
from pathlib import Path

from rlp_asr import release
from rlp_asr.cli import main
from rlp_asr.split import digest_rows, file_sha256, in_test_set, split_dataset
from test_split import SPEAKERS, write_dataset

TRAINED = next(speaker for speaker in SPEAKERS if not in_test_set(speaker, 0.2))
HELD_OUT = next(speaker for speaker in SPEAKERS if in_test_set(speaker, 0.2))


def rows_digest(rows_file: Path) -> str:
    """The digest `fine-tune` records for a training split."""
    rows = [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines()]
    return digest_rows(rows_file.parent, rows)


def write_run(directory: Path, train_split_sha256: str, base_training: list[str]) -> Path:
    directory.mkdir(parents=True)
    record = {"base": "hf-audio/omniasr-ctc-300m-v2", "base_revision": None, "train_split_sha256": train_split_sha256,
              "clips": 2, "hours": 0.01, "steps": 1, "learning_rate": 1e-5, "batch_seconds": 60.0, "accumulate": 1,
              "seed": 0, "device": "cpu", "seconds": 1.0, "seconds_per_step": 1.0, "final_loss": 1.0,
              "base_training": base_training}
    (directory / "training.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (directory / "speakers.txt").write_text("", encoding="utf-8")
    return directory


def write_export(directory: Path, run: Path) -> Path:
    directory.mkdir(parents=True)
    (directory / "model.int8.onnx").write_bytes(b"stand-in model")
    (directory / "tokens.txt").write_text("<s> 0\n", encoding="utf-8")
    (directory / "training.json").write_bytes((run / "training.json").read_bytes())
    (directory / "speakers.txt").write_bytes((run / "speakers.txt").read_bytes())
    return directory


def write_release(directory: Path, export: Path) -> Path:
    comparison = {"clips": 2, "test_split_sha256": "e" * 64, "dataset_sha256": "f" * 64,
                  "baseline": {"model": "omnilingual-300m-int8", "model_sha256": None, "character_error_rate": 1.0,
                               "word_error_rate": 1.0},
                  "candidate": {"model": export.name, "model_sha256": file_sha256(export / "model.int8.onnx"),
                                "character_error_rate": 1.0, "word_error_rate": 1.0}}
    release.release(export, comparison, directory, release.Release(
        id="karenni-ctc-test", url="https://example.org/models", licence="TODO", languages=["kyu"],
        approved_by="test approver", day=date(2026, 12, 15)))
    return directory


def build(tmp_path: Path) -> dict[str, Path]:
    """A split dataset, a run on its train.jsonl with its export and release, a run built on that run, and an unrelated run."""
    dataset = write_dataset(tmp_path / "datasets" / "2026-12", SPEAKERS)
    split_dataset(dataset, 0.2)
    other = write_dataset(tmp_path / "datasets" / "other", ["spk-other"])
    train_digest = rows_digest(dataset / "train.jsonl")
    run = write_run(tmp_path / "runs" / "first", train_digest, [])
    export = write_export(tmp_path / "exports" / "first", run)
    return {
        "dataset": dataset, "other": other, "run": run, "export": export,
        "release": write_release(tmp_path / "release" / "karenni-ctc-test", export),
        "built_on": write_run(tmp_path / "runs" / "second", rows_digest(other / "metadata.jsonl"), [train_digest]),
        "unrelated": write_run(tmp_path / "runs" / "unrelated", rows_digest(other / "metadata.jsonl"), []),
    }


def trained_on(tmp_path: Path, speaker: str) -> list[str]:
    return ["trained-on", speaker, "--datasets", str(tmp_path / "datasets"),
            "--models", str(tmp_path / "runs"), str(tmp_path / "exports"), str(tmp_path / "release")]


def lines_naming(output: str, path: Path) -> list[str]:
    return [line for line in output.splitlines() if str(path) in line.split()]


def test_a_trained_speaker_traces_to_the_run_its_export_its_release_and_a_run_built_on_it(tmp_path, capsys):
    paths = build(tmp_path)
    assert main(trained_on(tmp_path, TRAINED)) == 0
    output = capsys.readouterr().out

    assert f"{paths['dataset'] / 'train.jsonl'} sha256 {rows_digest(paths['dataset'] / 'train.jsonl')}" in output
    for name in ("run", "export", "release"):
        assert lines_naming(output, paths[name]) == [f"{paths[name]} trained on {paths['dataset'] / 'train.jsonl'}"]
    assert lines_naming(output, paths["built_on"]) == [
        f"{paths['built_on']} built on a model trained on {paths['dataset'] / 'train.jsonl'}"]
    assert str(paths["unrelated"]) not in output
    assert str(paths["other"]) not in output


def test_a_speaker_only_in_the_test_split_trained_no_model(tmp_path, capsys):
    paths = build(tmp_path)
    assert main(trained_on(tmp_path, HELD_OUT)) == 0
    output = capsys.readouterr().out

    assert f"{paths['dataset'] / 'test.jsonl'} sha256 {rows_digest(paths['dataset'] / 'test.jsonl')}" in output
    assert "train.jsonl" not in output
    assert "held out" in output
    for name in ("run", "export", "release", "built_on", "unrelated"):
        assert str(paths[name]) not in output


def test_a_speaker_in_a_dataset_trained_on_whole_traces_through_its_metadata(tmp_path, capsys):
    paths = build(tmp_path)
    assert main(trained_on(tmp_path, "spk-other")) == 0
    output = capsys.readouterr().out

    assert lines_naming(output, paths["built_on"]) == [
        f"{paths['built_on']} trained on {paths['other'] / 'metadata.jsonl'}"]
    assert lines_naming(output, paths["unrelated"]) == [
        f"{paths['unrelated']} trained on {paths['other'] / 'metadata.jsonl'}"]
    assert str(paths["run"]) not in output


def test_an_unknown_speaker_finds_nothing_and_says_so(tmp_path, capsys):
    build(tmp_path)
    assert main(trained_on(tmp_path, "spk-unknown")) == 0
    assert capsys.readouterr().out == "no dataset holds this speaker\n"


def test_output_names_no_other_speaker(tmp_path, capsys):
    build(tmp_path)
    for speaker in (TRAINED, HELD_OUT):
        assert main(trained_on(tmp_path, speaker)) == 0
        output = capsys.readouterr().out
        assert not any(other in output for other in [*SPEAKERS, "spk-other"] if other != speaker)


def test_a_models_path_with_no_training_record_is_refused(tmp_path, capsys):
    build(tmp_path)
    (tmp_path / "empty").mkdir()
    assert main([*trained_on(tmp_path, TRAINED), str(tmp_path / "empty")]) == 1
    error = capsys.readouterr().err
    assert str(tmp_path / "empty") in error and "training.json" in error


def test_a_datasets_path_with_no_metadata_is_refused(tmp_path, capsys):
    build(tmp_path)
    assert main(["trained-on", TRAINED, "--datasets", str(tmp_path / "runs"), "--models", str(tmp_path / "runs")]) == 1
    assert "metadata.jsonl" in capsys.readouterr().err


def test_a_speaker_in_an_unsplit_dataset_no_model_trained_on_is_not_called_held_out(tmp_path, capsys):
    paths = build(tmp_path)
    arguments = ["trained-on", "spk-other", "--datasets", str(tmp_path / "datasets"), "--models", str(paths["run"])]
    assert main(arguments) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[-1] == "no model here was trained on this speaker"
