import shutil
from datetime import date
from pathlib import Path

import pytest

from rlp_asr import release
from rlp_asr.cli import main
from rlp_asr.split import file_sha256, in_test_set, split_dataset
from test_fine_tune import fake_train, write_base  # noqa: F401 (fake_train is used as a fixture)
from test_split import SPEAKERS, write_dataset

TRAINED = next(speaker for speaker in SPEAKERS if not in_test_set(speaker, 0.2))
HELD_OUT = next(speaker for speaker in SPEAKERS if in_test_set(speaker, 0.2))

# Runs are made by `fine-tune` itself, so their speaker lists are real; only the training loop is faked.
pytestmark = pytest.mark.usefixtures("fake_train")


def fine_tune(rows_file: Path, base: Path, out: Path) -> Path:
    assert main(["fine-tune", str(rows_file), "--base", str(base), "--out", str(out), "--steps", "1"]) == 0
    return out


def write_export(directory: Path, run: Path) -> Path:
    """An export as `export` writes it, with stand-in model bytes."""
    directory.mkdir(parents=True)
    (directory / "model.int8.onnx").write_bytes(b"stand-in model")
    (directory / "tokens.txt").write_text("<s> 0\n", encoding="utf-8")
    for name in ("training.json", "speakers.txt"):
        shutil.copyfile(run / name, directory / name)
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
    """A run on a split dataset with its export and release, a run built on that run, and an unrelated run."""
    dataset = write_dataset(tmp_path / "datasets" / "2026-12", SPEAKERS)
    split_dataset(dataset, 0.2)
    other = write_dataset(tmp_path / "datasets" / "other", ["spk-other"])
    stock = write_base(tmp_path / "stock")
    run = fine_tune(dataset / "train.jsonl", stock, tmp_path / "runs" / "first")
    export = write_export(tmp_path / "exports" / "first", run)
    return {
        "dataset": dataset, "other": other, "run": run, "export": export,
        "release": write_release(tmp_path / "release" / "karenni-ctc-test", export),
        "built_on": fine_tune(other / "metadata.jsonl", run, tmp_path / "runs" / "second"),
        "unrelated": fine_tune(other / "metadata.jsonl", stock, tmp_path / "runs" / "unrelated"),
    }


def trained_on(tmp_path: Path, speaker: str, *options: str) -> list[str]:
    return ["trained-on", speaker, "--models", str(tmp_path / "runs"), str(tmp_path / "exports"),
            str(tmp_path / "release"), *options]


def test_a_trained_speaker_traces_to_the_run_its_export_its_release_and_a_run_built_on_it(tmp_path, capsys):
    paths = build(tmp_path)
    capsys.readouterr()
    assert main(trained_on(tmp_path, TRAINED)) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"model trained on them: {paths[name]}" for name in ("run", "built_on", "export", "release")]


def test_a_trained_speaker_is_still_traced_once_every_dataset_is_deleted(tmp_path, capsys):
    paths = build(tmp_path)
    shutil.rmtree(tmp_path / "datasets")
    capsys.readouterr()
    assert main(trained_on(tmp_path, TRAINED)) == 0
    assert f"model trained on them: {paths['release']}" in capsys.readouterr().out.splitlines()


def test_a_speaker_only_in_the_test_split_trained_no_model(tmp_path, capsys):
    build(tmp_path)
    capsys.readouterr()
    assert main(trained_on(tmp_path, HELD_OUT)) == 0
    assert capsys.readouterr().out == "no model here was trained on this speaker\n"


def test_datasets_list_every_dataset_still_holding_the_speaker(tmp_path, capsys):
    paths = build(tmp_path)
    capsys.readouterr()
    assert main(trained_on(tmp_path, HELD_OUT, "--datasets", str(tmp_path / "datasets"))) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"dataset holding them: {paths['dataset']}", "no model here was trained on this speaker"]


def test_an_unknown_speaker_finds_nothing_and_says_so(tmp_path, capsys):
    build(tmp_path)
    capsys.readouterr()
    assert main(trained_on(tmp_path, "spk-unknown", "--datasets", str(tmp_path / "datasets"))) == 0
    assert capsys.readouterr().out.splitlines() == [
        "no dataset here holds this speaker", "no model here was trained on this speaker"]


def test_output_names_no_other_speaker(tmp_path, capsys):
    build(tmp_path)
    for speaker in (TRAINED, HELD_OUT, "spk-other"):
        capsys.readouterr()
        assert main(trained_on(tmp_path, speaker, "--datasets", str(tmp_path / "datasets"))) == 0
        output = capsys.readouterr().out
        assert not any(other in output for other in [*SPEAKERS, "spk-other"] if other != speaker)


def test_a_models_path_with_no_training_record_is_refused(tmp_path, capsys):
    build(tmp_path)
    (tmp_path / "empty").mkdir()
    assert main([*trained_on(tmp_path, TRAINED), str(tmp_path / "empty")]) == 1
    error = capsys.readouterr().err
    assert str(tmp_path / "empty") in error and "training.json" in error


def test_a_model_with_no_speaker_list_is_refused(tmp_path, capsys):
    paths = build(tmp_path)
    (paths["export"] / "speakers.txt").unlink()
    assert main(trained_on(tmp_path, TRAINED)) == 1
    error = capsys.readouterr().err
    assert str(paths["export"]) in error and "speakers.txt" in error


def test_a_datasets_path_with_no_metadata_is_refused(tmp_path, capsys):
    build(tmp_path)
    assert main(trained_on(tmp_path, TRAINED, "--datasets", str(tmp_path / "runs"))) == 1
    assert "metadata.jsonl" in capsys.readouterr().err
