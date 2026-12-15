import json
import re
from datetime import date
from pathlib import Path

import pytest

from rlp_asr import release
from rlp_asr.cli import main
from rlp_asr.split import file_sha256

# Every key rlp-app's pack reader requires of an asr_models entry and of each of its files.
APP_ENTRY_KEYS = {"id", "languages", "url", "files", "licence", "size_mb"}
APP_FILE_KEYS = {"name", "bytes", "sha256"}
RELEASES = "https://github.com/Antala/rlp-asr/releases/download"
TRAINING = {
    "base": "hf-audio/omniasr-ctc-300m-v2", "base_revision": "c" * 40, "train_split_sha256": "a" * 64,
    "clips": 120, "hours": 0.5, "steps": 200, "learning_rate": 1e-5, "batch_seconds": 60.0, "accumulate": 1,
    "seed": 0, "device": "mps", "seconds": 100.0, "seconds_per_step": 0.5, "final_loss": 1.25,
    "base_training": ["b" * 64, "d" * 64],
}


def write_export(directory: Path) -> Path:
    """An export directory as `export` writes it, with stand-in model bytes."""
    directory.mkdir(parents=True)
    (directory / "model.int8.onnx").write_bytes(b"stand-in model")
    (directory / "tokens.txt").write_text("<s> 0\n", encoding="utf-8")
    (directory / "training.json").write_text(json.dumps(TRAINING), encoding="utf-8")
    (directory / "speakers.txt").write_text("spk-000001\nspk-000002\n", encoding="utf-8")
    return directory


def write_comparison(path: Path, candidate_sha256: str | None) -> Path:
    path.write_text(json.dumps({
        "clips": 30, "test_split_sha256": "e" * 64, "dataset_sha256": "f" * 64,
        "baseline": {"model": "omnilingual-300m-int8", "model_sha256": None, "character_error_rate": 0.5,
                     "word_error_rate": 0.9},
        "candidate": {"model": "2026-12", "model_sha256": candidate_sha256, "character_error_rate": 0.25,
                      "word_error_rate": 0.6},
        "candidate_minus_baseline": {"character_error_rate": -0.25, "word_error_rate": -0.3},
    }), encoding="utf-8")
    return path


def release_arguments(tmp_path: Path, **overrides: str) -> list[str]:
    export = tmp_path / "exports" / "2026-12"
    if not export.exists():
        write_export(export)
        write_comparison(tmp_path / "comparison.json", file_sha256(export / "model.int8.onnx"))
    options = {"--id": "karenni-ctc-2026-12", "--url": f"{RELEASES}/karenni-ctc-2026-12/", "--licence": "Apache-2.0",
               "--comparison": str(tmp_path / "comparison.json"), "--approved-by": "community guardians",
               "--out": str(tmp_path / "release"), **overrides}
    arguments = ["release", str(export), "--languages", "kyu"]
    for option, value in options.items():
        if value is not None:
            arguments.append(f"{option}={value}")
    return arguments


def test_size_is_whole_mebibytes_rounded_up_as_the_stock_pack_gives_it():
    assert release.size_megabytes(365_352_120 + 86_423) == 349
    assert release.size_megabytes(2**20) == 1
    assert release.size_megabytes(2**20 + 1) == 2


def test_release_writes_a_pack_entry_with_exactly_the_keys_the_app_reads(tmp_path, capsys):
    assert main(release_arguments(tmp_path)) == 0
    entry = json.loads((tmp_path / "release" / "asr-model.json").read_text(encoding="utf-8"))

    assert set(entry) == APP_ENTRY_KEYS
    assert all(set(file) == APP_FILE_KEYS for file in entry["files"])
    assert (entry["id"], entry["languages"], entry["licence"], entry["size_mb"]) == (
        "karenni-ctc-2026-12", ["kyu"], "Apache-2.0", 1)
    model = tmp_path / "exports" / "2026-12" / "model.int8.onnx"
    assert entry["files"][0] == {"name": "model.int8.onnx", "bytes": model.stat().st_size, "sha256": file_sha256(model)}
    assert [file["name"] for file in entry["files"]] == ["model.int8.onnx", "tokens.txt"]
    assert "karenni-ctc-2026-12" in capsys.readouterr().out


def test_each_file_sha256_is_64_lower_case_hex_digits(tmp_path):
    assert main(release_arguments(tmp_path)) == 0
    entry = json.loads((tmp_path / "release" / "asr-model.json").read_text(encoding="utf-8"))
    assert all(re.fullmatch("[0-9a-f]{64}", file["sha256"]) for file in entry["files"])


def test_file_urls_built_as_the_app_builds_them_are_the_github_release_downloads(tmp_path):
    assert main(release_arguments(tmp_path)) == 0
    entry = json.loads((tmp_path / "release" / "asr-model.json").read_text(encoding="utf-8"))
    assert [f"{entry['url']}/{file['name']}" for file in entry["files"]] == [
        f"{RELEASES}/karenni-ctc-2026-12/model.int8.onnx", f"{RELEASES}/karenni-ctc-2026-12/tokens.txt"]


def test_model_card_records_training_comparison_approval_licence_and_day(tmp_path):
    entry = release.release(write_export(tmp_path / "exports" / "2026-12"), json.loads(
        write_comparison(tmp_path / "comparison.json", file_sha256(tmp_path / "exports" / "2026-12" / "model.int8.onnx"))
        .read_text()), tmp_path / "release", release.Release(
        id="karenni-ctc-2026-12", url=f"{RELEASES}/karenni-ctc-2026-12", licence="Apache-2.0", languages=["kyu"],
        approved_by="community guardians", day=date(2026, 12, 15)))
    card = (tmp_path / "release" / "MODEL_CARD.md").read_text(encoding="utf-8")

    for expected in ["karenni-ctc-2026-12", "hf-audio/omniasr-ctc-300m-v2", "c" * 40, "a" * 64, "b" * 64, "d" * 64,
                     "e" * 64, "f" * 64, "omnilingual-300m-int8", "50.00%", "90.00%", "25.00%", "60.00%", "30 clips",
                     "community guardians", "Apache-2.0", "2026-12-15", entry["files"][0]["sha256"]]:
        assert expected in card, expected
    assert str(tmp_path) not in card


def test_release_copies_the_exports_training_record_and_speakers_so_trained_on_can_trace_it(tmp_path):
    assert main(release_arguments(tmp_path)) == 0
    assert json.loads((tmp_path / "release" / "training.json").read_text(encoding="utf-8")) == TRAINING
    assert (tmp_path / "release" / "speakers.txt").read_text(encoding="utf-8") == "spk-000001\nspk-000002\n"


def test_release_writes_no_local_path(tmp_path):
    assert main(release_arguments(tmp_path)) == 0
    for name in ("asr-model.json", "MODEL_CARD.md", "training.json"):
        written = (tmp_path / "release" / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in written and "exports/" not in written


@pytest.mark.parametrize("option", ["--approved-by", "--licence", "--comparison"])
def test_release_has_no_default_for_approval_licence_or_comparison(tmp_path, capsys, option):
    with pytest.raises(SystemExit) as exit:
        main(release_arguments(tmp_path, **{option: None}))
    assert exit.value.code == 2
    assert option in capsys.readouterr().err
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("option", ["--approved-by", "--licence"])
def test_release_refuses_a_blank_approval_or_licence(tmp_path, capsys, option):
    assert main(release_arguments(tmp_path, **{option: " "})) == 1
    assert option in capsys.readouterr().err
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("model_id", ["hf-audio/omniasr-ctc-300m-v2", "omnilingual-300m-int8"])
def test_release_refuses_the_base_or_stock_model_id(tmp_path, capsys, model_id):
    assert main(release_arguments(tmp_path, **{"--id": model_id})) == 1
    assert model_id in capsys.readouterr().err
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("model_id", ["", ".", "..", "a/b", "a\\b", "Karenni", "-x"])
def test_release_refuses_an_id_that_is_not_a_plain_directory_name(tmp_path, capsys, model_id):
    assert main(release_arguments(tmp_path, **{"--id": model_id})) == 1
    assert "--id" in capsys.readouterr().err
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("url", ["github.com/Antala/rlp-asr/releases/download/x", "http://example.org/x"])
def test_release_refuses_a_url_that_is_not_https(tmp_path, capsys, url):
    assert main(release_arguments(tmp_path, **{"--url": url})) == 1
    assert "--url" in capsys.readouterr().err


@pytest.mark.parametrize("candidate_sha256", ["0" * 64, None])
def test_release_refuses_a_comparison_whose_candidate_is_not_this_export(tmp_path, capsys, candidate_sha256):
    arguments = release_arguments(tmp_path)
    write_comparison(tmp_path / "comparison.json", candidate_sha256)
    assert main(arguments) == 1
    assert "compare" in capsys.readouterr().err
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("missing", ["model.int8.onnx", "tokens.txt", "training.json", "speakers.txt"])
def test_release_refuses_an_export_missing_a_file(tmp_path, capsys, missing):
    arguments = release_arguments(tmp_path)
    (tmp_path / "exports" / "2026-12" / missing).unlink()
    assert main(arguments) == 1
    assert missing in capsys.readouterr().err
    assert not (tmp_path / "release").exists()


def test_release_refuses_an_output_directory_that_is_not_empty(tmp_path, capsys):
    (tmp_path / "release").mkdir()
    (tmp_path / "release" / "asr-model.json").write_text("earlier", encoding="utf-8")
    assert main(release_arguments(tmp_path)) == 1
    assert "not empty" in capsys.readouterr().err
    assert (tmp_path / "release" / "asr-model.json").read_text(encoding="utf-8") == "earlier"


def release_card(tmp_path, training: dict) -> str:
    export = write_export(tmp_path / "exports" / "2026-12")
    (export / "training.json").write_text(json.dumps(training), encoding="utf-8")
    comparison = json.loads(write_comparison(tmp_path / "comparison.json",
                                             file_sha256(export / "model.int8.onnx")).read_text())
    release.release(export, comparison, tmp_path / "release", release.Release(
        id="karenni-ctc-2026-12", url=f"{RELEASES}/karenni-ctc-2026-12", licence="Apache-2.0", languages=["kyu"],
        approved_by="community guardians", day=date(2026, 12, 15)))
    return (tmp_path / "release" / "MODEL_CARD.md").read_text(encoding="utf-8")


def test_model_card_describes_the_recipe_a_run_recorded(tmp_path):
    card = release_card(tmp_path, {**TRAINING, "learning_rate": 1e-6, "warmup_fraction": 0.1,
                                   "freeze_feature_encoder": True, "dropout": 0.0})

    assert "peak learning rate 1e-06" in card
    assert "warm-up over 10% of steps, then linear decay to zero" in card
    assert "feature encoder frozen" in card
    assert "dropout 0.0" in card


def test_model_card_says_a_trained_feature_encoder_was_trained(tmp_path):
    card = release_card(tmp_path, {**TRAINING, "warmup_fraction": 0.0, "freeze_feature_encoder": False,
                                   "dropout": 0.0})

    assert "feature encoder trained" in card
    assert "no warm-up, linear decay to zero" in card


def test_model_card_marks_recipe_settings_an_older_run_did_not_record(tmp_path):
    card = release_card(tmp_path, TRAINING)

    assert "peak learning rate 1e-05" in card
    assert card.count("not recorded") == 3
