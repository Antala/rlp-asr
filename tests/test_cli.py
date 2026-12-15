import json

import pytest

from rlp_asr.cli import main
from rlp_asr.split import dataset_digest, digest_rows, file_sha256, split_dataset


def test_score_command_prints_overall_cer(tmp_path, capsys):
    hypotheses = tmp_path / "h.jsonl"
    references = tmp_path / "r.jsonl"
    hypotheses.write_text(json.dumps({"audio": "a.wav", "hypothesis": "abxd"}) + "\n")
    references.write_text(json.dumps({"file_name": "a.wav", "text": "abcd"}) + "\n")
    output = tmp_path / "scores.json"
    assert main(["score", str(hypotheses), str(references), "--output", str(output)]) == 0
    assert "CER 25.00%" in capsys.readouterr().out
    assert json.loads(output.read_text())["overall"]["character_error_rate"] == 0.25


def test_score_command_fails_when_hypothesis_missing(tmp_path, capsys):
    hypotheses = tmp_path / "h.jsonl"
    references = tmp_path / "r.jsonl"
    hypotheses.write_text("")
    references.write_text(json.dumps({"audio": "a.wav", "text": "abcd"}) + "\n")
    assert main(["score", str(hypotheses), str(references)]) == 1
    assert "a.wav" in capsys.readouterr().err


def test_score_command_fails_without_references(tmp_path, capsys):
    hypotheses = tmp_path / "h.jsonl"
    references = tmp_path / "r.jsonl"
    hypotheses.write_text(json.dumps({"audio": "a.wav", "hypothesis": "abcd"}) + "\n")
    references.write_text("")
    assert main(["score", str(hypotheses), str(references)]) == 1
    assert "no references" in capsys.readouterr().err


def test_score_command_fails_on_duplicate_reference_keys(tmp_path, capsys):
    hypotheses = tmp_path / "h.jsonl"
    references = tmp_path / "r.jsonl"
    hypotheses.write_text(json.dumps({"audio": "a.wav", "hypothesis": "abcd"}) + "\n")
    references.write_text(json.dumps({"audio": "a.wav", "text": "abcd"}) + "\n" + json.dumps({"file_name": "a.wav", "text": "x"}) + "\n")
    assert main(["score", str(hypotheses), str(references)]) == 1
    error = capsys.readouterr().err
    assert "duplicate" in error and "a.wav" in error


def test_transcribe_command_writes_jsonl(monkeypatch, write_wav, tmp_path):
    clip = write_wav("clip.wav", 0.5)
    monkeypatch.setattr("rlp_asr.cli.create_recogniser", lambda name, cache, threads: FakeRecogniser())
    output = tmp_path / "h.jsonl"
    assert main(["transcribe", str(clip), "--output", str(output)]) == 0
    assert json.loads(output.read_text()) == {"audio": str(clip), "hypothesis": "8000"}


def test_transcribe_command_fails_when_a_clip_is_refused(monkeypatch, write_wav, capsys):
    clip = write_wav("long.wav", 40.0)
    monkeypatch.setattr("rlp_asr.cli.create_recogniser", lambda name, cache, threads: FakeRecogniser())
    assert main(["transcribe", str(clip)]) == 1
    assert "split it first" in capsys.readouterr().err


def test_transcribe_command_explains_missing_model(write_wav, tmp_path, capsys):
    clip = write_wav("clip.wav", 0.5)
    assert main(["transcribe", str(clip), "--cache", str(tmp_path / "empty")]) == 1
    assert "fetch-model" in capsys.readouterr().err


def test_transcribe_command_takes_a_local_model_directory(write_wav, tmp_path):
    from conftest import TINY_TOKENS, write_tiny_model

    clip = write_wav("clip.wav", 1.0)
    output = tmp_path / "h.jsonl"
    model = write_tiny_model(tmp_path / "model", dominant=4)
    assert main(["transcribe", str(clip), "--model-dir", str(model), "--output", str(output)]) == 0
    assert json.loads(output.read_text()) == {"audio": str(clip), "hypothesis": TINY_TOKENS[4]}


def test_transcribe_command_names_what_a_model_directory_lacks(write_wav, tmp_path, capsys):
    clip = write_wav("clip.wav", 0.5)
    assert main(["transcribe", str(clip), "--model-dir", str(tmp_path)]) == 1
    assert "model.int8.onnx" in capsys.readouterr().err


def test_transcribe_command_takes_a_model_or_a_model_directory_not_both(write_wav, tmp_path, capsys):
    clip = write_wav("clip.wav", 0.5)
    with pytest.raises(SystemExit) as exit:
        main(["transcribe", str(clip), "--model", "omnilingual-300m-int8", "--model-dir", str(tmp_path)])
    assert exit.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_check_model_command_reports_the_decode(tmp_path, capsys):
    from conftest import TINY_TOKENS, write_tiny_model

    assert main(["check-model", str(write_tiny_model(tmp_path / "model"))]) == 0
    assert capsys.readouterr().out == f"decoded a generated 1 s tone: {TINY_TOKENS[3]!r}\n"


def test_check_model_command_refuses_a_model_that_does_not_load_in_one_line(tmp_path, capsys):
    from conftest import write_tiny_model

    directory = write_tiny_model(tmp_path / "model")
    (directory / "model.int8.onnx").write_bytes(b"not a model")
    assert main(["check-model", str(directory)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1 and "does not load" in error


def test_import_export_command_reports_exclusions(tmp_path, capsys):
    from test_import_export import recording, speaker, write_export

    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a"), recording("r2", "spk-b")],
                          [speaker("spk-a"), speaker("spk-b", withdrawn=True)], [])
    assert main(["import-export", str(export), str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "kept 1" in out and "excluded 1: consent_withdrawn" in out


def test_import_export_command_reports_a_corrupt_zip_in_one_line(tmp_path, capsys):
    export = tmp_path / "e.zip"
    export.write_bytes(b"not a zip")
    assert main(["import-export", str(export), str(tmp_path / "out")]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1
    assert not (tmp_path / "out").exists()


def test_import_export_command_warns_about_repeated_speaker_rows(tmp_path, capsys):
    from test_import_export import recording, speaker, write_export

    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")], [speaker("spk-a"), speaker("spk-a")], [])
    assert main(["import-export", str(export), str(tmp_path / "out")]) == 0
    assert "warning: repeated speaker rows merged: spk-a" in capsys.readouterr().err


def test_split_command_prints_counts_hours_and_digest_but_no_speaker(tmp_path, capsys):
    from test_split import SPEAKERS, write_dataset

    dataset = write_dataset(tmp_path / "d", SPEAKERS)
    assert main(["split", str(dataset), "--test-fraction", "0.2"]) == 0
    out = capsys.readouterr().out
    assert "train" in out and "test" in out and " h" in out
    assert dataset_digest(dataset) in out
    assert not any(speaker in out for speaker in SPEAKERS)
    assert (dataset / "train.jsonl").exists() and (dataset / "test.jsonl").exists()


def test_split_command_refuses_an_empty_side_in_one_line(tmp_path, capsys):
    from test_split import SPEAKERS, write_dataset

    dataset = write_dataset(tmp_path / "d", SPEAKERS[:1])
    assert main(["split", str(dataset)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1 and "empty" in error


@pytest.mark.parametrize("fraction", ["0", "1", "-0.1", "x"])
def test_split_command_rejects_a_fraction_outside_zero_and_one(tmp_path, capsys, fraction):
    with pytest.raises(SystemExit) as exit:
        main(["split", str(tmp_path), "--test-fraction", fraction])
    assert exit.value.code == 2
    assert "between 0 and 1" in capsys.readouterr().err


def split_test_dataset(directory):
    from test_split import SPEAKERS, write_dataset

    dataset = write_dataset(directory, SPEAKERS)
    split_dataset(dataset, 0.2)
    return dataset


def fake_recognisers(monkeypatch, transcripts: dict[str, str]) -> None:
    """Make each model source decode every clip to one fixed transcript."""
    monkeypatch.setattr("rlp_asr.cli.load_recogniser",
                        lambda source, cache, threads: ConstantRecogniser(transcripts[str(source)]))
    monkeypatch.setattr("rlp_asr.cli.model_sha256", lambda source: None)


def test_compare_command_writes_both_models_scores_and_both_digests(monkeypatch, tmp_path, capsys):
    from test_split import KA, KHA

    dataset = split_test_dataset(tmp_path / "d")
    test_split = dataset / "test.jsonl"
    test_rows = [json.loads(line) for line in test_split.read_text(encoding="utf-8").splitlines()]
    fake_recognisers(monkeypatch, {"omnilingual-300m-int8": KA, str(tmp_path / "exports" / "tuned"): KA + KHA})
    output = tmp_path / "comparison.json"

    assert main(["compare", str(test_split), "--baseline", "omnilingual-300m-int8",
                 "--candidate", str(tmp_path / "exports" / "tuned"), "--output", str(output)]) == 0

    assert json.loads(output.read_text()) == {
        "clips": len(test_rows),
        "test_split_sha256": digest_rows(dataset, test_rows),
        "dataset_sha256": dataset_digest(dataset),
        "baseline": {"model": "omnilingual-300m-int8", "model_sha256": None, "character_error_rate": 0.5,
                     "word_error_rate": 1.0},
        "candidate": {"model": "tuned", "model_sha256": None, "character_error_rate": 0.0, "word_error_rate": 0.0},
        "candidate_minus_baseline": {"character_error_rate": -0.5, "word_error_rate": -1.0},
    }
    assert capsys.readouterr().out == (
        f"baseline omnilingual-300m-int8 ({len(test_rows)} clips)\tCER 50.00%\tWER 100.00%\n"
        f"candidate tuned ({len(test_rows)} clips)\tCER 0.00%\tWER 0.00%\n"
    )


def test_compare_command_writes_no_speaker_recording_or_text(monkeypatch, tmp_path):
    from test_split import KA, KHA, SPEAKERS

    dataset = split_test_dataset(tmp_path / "d")
    fake_recognisers(monkeypatch, {"base": KA, "tuned": KA + KHA})
    output = tmp_path / "comparison.json"
    assert main(["compare", str(dataset / "test.jsonl"), "--baseline", "base", "--candidate", "tuned",
                 "--output", str(output)]) == 0
    written = output.read_text(encoding="utf-8")
    assert not any(speaker in written for speaker in SPEAKERS)
    assert "audio/" not in written and KA not in written


def test_compare_command_refuses_when_a_clip_is_refused(monkeypatch, tmp_path, capsys):
    from conftest import wav_bytes
    from test_split import KA

    dataset = split_test_dataset(tmp_path / "d")
    first = json.loads((dataset / "test.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (dataset / first["file_name"]).write_bytes(wav_bytes(41.0))
    fake_recognisers(monkeypatch, {"base": KA, "tuned": KA})
    output = tmp_path / "comparison.json"
    assert main(["compare", str(dataset / "test.jsonl"), "--baseline", "base", "--candidate", "tuned",
                 "--output", str(output)]) == 1
    assert "refused" in capsys.readouterr().err.splitlines()[-1]
    assert not output.exists()


def test_compare_command_takes_a_registry_model_as_baseline(tmp_path, capsys):
    from conftest import write_tiny_model

    dataset = split_test_dataset(tmp_path / "d")
    candidate = write_tiny_model(tmp_path / "tuned")
    assert main(["compare", str(dataset / "test.jsonl"), "--baseline", "omnilingual-300m-int8", "--candidate", str(candidate),
                 "--cache", str(tmp_path / "empty"), "--output", str(tmp_path / "c.json")]) == 1
    assert "fetch-model" in capsys.readouterr().err


def test_compare_command_takes_model_directories(tmp_path):
    from conftest import write_tiny_model

    dataset = split_test_dataset(tmp_path / "d")
    baseline = write_tiny_model(tmp_path / "base", dominant=3)
    candidate = write_tiny_model(tmp_path / "tuned", dominant=4)
    output = tmp_path / "c.json"
    assert main(["compare", str(dataset / "test.jsonl"), "--baseline", str(baseline), "--candidate", str(candidate),
                 "--output", str(output)]) == 0
    comparison = json.loads(output.read_text())
    assert comparison["baseline"]["model"] == "base" and comparison["candidate"]["model"] == "tuned"
    assert comparison["baseline"]["model_sha256"] == file_sha256(baseline / "model.int8.onnx")
    assert comparison["candidate"]["model_sha256"] == file_sha256(candidate / "model.int8.onnx")
    # Each tiny model decodes every clip to one of the two characters of the reference.
    assert comparison["baseline"]["character_error_rate"] == comparison["candidate"]["character_error_rate"] == 0.5


def test_compare_command_names_what_a_candidate_directory_lacks(tmp_path, capsys):
    from conftest import write_tiny_model

    dataset = split_test_dataset(tmp_path / "d")
    baseline = write_tiny_model(tmp_path / "base")
    assert main(["compare", str(dataset / "test.jsonl"), "--baseline", str(baseline), "--candidate", str(tmp_path / "d"),
                 "--output", str(tmp_path / "c.json")]) == 1
    assert "model.int8.onnx" in capsys.readouterr().err


def test_compare_command_needs_the_test_split_beside_its_metadata(monkeypatch, tmp_path, capsys):
    dataset = split_test_dataset(tmp_path / "d")
    (dataset / "metadata.jsonl").unlink()
    fake_recognisers(monkeypatch, {"base": "", "tuned": ""})
    assert main(["compare", str(dataset / "test.jsonl"), "--baseline", "base", "--candidate", "tuned",
                 "--output", str(tmp_path / "c.json")]) == 1
    assert "metadata.jsonl" in capsys.readouterr().err


def test_fetch_model_command_uses_registry(monkeypatch, tmp_path, capsys):
    calls = []
    monkeypatch.setattr("rlp_asr.cli.fetch_model", lambda spec, cache: calls.append((spec, cache)) or (cache / "m", cache / "t"))
    assert main(["fetch-model", "omnilingual-300m-int8", "--cache", str(tmp_path)]) == 0
    assert calls[0][1] == tmp_path


class FakeRecogniser:
    def transcribe(self, samples):
        return str(len(samples))


class ConstantRecogniser:
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript

    def transcribe(self, samples):
        return self.transcript
