import io
import json
import zipfile
from pathlib import Path

import pytest
import soundfile

from conftest import wav_bytes
from rlp_asr.import_export import METADATA_FIELDS, import_export, open_export, read_export

KA, KHA = "ꤊ", "ꤋ"


def recording(recording_id: str, speaker: str, text: str = KA, **overrides) -> dict:
    entry = {
        "id": recording_id, "audio": f"audio/{recording_id}.wav", "language": "kyu", "script": "Kali", "text": text,
        "text_status": "transcribed", "english": "hello", "mode": "read", "prompt_id": None,
        "speaker": speaker, "duration_s": 0.5, "sample_rate": 16000, "recorded_on": "2026-12-01",
        "app_version": "0.1.0",
    }
    entry.update(overrides)
    return entry


def speaker(speaker_id: str, scopes=("phrasebook", "training"), withdrawn=False, consent_version="made-up-1") -> dict:
    return {"speaker": speaker_id, "variety": "kyu", "scopes": list(scopes), "consent_audio": f"consent/{speaker_id}.wav",
            "consented_on": "2026-11-30", "consent_version": consent_version, "withdrawn": withdrawn}


def write_export(path: Path, recordings, speakers, validations, extra_audio=(), omit_audio=()) -> Path:
    def lines(rows):
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.jsonl", lines(recordings))
        archive.writestr("speakers.jsonl", lines(speakers))
        archive.writestr("validations.jsonl", lines(validations))
        for audio in {row["audio"] for row in recordings}:
            if audio.startswith("audio/") and audio not in omit_audio:
                archive.writestr(audio, wav_bytes(0.5))
        for consent_audio in {row["consent_audio"] for row in speakers}:
            archive.writestr(consent_audio, wav_bytes(0.5))
        for name in extra_audio:
            archive.writestr(name, wav_bytes(0.5))
    return path


@pytest.fixture
def export(tmp_path):
    recordings = [
        recording("r-ok", "spk-a"),
        recording("r-withdrawn", "spk-gone"),
        recording("r-no-scope", "spk-phrasebook"),
        recording("r-empty", "spk-a", text="  "),
        recording("r-corrected", "spk-a", text="wrong"),
        recording("r-rejected", "spk-a"),
        recording("r-unknown-speaker", "spk-missing"),
        recording("r-consent-path", "spk-a", audio="consent/spk-a.wav"),
        recording("r-filled-empty", "spk-a", text=""),
    ]
    speakers = [
        speaker("spk-a"),
        speaker("spk-gone", withdrawn=True),
        speaker("spk-phrasebook", scopes=("phrasebook", "share")),
        speaker("spk-b"),
    ]
    validations = [
        {"recording": "r-corrected", "validator": "spk-b", "verdict": "ok", "corrected_text": KHA},
        {"recording": "r-rejected", "validator": "spk-b", "verdict": "bad", "corrected_text": None},
        {"recording": "r-filled-empty", "validator": "spk-b", "verdict": "bad", "corrected_text": KA + KHA},
        {"recording": "r-ok", "validator": "spk-b", "verdict": "ok", "corrected_text": None},
    ]
    return write_export(tmp_path / "export.zip", recordings, speakers, validations)


def read_metadata(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "metadata.jsonl").read_text().splitlines()]


def test_keeps_only_consented_transcribed_recordings(export, tmp_path):
    out = tmp_path / "dataset"
    report = import_export(export, out)
    rows = read_metadata(out)
    assert [row["file_name"] for row in rows] == ["audio/r-ok.flac", "audio/r-corrected.flac", "audio/r-filled-empty.flac"]
    assert report.kept == 3
    assert report.excluded == {
        "consent_withdrawn": 1,
        "no_training_scope": 1,
        "empty_text": 1,
        "rejected_by_validator": 1,
        "unknown_speaker": 1,
        "audio_outside_audio_dir": 1,
    }


def test_validation_corrections_replace_text(export, tmp_path):
    out = tmp_path / "dataset"
    import_export(export, out)
    texts = {row["file_name"]: row["text"] for row in read_metadata(out)}
    assert texts["audio/r-corrected.flac"] == KHA
    assert texts["audio/r-filled-empty.flac"] == KA + KHA


def test_ignores_checks_by_a_withdrawn_or_unlisted_validator(tmp_path):
    recordings = [recording("r-a", "spk-a", text=KA), recording("r-b", "spk-a", text=KA)]
    speakers = [speaker("spk-a"), speaker("spk-gone", withdrawn=True)]
    validations = [
        {"recording": "r-a", "validator": "spk-gone", "verdict": "bad", "corrected_text": KHA},
        {"recording": "r-a", "validator": "spk-missing", "verdict": "ok", "corrected_text": KHA + KA},
        {"recording": "r-b", "validator": "spk-gone", "verdict": "bad", "corrected_text": None},
        {"recording": "r-b", "validator": "spk-missing", "verdict": "bad", "corrected_text": None},
        {"recording": "r-b", "verdict": "bad", "corrected_text": None},
    ]
    out = tmp_path / "dataset"
    report = import_export(write_export(tmp_path / "export.zip", recordings, speakers, validations), out)
    assert {row["file_name"]: row["text"] for row in read_metadata(out)} == {"audio/r-a.flac": KA, "audio/r-b.flac": KA}
    assert report.excluded == {}


def test_metadata_carries_only_whitelisted_fields(export, tmp_path):
    out = tmp_path / "dataset"
    import_export(export, out)
    row = read_metadata(out)[0]
    assert list(row) == list(METADATA_FIELDS)
    assert row == {"file_name": "audio/r-ok.flac", "text": KA, "language": "kyu", "script": "Kali",
                   "speaker": "spk-a", "variety": "kyu", "mode": "read", "duration_s": 0.5}


def test_writes_16k_mono_flac_and_no_consent_audio(export, tmp_path):
    out = tmp_path / "dataset"
    import_export(export, out)
    files = sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())
    assert files == ["audio/r-corrected.flac", "audio/r-filled-empty.flac", "audio/r-ok.flac", "metadata.jsonl"]
    info = soundfile.info(out / "audio" / "r-ok.flac")
    assert (info.samplerate, info.channels, info.format) == (16000, 1, "FLAC")


def test_refuses_non_empty_output_directory(export, tmp_path):
    out = tmp_path / "dataset"
    out.mkdir()
    (out / "stale.flac").write_bytes(b"")
    with pytest.raises(FileExistsError):
        import_export(export, out)


def test_text_is_nfc_normalised(tmp_path):
    export = write_export(tmp_path / "e.zip", [recording("r", "spk-a", text="é")], [speaker("spk-a")], [])
    import_export(export, tmp_path / "out")
    assert read_metadata(tmp_path / "out")[0]["text"] == "é"


def test_excludes_recording_whose_audio_is_missing(tmp_path):
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")], [speaker("spk-a")], [], omit_audio=("audio/r1.wav",))
    report = import_export(export, tmp_path / "out")
    assert (report.kept, report.excluded) == (0, {"audio_missing": 1})


@pytest.mark.parametrize("recording_id", ["../../escaped", "nested/name", "back\\slash", "..", ".", ""])
def test_excludes_recording_id_that_is_not_a_plain_file_name(tmp_path, recording_id):
    export = write_export(tmp_path / "e.zip", [recording(recording_id, "spk-a", audio="audio/clip.wav")], [speaker("spk-a")], [])
    report = import_export(export, tmp_path / "nest" / "out")
    assert (report.kept, report.excluded) == (0, {"invalid_id": 1})
    assert not list(tmp_path.rglob("*.flac"))


def test_a_withdrawal_in_any_repeated_speaker_row_wins(tmp_path):
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")],
                          [speaker("spk-a", withdrawn=True), speaker("spk-a")], [])
    report = import_export(export, tmp_path / "out")
    assert (report.kept, report.excluded) == (0, {"consent_withdrawn": 1})
    assert report.duplicate_speakers == ["spk-a"]


def test_repeated_speaker_rows_keep_only_scopes_common_to_every_row(tmp_path):
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")],
                          [speaker("spk-a", scopes=("phrasebook",)), speaker("spk-a")], [])
    report = import_export(export, tmp_path / "out")
    assert (report.kept, report.excluded) == (0, {"no_training_scope": 1})


def test_reads_each_speakers_consent_version_and_none_for_a_row_without_one(tmp_path):
    speakers = [speaker("spk-a", consent_version="v" * 64), speaker("spk-b", consent_version=None),
                without(speaker("spk-c"), "consent_version")]
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")], speakers, [])
    with open_export(export) as archive:
        contents = read_export(archive)
    assert {speaker_id: row["consent_version"] for speaker_id, row in contents.speakers.items()} == {
        "spk-a": "v" * 64, "spk-b": None, "spk-c": None}


def test_the_dataset_never_carries_the_consent_version(tmp_path):
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")], [speaker("spk-a", consent_version="made-up-9")], [])
    out = tmp_path / "out"
    import_export(export, out)
    for path in out.rglob("*"):
        if path.is_file():
            assert b"made-up-9" not in path.read_bytes(), path.name


def test_excludes_every_recording_whose_id_repeats(tmp_path):
    recordings = [recording("r1", "spk-a", text=KA), recording("r1", "spk-a", text=KHA), recording("r2", "spk-a")]
    export = write_export(tmp_path / "e.zip", recordings, [speaker("spk-a")], [])
    out = tmp_path / "out"
    report = import_export(export, out)
    assert (report.kept, report.excluded) == (1, {"duplicate_id": 2})
    assert [row["file_name"] for row in read_metadata(out)] == ["audio/r2.flac"]


def without(row: dict, key: str) -> dict:
    return {name: value for name, value in row.items() if name != key}


@pytest.mark.parametrize(("recordings", "speakers", "validations", "message"), [
    ([recording("r1", "spk-a"), without(recording("r2", "spk-a"), "speaker")], [speaker("spk-a")], [],
     "manifest.jsonl line 2: missing required field 'speaker'"),
    ([recording("r1", "spk-a"), recording("r2", "spk-a", text=None)], [speaker("spk-a")], [],
     "manifest.jsonl line 2: field 'text' must be"),
    ([recording("r1", "spk-a")], [without(speaker("spk-a"), "withdrawn")], [],
     "speakers.jsonl line 1: missing required field 'withdrawn'"),
    ([recording("r1", "spk-a")], [speaker("spk-a", withdrawn="no")], [],
     "speakers.jsonl line 1: field 'withdrawn' must be"),
    ([recording("r1", "spk-a")], [speaker("spk-a", consent_version=5)], [],
     "speakers.jsonl line 1: field 'consent_version' must be str or null"),
    ([recording("r1", "spk-a")], [speaker("spk-a"), speaker("spk-b", consent_version="v" * 65)], [],
     "speakers.jsonl line 2: field 'consent_version' must be 1 to 64 characters"),
    ([recording("r1", "spk-a")], [speaker("spk-a", consent_version="")], [],
     "speakers.jsonl line 1: field 'consent_version' must be 1 to 64 characters"),
    ([recording("r1", "spk-a")], [speaker("spk-a")], [{"recording": "r1", "corrected_text": 5, "verdict": "ok"}],
     "validations.jsonl line 1: field 'corrected_text' must be"),
])
def test_malformed_rows_are_refused_before_anything_is_written(tmp_path, recordings, speakers, validations, message):
    export = write_export(tmp_path / "e.zip", recordings, speakers, validations)
    with pytest.raises(ValueError, match=message):
        import_export(export, tmp_path / "out")
    assert [path.name for path in tmp_path.iterdir()] == ["e.zip"]


@pytest.mark.parametrize(("content", "message"), [
    (b"{not json\n", "manifest.jsonl line 1: not valid JSON"),
    (b"[1, 2]\n", "manifest.jsonl line 1: expected a JSON object"),
    (b"\xff\n", "manifest.jsonl: not valid UTF-8"),
])
def test_unparseable_jsonl_is_refused_naming_the_file(tmp_path, content, message):
    export = tmp_path / "e.zip"
    with zipfile.ZipFile(export, "w") as archive:
        archive.writestr("manifest.jsonl", content)
    with pytest.raises(ValueError, match=message):
        import_export(export, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("missing", ["manifest.jsonl", "speakers.jsonl", "validations.jsonl"])
def test_export_missing_a_jsonl_file_is_refused_and_writes_nothing(tmp_path, missing):
    contents = {
        "manifest.jsonl": json.dumps(recording("r1", "spk-a")) + "\n",
        "speakers.jsonl": json.dumps(speaker("spk-a")) + "\n",
        "validations.jsonl": json.dumps({"recording": "r1", "validator": "spk-a", "verdict": "bad", "corrected_text": None}) + "\n",
    }
    export = tmp_path / "e.zip"
    with zipfile.ZipFile(export, "w") as archive:
        for name, text in contents.items():
            if name != missing:
                archive.writestr(name, text)
        archive.writestr("audio/r1.wav", wav_bytes(0.5))
    with pytest.raises(ValueError, match=f"{missing} is missing"):
        import_export(export, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_corrupt_zip_is_refused_and_writes_nothing(tmp_path):
    export = tmp_path / "e.zip"
    export.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a readable zip"):
        import_export(export, tmp_path / "out")
    assert [path.name for path in tmp_path.iterdir()] == ["e.zip"]


def test_missing_export_writes_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        import_export(tmp_path / "absent.zip", tmp_path / "out")
    assert not list(tmp_path.iterdir())


def test_undecodable_audio_fails_the_import_and_leaves_nothing_behind(tmp_path):
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a"), recording("r2", "spk-a")], [speaker("spk-a")], [],
                          omit_audio=("audio/r2.wav",))
    with zipfile.ZipFile(export, "a") as archive:
        archive.writestr("audio/r2.wav", b"not audio")
    with pytest.raises(ValueError, match="audio/r2.wav"):
        import_export(export, tmp_path / "out")
    assert [path.name for path in tmp_path.iterdir()] == ["e.zip"]


def test_imports_into_an_existing_empty_directory(export, tmp_path):
    out = tmp_path / "dataset"
    out.mkdir()
    assert import_export(export, out).kept == 3
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".")] == []


def test_rejects_a_member_that_inflates_past_the_compression_ratio_limit(tmp_path):
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")], [speaker("spk-a")], [])
    with zipfile.ZipFile(export, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("audio/padding.wav", bytes(1_000_000))
    with pytest.raises(ValueError, match="audio/padding.wav"):
        import_export(export, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_rejects_a_jsonl_member_over_the_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("rlp_asr.import_export.JSONL_SIZE_LIMIT", 100)
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")], [speaker("spk-a")], [])
    with pytest.raises(ValueError, match="manifest.jsonl"):
        import_export(export, tmp_path / "out")


def test_rejects_an_audio_member_over_the_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("rlp_asr.import_export.AUDIO_SIZE_LIMIT", 1000)
    export = write_export(tmp_path / "e.zip", [recording("r1", "spk-a")], [speaker("spk-a")], [])
    with pytest.raises(ValueError, match="audio/r1.wav"):
        import_export(export, tmp_path / "out")
