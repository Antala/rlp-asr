import io
import json
import zipfile
from pathlib import Path

import pytest
import soundfile

from conftest import wav_bytes
from rlp_asr.import_export import METADATA_FIELDS, import_export

KA, KHA = "ꤊ", "ꤋ"


def recording(id: str, speaker: str, text: str = KA, **overrides) -> dict:
    entry = {
        "id": id, "audio": f"audio/{id}.wav", "language": "kyu", "script": "Kali", "text": text,
        "text_status": "transcribed", "english": "hello", "mode": "read", "prompt_id": None,
        "speaker": speaker, "duration_s": 0.5, "sample_rate": 16000, "recorded_on": "2026-12-01",
        "app_version": "0.1.0",
    }
    entry.update(overrides)
    return entry


def speaker(id: str, scopes=("phrasebook", "training"), withdrawn=False) -> dict:
    return {"speaker": id, "variety": "kyu", "scopes": list(scopes), "consent_audio": f"consent/{id}.wav",
            "consented_on": "2026-11-30", "withdrawn": withdrawn}


def write_export(path: Path, recordings, speakers, validations, extra_audio=()) -> Path:
    def lines(rows):
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.jsonl", lines(recordings))
        archive.writestr("speakers.jsonl", lines(speakers))
        archive.writestr("validations.jsonl", lines(validations))
        for row in recordings:
            if row["audio"].startswith("audio/"):
                archive.writestr(row["audio"], wav_bytes(0.5))
        for row in speakers:
            archive.writestr(row["consent_audio"], wav_bytes(0.5))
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
