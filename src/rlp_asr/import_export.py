"""Turning an rlp-app export zip into a training dataset of FLAC files and metadata.jsonl."""

import io
import json
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import soundfile

from rlp_asr.audio import TARGET_SAMPLE_RATE, duration_seconds, load_audio

# The dataset carries these fields and nothing else; anything more risks identifying a speaker.
METADATA_FIELDS = ("file_name", "text", "language", "script", "speaker", "variety", "mode", "duration_s")


@dataclass
class ImportReport:
    kept: int = 0
    excluded: dict[str, int] = field(default_factory=dict)


def read_jsonl(archive: zipfile.ZipFile, name: str) -> list[dict]:
    if name not in archive.namelist():
        return []
    text = archive.read(name).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def corrected_texts(validations: list[dict]) -> dict[str, str]:
    """The last correction for each recording."""
    return {row["recording"]: row["corrected_text"] for row in validations if row.get("corrected_text") is not None}


def rejected_recordings(validations: list[dict]) -> set[str]:
    """Recordings a validator marked bad without offering a correction."""
    return {row["recording"] for row in validations if row["verdict"] == "bad" and row.get("corrected_text") is None}


def is_recording_audio_path(path: str) -> bool:
    """True only for `audio/<file>`, so consent audio or a traversal can never be imported."""
    parts = PurePosixPath(path).parts
    return len(parts) == 2 and parts[0] == "audio" and parts[1] not in ("..", ".")


def exclusion_reason(recording: dict, speakers: dict[str, dict], rejected: set[str], text: str, members: set[str]) -> str | None:
    """Why a recording must stay out of the dataset, or None if it may go in."""
    speaker = speakers.get(recording["speaker"])
    if speaker is None:
        return "unknown_speaker"
    if speaker["withdrawn"]:
        return "consent_withdrawn"
    if "training" not in speaker["scopes"]:
        return "no_training_scope"
    if recording["id"] in rejected:
        return "rejected_by_validator"
    if not text:
        return "empty_text"
    if not is_recording_audio_path(recording["audio"]):
        return "audio_outside_audio_dir"
    if recording["audio"] not in members:
        return "audio_missing"
    return None


def write_flac(archive: zipfile.ZipFile, member: str, destination: Path) -> float:
    """Convert one archived recording to 16 kHz mono FLAC; returns its duration in seconds."""
    samples = load_audio(io.BytesIO(archive.read(member)))
    soundfile.write(destination, samples, TARGET_SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return round(duration_seconds(samples), 3)


def import_export(export: Path, out: Path) -> ImportReport:
    """Write the consented, transcribed recordings of an app export into an empty `out` directory."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; import into a fresh directory so no withdrawn data lingers")

    report = ImportReport()
    excluded: Counter[str] = Counter()
    (out / "audio").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(export) as archive, (out / "metadata.jsonl").open("w", encoding="utf-8") as metadata:
        members = set(archive.namelist())
        speakers = {row["speaker"]: row for row in read_jsonl(archive, "speakers.jsonl")}
        validations = read_jsonl(archive, "validations.jsonl")
        corrections = corrected_texts(validations)
        rejected = rejected_recordings(validations)

        for recording in read_jsonl(archive, "manifest.jsonl"):
            text = unicodedata.normalize("NFC", corrections.get(recording["id"], recording["text"])).strip()
            reason = exclusion_reason(recording, speakers, rejected, text, members)
            if reason is not None:
                excluded[reason] += 1
                continue

            file_name = f"audio/{recording['id']}.flac"
            duration = write_flac(archive, recording["audio"], out / file_name)
            row = {
                "file_name": file_name,
                "text": text,
                "language": recording["language"],
                "script": recording["script"],
                "speaker": recording["speaker"],
                "variety": speakers[recording["speaker"]]["variety"],
                "mode": recording["mode"],
                "duration_s": duration,
            }
            metadata.write(json.dumps(row, ensure_ascii=False) + "\n")
            report.kept += 1

    report.excluded = dict(excluded)
    return report
