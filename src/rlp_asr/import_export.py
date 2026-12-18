"""Turning an rlp-app export zip into a training dataset of FLAC files and metadata.jsonl."""

import io
import json
import shutil
import tempfile
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import soundfile

from rlp_asr.audio import TARGET_SAMPLE_RATE, UnreadableAudioError, duration_seconds, load_audio

# The dataset carries these fields and nothing else; anything more risks identifying a speaker.
METADATA_FIELDS = ("file_name", "text", "language", "script", "speaker", "variety", "mode", "duration_s")

# Uncompressed limits per zip member, checked before anything is read, so a zip bomb is refused.
JSONL_SIZE_LIMIT = 20 * 1024 * 1024
AUDIO_SIZE_LIMIT = 50 * 1024 * 1024
COMPRESSION_RATIO_LIMIT = 100

MANIFEST_FIELDS = {"id": str, "audio": str, "speaker": str, "text": str, "language": str, "script": str, "mode": str}
SPEAKER_FIELDS = {"speaker": str, "variety": str, "scopes": list, "withdrawn": bool}
# An export from before the app recorded which consent explanation a speaker heard has no consent_version.
SPEAKER_OPTIONAL_FIELDS = {"consent_version": (str, type(None))}
CONSENT_VERSION_LIMIT = 64
VALIDATION_FIELDS = {"recording": str, "verdict": str}
VALIDATION_OPTIONAL_FIELDS = {"corrected_text": (str, type(None))}


class ExportError(ValueError):
    """The export is malformed or unsafe to read."""


@dataclass
class ImportReport:
    kept: int = 0
    excluded: dict[str, int] = field(default_factory=dict)
    duplicate_speakers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExportContents:
    recordings: list[dict]
    speakers: dict[str, dict]
    corrections: dict[str, str]
    rejected: set[str]
    duplicate_ids: set[str]
    duplicate_speakers: list[str]
    members: set[str]


@contextmanager
def open_export(export: Path) -> Iterator[zipfile.ZipFile]:
    try:
        with zipfile.ZipFile(export) as archive:
            yield archive
    except zipfile.BadZipFile as error:
        raise ExportError(f"{export} is not a readable zip: {error}") from None


def check_member_sizes(archive: zipfile.ZipFile) -> None:
    """Refuse the export if any member would inflate past its size or compression ratio limit."""
    for member in archive.infolist():
        limit = JSONL_SIZE_LIMIT if member.filename.endswith(".jsonl") else AUDIO_SIZE_LIMIT
        if member.file_size > limit:
            raise ExportError(f"{member.filename} is {member.file_size} bytes uncompressed; the limit is {limit}")
        if member.file_size > COMPRESSION_RATIO_LIMIT * max(member.compress_size, 1):
            raise ExportError(f"{member.filename} inflates more than {COMPRESSION_RATIO_LIMIT}-fold; refusing a possible zip bomb")


def type_names(expected: type | tuple[type, ...]) -> str:
    types = expected if isinstance(expected, tuple) else (expected,)
    return " or ".join("null" if kind is type(None) else kind.__name__ for kind in types)


def check_speaker_row(row: dict, location: str) -> dict:
    """The row with its consent version, None when it has none, refusing one that is empty or too long."""
    version = row.setdefault("consent_version", None)
    if version is not None and not 1 <= len(version) <= CONSENT_VERSION_LIMIT:
        raise ExportError(f"{location}: field 'consent_version' must be 1 to {CONSENT_VERSION_LIMIT} characters")
    return row


def parse_row(line: str, location: str, required: dict, optional: dict) -> dict:
    """One JSON object with every required field, and every field it has of the expected type."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError as error:
        raise ExportError(f"{location}: not valid JSON ({error.msg})") from None
    if not isinstance(row, dict):
        raise ExportError(f"{location}: expected a JSON object")

    for key in required:
        if key not in row:
            raise ExportError(f"{location}: missing required field {key!r}")
    for key, expected in (required | optional).items():
        if key in row and not isinstance(row[key], expected):
            raise ExportError(f"{location}: field {key!r} must be {type_names(expected)}")
    return row


def read_jsonl(archive: zipfile.ZipFile, name: str, required: dict, optional: dict | None = None,
               check: Callable[[dict, str], dict] = lambda row, location: row) -> list[dict]:
    """Checked rows of a JSONL member, which every app export carries even when empty; check may refuse a row."""
    if name not in archive.namelist():
        raise ExportError(f"{name} is missing; the export is incomplete")
    try:
        text = archive.read(name).decode("utf-8")
    except UnicodeDecodeError as error:
        raise ExportError(f"{name}: not valid UTF-8 ({error.reason})") from None
    return [
        check(parse_row(line, f"{name} line {number}", required, optional or {}), f"{name} line {number}")
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]


def repeated(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def merge_speaker(earlier: dict, later: dict) -> dict:
    """Fail closed: a withdrawal in either row wins and only scopes granted in both remain."""
    return {
        **earlier,
        "withdrawn": earlier["withdrawn"] or later["withdrawn"],
        "scopes": [scope for scope in earlier["scopes"] if scope in later["scopes"]],
    }


def merge_speaker_rows(rows: list[dict]) -> dict[str, dict]:
    speakers: dict[str, dict] = {}
    for row in rows:
        earlier = speakers.get(row["speaker"])
        speakers[row["speaker"]] = row if earlier is None else merge_speaker(earlier, row)
    return speakers


def corrected_texts(validations: list[dict]) -> dict[str, str]:
    """The last correction for each recording."""
    return {row["recording"]: row["corrected_text"] for row in validations if row.get("corrected_text") is not None}


def current_checks(validations: list[dict], speakers: dict[str, dict]) -> list[dict]:
    """The validations whose validator is listed and has not withdrawn."""
    return [
        row for row in validations
        if row.get("validator") in speakers and not speakers[row["validator"]]["withdrawn"]
    ]


def rejected_recordings(validations: list[dict]) -> set[str]:
    """Recordings a validator marked bad without offering a correction."""
    return {row["recording"] for row in validations if row["verdict"] == "bad" and row.get("corrected_text") is None}


def read_export(archive: zipfile.ZipFile) -> ExportContents:
    """Parse and check every JSONL file of the export."""
    recordings = read_jsonl(archive, "manifest.jsonl", MANIFEST_FIELDS)
    speaker_rows = read_jsonl(archive, "speakers.jsonl", SPEAKER_FIELDS, SPEAKER_OPTIONAL_FIELDS, check_speaker_row)
    validations = read_jsonl(archive, "validations.jsonl", VALIDATION_FIELDS, VALIDATION_OPTIONAL_FIELDS)
    speakers = merge_speaker_rows(speaker_rows)
    checks = current_checks(validations, speakers)
    return ExportContents(
        recordings=recordings,
        speakers=speakers,
        corrections=corrected_texts(checks),
        rejected=rejected_recordings(checks),
        duplicate_ids=set(repeated(row["id"] for row in recordings)),
        duplicate_speakers=repeated(row["speaker"] for row in speaker_rows),
        members=set(archive.namelist()),
    )


def is_plain_file_name(name: str) -> bool:
    """True only for a single path component, so the name can never point outside its directory."""
    return name not in ("", ".", "..") and not any(separator in name for separator in ("/", "\\", "\0"))


def is_recording_audio_path(path: str) -> bool:
    """True only for `audio/<file>`, so consent audio or a traversal can never be imported."""
    parts = PurePosixPath(path).parts
    return len(parts) == 2 and parts[0] == "audio" and parts[1] not in ("..", ".")


def exclusion_reason(recording: dict, text: str, contents: ExportContents) -> str | None:
    """Why a recording must stay out of the dataset, or None if it may go in."""
    if not is_plain_file_name(recording["id"]):
        return "invalid_id"
    # Every copy of a repeated id is excluded, as there is no telling which one carries the right label.
    if recording["id"] in contents.duplicate_ids:
        return "duplicate_id"
    speaker = contents.speakers.get(recording["speaker"])
    if speaker is None:
        return "unknown_speaker"
    if speaker["withdrawn"]:
        return "consent_withdrawn"
    if "training" not in speaker["scopes"]:
        return "no_training_scope"
    if recording["id"] in contents.rejected:
        return "rejected_by_validator"
    if not text:
        return "empty_text"
    if not is_recording_audio_path(recording["audio"]):
        return "audio_outside_audio_dir"
    if recording["audio"] not in contents.members:
        return "audio_missing"
    return None


def write_flac(archive: zipfile.ZipFile, member: str, destination: Path) -> float:
    """Convert one archived recording to 16 kHz mono FLAC; returns its duration in seconds."""
    try:
        samples = load_audio(io.BytesIO(archive.read(member)))
    except UnreadableAudioError as error:
        raise ExportError(f"{member}: {error}") from None
    soundfile.write(destination, samples, TARGET_SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return round(duration_seconds(samples), 3)


def write_dataset(archive: zipfile.ZipFile, contents: ExportContents, out: Path) -> ImportReport:
    """Write the recordings that may go in as FLAC files and metadata.jsonl into the empty directory `out`."""
    report = ImportReport(duplicate_speakers=contents.duplicate_speakers)
    excluded: Counter[str] = Counter()
    (out / "audio").mkdir()
    with (out / "metadata.jsonl").open("w", encoding="utf-8") as metadata:
        for recording in contents.recordings:
            text = unicodedata.normalize("NFC", contents.corrections.get(recording["id"], recording["text"])).strip()
            reason = exclusion_reason(recording, text, contents)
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
                "variety": contents.speakers[recording["speaker"]]["variety"],
                "mode": recording["mode"],
                "duration_s": duration,
            }
            metadata.write(json.dumps(row, ensure_ascii=False) + "\n")
            report.kept += 1

    report.excluded = dict(excluded)
    return report


def publish(staging: Path, out: Path) -> None:
    """Move the finished dataset into place; `out` must be absent or empty."""
    if out.exists():
        out.rmdir()
    staging.rename(out)


def import_export(export: Path, out: Path) -> ImportReport:
    """Write the consented, transcribed recordings of an app export into an empty `out` directory.

    Nothing is written to `out` unless the whole import succeeds.
    """
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; import into a fresh directory so no withdrawn data lingers")

    with open_export(export) as archive:
        check_member_sizes(archive)
        contents = read_export(archive)

        out.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
        try:
            report = write_dataset(archive, contents, staging)
            publish(staging, out)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return report
