"""Splitting a dataset by speaker into a training and a held-out test set, and the digest that names the dataset."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FIELDS = {"file_name": str, "speaker": str, "duration_s": (int, float)}


@dataclass(frozen=True)
class SplitReport:
    train_clips: int
    test_clips: int
    train_seconds: float
    test_seconds: float
    dataset_digest: str


def in_test_set(speaker: str, test_fraction: float) -> bool:
    """Whether a speaker's clips are held out; fixed by the speaker alone, so the test set stays put as a dataset grows."""
    digest = hashlib.sha256(f"rlp-asr-split:{speaker}".encode()).digest()
    return int.from_bytes(digest[:8]) / 2**64 < test_fraction


def read_metadata(dataset: Path) -> list[dict]:
    """The rows of a dataset's metadata.jsonl, each checked for the fields a split needs."""
    rows = []
    text = (dataset / "metadata.jsonl").read_text(encoding="utf-8")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"metadata.jsonl line {number}: not valid JSON ({error.msg})") from None
        if not isinstance(row, dict):
            raise ValueError(f"metadata.jsonl line {number}: expected a JSON object")
        for key, expected in REQUIRED_FIELDS.items():
            if not isinstance(row.get(key), expected):
                raise ValueError(f"metadata.jsonl line {number}: missing or malformed field {key!r}")
        rows.append(row)
    return rows


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest_rows(dataset: Path, rows: list[dict]) -> str:
    """SHA-256 over the canonical rows, sorted, each with its audio file's SHA-256."""
    entries = sorted(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\t" + file_sha256(dataset / row["file_name"])
        for row in rows
    )
    return hashlib.sha256("".join(entry + "\n" for entry in entries).encode()).hexdigest()


def dataset_digest(dataset: Path) -> str:
    """A digest that changes when any row of metadata.jsonl or any byte of its audio changes, and not with row order."""
    return digest_rows(dataset, read_metadata(dataset))


def write_rows(rows: list[dict], path: Path) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def split_dataset(dataset: Path, test_fraction: float) -> SplitReport:
    """Write train.jsonl and test.jsonl beside metadata.jsonl, splitting its rows by speaker.

    Refuses, writing nothing, if either side would be empty.
    """
    rows = read_metadata(dataset)
    digest = digest_rows(dataset, rows)
    test = [row for row in rows if in_test_set(row["speaker"], test_fraction)]
    train = [row for row in rows if not in_test_set(row["speaker"], test_fraction)]
    if not train or not test:
        empty = "training" if not train else "test"
        raise ValueError(f"the {empty} side would be empty; a split needs more speakers or a different --test-fraction")

    write_rows(train, dataset / "train.jsonl")
    write_rows(test, dataset / "test.jsonl")
    return SplitReport(
        train_clips=len(train),
        test_clips=len(test),
        train_seconds=sum(row["duration_s"] for row in train),
        test_seconds=sum(row["duration_s"] for row in test),
        dataset_digest=digest,
    )
