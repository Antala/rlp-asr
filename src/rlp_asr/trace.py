"""Tracing a speaker to the datasets that hold them and the models trained on those datasets."""

import json
from dataclasses import dataclass
from pathlib import Path

from rlp_asr.fine_tune import TRAINING_FILE
from rlp_asr.split import digest_rows

# The rows files `import-export` and `split` write; `fine-tune` records the digest of the one it trained on.
ROWS_FILES = ("metadata.jsonl", "train.jsonl", "test.jsonl")


@dataclass(frozen=True)
class RowsFile:
    path: Path
    digest: str


@dataclass(frozen=True)
class TracedModel:
    directory: Path
    rows_file: Path
    # False when the model was built on a model trained on the rows file.
    direct: bool


@dataclass(frozen=True)
class Trace:
    rows_files: list[RowsFile]
    models: list[TracedModel]


def find_directories(paths: list[Path], file_name: str) -> list[Path]:
    """Every directory at or below each path that holds `file_name`; a path holding none is an error."""
    found = []
    for path in paths:
        directories = sorted(file.parent for file in path.rglob(file_name))
        if not directories:
            raise FileNotFoundError(f"{path} holds no {file_name}")
        found.extend(directories)
    return found


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rows_files_holding(dataset: Path, speaker: str) -> list[RowsFile]:
    holding = []
    for name in ROWS_FILES:
        path = dataset / name
        if not path.is_file():
            continue
        rows = read_rows(path)
        if any(row.get("speaker") == speaker for row in rows):
            holding.append(RowsFile(path, digest_rows(dataset, rows)))
    return holding


def models_trained_on(rows_files: list[RowsFile], model_directories: list[Path]) -> list[TracedModel]:
    traced = []
    for directory in model_directories:
        record = json.loads((directory / TRAINING_FILE).read_text(encoding="utf-8"))
        for rows_file in rows_files:
            if rows_file.digest == record["train_split_sha256"]:
                traced.append(TracedModel(directory, rows_file.path, direct=True))
            elif rows_file.digest in record["base_training"]:
                traced.append(TracedModel(directory, rows_file.path, direct=False))
    return traced


def trace(speaker: str, datasets: list[Path], models: list[Path]) -> Trace:
    """The rows files under `datasets` that hold the speaker, and the models under `models` whose training record names one.

    A dataset is matched as it is now, so trace before deleting or re-splitting anything.
    """
    model_directories = find_directories(models, TRAINING_FILE)
    rows_files = [rows_file for dataset in find_directories(datasets, ROWS_FILES[0])
                  for rows_file in rows_files_holding(dataset, speaker)]
    return Trace(rows_files, models_trained_on(rows_files, model_directories))
