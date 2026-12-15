"""Tracing a speaker to the models trained on them and the datasets that still hold them."""

import json
from pathlib import Path

from rlp_asr.fine_tune import SPEAKERS_FILE, TRAINING_FILE, read_speakers

METADATA_FILE = "metadata.jsonl"


def find_directories(paths: list[Path], file_name: str) -> list[Path]:
    """Every directory at or below each path that holds `file_name`; a path holding none is an error."""
    found = []
    for path in paths:
        directories = sorted(file.parent for file in path.rglob(file_name))
        if not directories:
            raise FileNotFoundError(f"{path} holds no {file_name}")
        found.extend(directories)
    return found


def models_trained_on(speaker: str, models: list[Path]) -> list[Path]:
    """The runs, exports and releases under `models` whose speaker list holds the speaker."""
    directories = find_directories(models, TRAINING_FILE)
    untraceable = [directory for directory in directories if not (directory / SPEAKERS_FILE).is_file()]
    if untraceable:
        raise FileNotFoundError(f"no {SPEAKERS_FILE} in {', '.join(map(str, untraceable))}, so who trained it is unknown")
    return [directory for directory in directories if speaker in read_speakers(directory / SPEAKERS_FILE)]


def datasets_holding(speaker: str, datasets: list[Path]) -> list[Path]:
    """The datasets under `datasets` whose metadata holds the speaker."""
    holding = []
    for directory in find_directories(datasets, METADATA_FILE):
        lines = (directory / METADATA_FILE).read_text(encoding="utf-8").splitlines()
        if any(json.loads(line).get("speaker") == speaker for line in lines if line.strip()):
            holding.append(directory)
    return holding
