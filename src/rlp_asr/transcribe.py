"""Collecting audio inputs and transcribing them with a recogniser."""

import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from rlp_asr.audio import TARGET_SAMPLE_RATE, ClipTooLongError, UnreadableAudioError, check_clip_length, load_audio

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


class Recogniser(Protocol):
    def transcribe(self, samples: np.ndarray) -> str:
        """Transcribe 16 kHz mono float32 samples."""
        ...


@dataclass(frozen=True)
class AudioItem:
    key: str
    path: Path


def manifest_items(manifest: Path) -> list[AudioItem]:
    """Entries of a JSONL manifest with an `audio` or `file_name` path relative to the manifest."""
    items = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        key = entry.get("audio") or entry["file_name"]
        items.append(AudioItem(key=key, path=manifest.parent / key))
    return items


def collect_audio_items(paths: Iterable[Path]) -> list[AudioItem]:
    """Expand files, directories (recursively) and .jsonl manifests into audio items."""
    items = []
    for path in paths:
        if path.suffix == ".jsonl":
            items.extend(manifest_items(path))
        elif path.is_dir():
            found = sorted(file for file in path.rglob("*") if file.suffix.lower() in AUDIO_SUFFIXES)
            items.extend(AudioItem(key=str(file), path=file) for file in found)
        else:
            items.append(AudioItem(key=str(path), path=path))
    return items


def transcribe_items(items: Iterable[AudioItem], recogniser: Recogniser) -> tuple[list[dict], list[str]]:
    """Transcribe each item; unreadable clips and clips too long for the model are refused, not truncated."""
    results = []
    refused = []
    for item in items:
        try:
            samples = load_audio(item.path)
            check_clip_length(samples)
        except (UnreadableAudioError, ClipTooLongError) as error:
            refused.append(f"{item.key}: {error}")
            print(f"refused {item.key}: {error}", file=sys.stderr)
            continue
        results.append({"audio": item.key, "hypothesis": recogniser.transcribe(samples)})
    return results, refused


class SherpaOnnxRecogniser:
    """Omnilingual CTC through sherpa-onnx; the model takes no language hint."""

    def __init__(self, model: Path, tokens: Path, threads: int = 4) -> None:
        import sherpa_onnx

        self._recogniser = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(model), tokens=str(tokens), num_threads=threads
        )

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self._recogniser.create_stream()
        stream.accept_waveform(sample_rate=TARGET_SAMPLE_RATE, waveform=samples)
        self._recogniser.decode_stream(stream)
        return stream.result.text.strip()
