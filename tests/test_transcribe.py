import json
from pathlib import Path

import numpy as np

from rlp_asr.transcribe import AudioItem, collect_audio_items, transcribe_items


class FakeRecogniser:
    def __init__(self) -> None:
        self.lengths: list[int] = []

    def transcribe(self, samples: np.ndarray) -> str:
        self.lengths.append(len(samples))
        return f"len{len(samples)}"


def test_collects_files_and_directories(write_wav, tmp_path):
    single = write_wav("one.wav", 0.1)
    write_wav("folder/two.wav", 0.1)
    write_wav("folder/nested/three.wav", 0.1)
    (tmp_path / "folder" / "notes.txt").write_text("not audio")
    items = collect_audio_items([single, tmp_path / "folder"])
    assert [item.path.name for item in items] == ["one.wav", "three.wav", "two.wav"]


def test_collects_manifest_entries_keyed_as_written(write_wav, tmp_path):
    write_wav("data/audio/x.wav", 0.1)
    manifest = tmp_path / "data" / "metadata.jsonl"
    manifest.write_text(json.dumps({"file_name": "audio/x.wav", "text": "t"}) + "\n")
    items = collect_audio_items([manifest])
    assert items == [AudioItem(key="audio/x.wav", path=tmp_path / "data" / "audio" / "x.wav")]


def test_transcribe_resamples_and_refuses_long_clips(write_wav):
    short = write_wav("short.wav", 1.0, sample_rate=8000)
    long = write_wav("long.wav", 41.0)
    recogniser = FakeRecogniser()
    results, refused = transcribe_items([AudioItem(str(short), short), AudioItem(str(long), long)], recogniser)
    assert results == [{"audio": str(short), "hypothesis": "len16000"}]
    assert len(refused) == 1 and "41.0 s" in refused[0]


def test_transcribe_refuses_unreadable_audio_and_carries_on(write_wav, tmp_path):
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not audio")
    good = write_wav("good.wav", 1.0)
    results, refused = transcribe_items([AudioItem("broken.wav", broken), AudioItem("good.wav", good)], FakeRecogniser())
    assert results == [{"audio": "good.wav", "hypothesis": "len16000"}]
    assert len(refused) == 1 and refused[0].startswith("broken.wav: ")
