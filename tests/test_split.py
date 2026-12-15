import json
from pathlib import Path

import pytest
import soundfile

from conftest import sine
from rlp_asr.split import dataset_digest, in_test_set, split_dataset

KA, KHA = "ꤊ", "ꤋ"


def write_dataset(directory: Path, speakers: list[str], clips_per_speaker: int = 2) -> Path:
    """A generated dataset in the shape `import-export` writes: tones, invented text and invented speakers."""
    (directory / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker in speakers:
        for clip in range(clips_per_speaker):
            file_name = f"audio/{speaker}-{clip}.flac"
            soundfile.write(directory / file_name, sine(0.5), 16000, format="FLAC", subtype="PCM_16")
            rows.append({"file_name": file_name, "text": KA + KHA, "language": "kyu", "script": "Kali", "speaker": speaker,
                         "variety": "kyu", "mode": "read", "duration_s": 0.5})
    lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (directory / "metadata.jsonl").write_text(lines, encoding="utf-8")
    return directory


def speakers_of(path: Path) -> set[str]:
    return {json.loads(line)["speaker"] for line in path.read_text(encoding="utf-8").splitlines()}


SPEAKERS = [f"spk-{number:06x}" for number in range(20)]


def test_no_speaker_is_on_both_sides(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS)
    split_dataset(dataset, 0.2)
    train, test = speakers_of(dataset / "train.jsonl"), speakers_of(dataset / "test.jsonl")
    assert train and test
    assert not train & test
    assert train | test == set(SPEAKERS)


def test_split_keeps_every_row_unchanged(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS)
    split_dataset(dataset, 0.2)
    metadata = (dataset / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    split = [*(dataset / "train.jsonl").read_text(encoding="utf-8").splitlines(),
             *(dataset / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(split) == sorted(metadata)


def test_a_speaker_keeps_its_side_when_others_are_added(tmp_path):
    before = write_dataset(tmp_path / "before", SPEAKERS[:10])
    after = write_dataset(tmp_path / "after", SPEAKERS)
    split_dataset(before, 0.3)
    split_dataset(after, 0.3)
    assert speakers_of(before / "test.jsonl") == speakers_of(after / "test.jsonl") & set(SPEAKERS[:10])
    assert speakers_of(before / "train.jsonl") == speakers_of(after / "train.jsonl") & set(SPEAKERS[:10])


def test_side_depends_only_on_the_speaker_and_fraction():
    assert [in_test_set(speaker, 0.5) for speaker in SPEAKERS] == [in_test_set(speaker, 0.5) for speaker in SPEAKERS]
    assert all(in_test_set(speaker, 0.3) <= in_test_set(speaker, 0.6) for speaker in SPEAKERS)


def test_an_empty_side_is_refused_and_nothing_is_written(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:1])
    with pytest.raises(ValueError, match="empty"):
        split_dataset(dataset, 0.5)
    assert not (dataset / "train.jsonl").exists()
    assert not (dataset / "test.jsonl").exists()


def test_the_refusal_names_no_speaker(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:1])
    with pytest.raises(ValueError) as error:
        split_dataset(dataset, 0.5)
    assert SPEAKERS[0] not in str(error.value)


def test_report_counts_clips_and_seconds_on_each_side(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS, clips_per_speaker=3)
    report = split_dataset(dataset, 0.2)
    assert report.train_clips + report.test_clips == 60
    assert report.train_seconds == pytest.approx(0.5 * report.train_clips)
    assert report.test_seconds == pytest.approx(0.5 * report.test_clips)
    assert report.dataset_digest == dataset_digest(dataset)


def test_digest_is_stable_and_ignores_row_order(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:4])
    first = dataset_digest(dataset)
    metadata = dataset / "metadata.jsonl"
    metadata.write_text("".join(reversed(metadata.read_text(encoding="utf-8").splitlines(keepends=True))), encoding="utf-8")
    assert dataset_digest(dataset) == first
    assert len(first) == 64 and first == first.lower()


def test_digest_changes_when_an_audio_byte_changes(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:4])
    before = dataset_digest(dataset)
    audio = dataset / f"audio/{SPEAKERS[2]}-1.flac"
    data = bytearray(audio.read_bytes())
    data[-1] ^= 1
    audio.write_bytes(bytes(data))
    assert dataset_digest(dataset) != before


def test_digest_changes_when_a_row_changes(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:4])
    before = dataset_digest(dataset)
    metadata = dataset / "metadata.jsonl"
    metadata.write_text(metadata.read_text(encoding="utf-8").replace(KA + KHA, KHA + KA, 1), encoding="utf-8")
    assert dataset_digest(dataset) != before


def test_digest_changes_when_a_row_is_removed(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:4])
    before = dataset_digest(dataset)
    metadata = dataset / "metadata.jsonl"
    metadata.write_text("".join(metadata.read_text(encoding="utf-8").splitlines(keepends=True)[1:]), encoding="utf-8")
    assert dataset_digest(dataset) != before


def test_a_row_without_a_speaker_is_refused(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:4])
    (dataset / "metadata.jsonl").write_text(json.dumps({"file_name": "audio/x.flac", "text": KA}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1.*speaker"):
        split_dataset(dataset, 0.2)


def test_missing_audio_is_refused(tmp_path):
    dataset = write_dataset(tmp_path / "d", SPEAKERS[:4])
    (dataset / f"audio/{SPEAKERS[0]}-0.flac").unlink()
    with pytest.raises(FileNotFoundError):
        dataset_digest(dataset)
