"""Character and word error rates over Unicode code points after NFC."""

import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein distance: substitutions, insertions and deletions each cost one."""
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            substitution = previous[column - 1] + (reference_item != hypothesis_item)
            current.append(min(previous[column] + 1, current[column - 1] + 1, substitution))
        previous = current
    return previous[-1]


def normalise(text: str, strip_punctuation: bool = True) -> str:
    """NFC-normalise, optionally drop Unicode punctuation (category P*), and collapse whitespace."""
    text = unicodedata.normalize("NFC", text)
    if strip_punctuation:
        text = "".join(" " if unicodedata.category(character).startswith("P") else character for character in text)
    return " ".join(text.split())


def character_error_rate(reference: str, hypothesis: str, strip_punctuation: bool = True) -> float:
    """Edits per reference code point, spaces included."""
    reference = normalise(reference, strip_punctuation)
    hypothesis = normalise(hypothesis, strip_punctuation)
    if not reference:
        raise ValueError("reference is empty after normalisation")
    return edit_distance(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str, strip_punctuation: bool = True) -> float:
    """Edits per reference word, words split on whitespace."""
    reference_words = normalise(reference, strip_punctuation).split()
    hypothesis_words = normalise(hypothesis, strip_punctuation).split()
    if not reference_words:
        raise ValueError("reference is empty after normalisation")
    return edit_distance(reference_words, hypothesis_words) / len(reference_words)


@dataclass(frozen=True)
class ClipScore:
    audio: str
    character_edits: int
    character_count: int
    word_edits: int
    word_count: int

    @property
    def character_error_rate(self) -> float:
        return self.character_edits / self.character_count

    @property
    def word_error_rate(self) -> float:
        return self.word_edits / self.word_count


@dataclass(frozen=True)
class ScoreResult:
    clips: list[ClipScore]

    @property
    def character_error_rate(self) -> float:
        """Pooled over all clips, so longer clips weigh more."""
        return sum(clip.character_edits for clip in self.clips) / sum(clip.character_count for clip in self.clips)

    @property
    def word_error_rate(self) -> float:
        return sum(clip.word_edits for clip in self.clips) / sum(clip.word_count for clip in self.clips)


def score_clip(audio: str, reference: str, hypothesis: str, strip_punctuation: bool) -> ClipScore:
    reference = normalise(reference, strip_punctuation)
    hypothesis = normalise(hypothesis, strip_punctuation)
    if not reference:
        raise ValueError(f"{audio}: reference is empty after normalisation")
    return ClipScore(
        audio=audio,
        character_edits=edit_distance(reference, hypothesis),
        character_count=len(reference),
        word_edits=edit_distance(reference.split(), hypothesis.split()),
        word_count=len(reference.split()),
    )


def score_pairs(pairs: Iterable[tuple[str, str, str]], strip_punctuation: bool = True) -> ScoreResult:
    """Score (audio, reference, hypothesis) triples; there must be at least one."""
    clips = [score_clip(audio, reference, hypothesis, strip_punctuation) for audio, reference, hypothesis in pairs]
    if not clips:
        raise ValueError("no references to score")
    return ScoreResult(clips)
