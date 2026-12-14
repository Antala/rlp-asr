import unicodedata

import pytest

from rlp_asr.scoring import (
    ClipScore,
    character_error_rate,
    edit_distance,
    normalise,
    score_pairs,
    word_error_rate,
)

# Kayah Li letters KA, KHA, GA and vowel/tone signs; no real sentences.
KA, KHA, GA = "ꤊ", "ꤋ", "ꤌ"
VOWEL_UE = "ꤦ"
TONE_CALYA = "꤫"
SIGN_SHYA = "꤯"


def test_edit_distance_of_identical_sequences_is_zero():
    assert edit_distance("abc", "abc") == 0


def test_edit_distance_counts_substitution_insertion_deletion():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3


def test_edit_distance_works_on_word_lists():
    assert edit_distance(["a", "b", "c"], ["a", "x", "c", "d"]) == 2


def test_cer_counts_kayah_li_code_points():
    reference = KA + VOWEL_UE + TONE_CALYA + KHA
    hypothesis = KA + VOWEL_UE + KHA
    assert character_error_rate(reference, hypothesis) == pytest.approx(1 / 4)


def test_cer_normalises_to_nfc_before_counting():
    composed = "é"
    decomposed = "é"
    assert unicodedata.normalize("NFC", decomposed) == composed
    assert character_error_rate(composed, decomposed) == 0.0


def test_wer_counts_words():
    assert word_error_rate(f"{KA} {KHA} {GA}", f"{KA} {GA}") == pytest.approx(1 / 3)


def test_normalise_strips_kayah_li_punctuation_but_keeps_tone_marks():
    text = f"{KA}{TONE_CALYA}{SIGN_SHYA}  {KHA}."
    assert normalise(text, strip_punctuation=True) == f"{KA}{TONE_CALYA} {KHA}"


def test_normalise_keeps_punctuation_when_asked():
    assert normalise(f"{KA}{SIGN_SHYA}", strip_punctuation=False) == f"{KA}{SIGN_SHYA}"


def test_normalise_collapses_whitespace():
    assert normalise("  a \t b\n", strip_punctuation=False) == "a b"


def test_cer_of_empty_reference_is_rejected():
    with pytest.raises(ValueError):
        character_error_rate("", "a")


def test_score_pairs_reports_per_clip_and_pooled_rates():
    pairs = [("one", "ab", "ab"), ("two", "abcd", "abxd")]
    result = score_pairs(pairs, strip_punctuation=True)
    assert result.clips[0] == ClipScore("one", 0, 2, 0, 1)
    assert result.clips[1].character_edits == 1
    assert result.character_error_rate == pytest.approx(1 / 6)
    assert result.word_error_rate == pytest.approx(1 / 2)
