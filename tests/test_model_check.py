import pytest

from conftest import TINY_TOKENS, write_tiny_model
from rlp_asr.model_check import check_model


def test_a_sound_model_decodes_its_dominant_token(tmp_path):
    assert check_model(write_tiny_model(tmp_path / "model", dominant=4)) == TINY_TOKENS[4]


def test_a_model_directory_without_tokens_is_refused(tmp_path):
    directory = write_tiny_model(tmp_path / "model")
    (directory / "tokens.txt").unlink()
    with pytest.raises(FileNotFoundError, match="tokens.txt"):
        check_model(directory)


def test_a_model_that_does_not_load_is_refused(tmp_path):
    directory = write_tiny_model(tmp_path / "model")
    (directory / "model.int8.onnx").write_bytes(b"not a model")
    with pytest.raises(ValueError, match="does not load"):
        check_model(directory)
