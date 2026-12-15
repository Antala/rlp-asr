import pytest

from conftest import TINY_TOKENS, write_tiny_model
from rlp_asr.model_check import check_model, read_metadata


def test_reads_the_metadata_an_onnx_model_carries(tmp_path):
    model = write_tiny_model(tmp_path / "model") / "model.int8.onnx"
    assert read_metadata(model) == {"model_type": "omnilingual-asr", "version": "1", "sample_rate": "16000",
                                    "vocab_size": str(len(TINY_TOKENS))}


def varint(value: int) -> bytes:
    encoded = bytearray()
    while value >= 0x80:
        encoded.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*encoded, value])


def length_delimited(field: int, value: bytes) -> bytes:
    return varint(field << 3 | 2) + varint(len(value)) + value


def test_metadata_is_found_past_fields_of_every_wire_type(tmp_path):
    entry = length_delimited(1, b"vocab_size") + length_delimited(2, b"5")
    # 0x0E is no valid tag, so a fixed-width field skipped by the wrong width fails rather than passing by chance.
    filler = b"\x0e"
    model = tmp_path / "model.onnx"
    model.write_bytes(varint(90 << 3 | 0) + varint(300) + varint(91 << 3 | 1) + filler * 8 + varint(92 << 3 | 5) + filler * 4
                      + length_delimited(7, bytes(200)) + length_delimited(14, entry))
    assert read_metadata(model) == {"vocab_size": "5"}


def test_metadata_of_a_file_that_is_not_onnx_is_refused(tmp_path):
    model = tmp_path / "model.int8.onnx"
    model.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="not an ONNX model"):
        read_metadata(model)


def test_metadata_of_a_truncated_model_is_refused(tmp_path):
    model = write_tiny_model(tmp_path / "model") / "model.int8.onnx"
    model.write_bytes(model.read_bytes()[:-10])
    with pytest.raises(ValueError, match="not an ONNX model"):
        read_metadata(model)


def test_metadata_of_a_model_cut_inside_its_graph_is_refused(tmp_path):
    model = write_tiny_model(tmp_path / "model") / "model.int8.onnx"
    model.write_bytes(model.read_bytes()[:200])
    with pytest.raises(ValueError, match="not an ONNX model"):
        read_metadata(model)


def test_a_sound_model_decodes_its_dominant_token(tmp_path):
    check = check_model(write_tiny_model(tmp_path / "model", dominant=4))
    assert check.vocab_size == len(TINY_TOKENS)
    assert check.transcript == TINY_TOKENS[4]


def test_a_model_directory_without_tokens_is_refused(tmp_path):
    directory = write_tiny_model(tmp_path / "model")
    (directory / "tokens.txt").unlink()
    with pytest.raises(FileNotFoundError, match="tokens.txt"):
        check_model(directory)


def test_a_vocabulary_size_unlike_the_token_count_is_refused(tmp_path):
    directory = write_tiny_model(tmp_path / "model", vocab_size=len(TINY_TOKENS) + 1)
    with pytest.raises(ValueError, match=f"vocab_size {len(TINY_TOKENS) + 1}.*{len(TINY_TOKENS)} tokens"):
        check_model(directory)


def test_a_model_without_a_vocabulary_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no vocab_size"):
        check_model(write_tiny_model(tmp_path / "model", vocab_size=None))


def test_a_model_that_does_not_load_is_refused(tmp_path):
    directory = write_tiny_model(tmp_path / "model")
    model = directory / "model.int8.onnx"
    # Keep the metadata readable but break the graph, so the failure is sherpa's.
    model.write_bytes(model.read_bytes().replace(b"Conv", b"Cxnv"))
    with pytest.raises(ValueError, match="does not load"):
        check_model(directory)
