"""Checking that a local sherpa-onnx Omnilingual CTC model directory is complete, consistent and decodes."""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from rlp_asr.audio import TARGET_SAMPLE_RATE
from rlp_asr.models import model_directory_files
from rlp_asr.transcribe import SherpaOnnxRecogniser

# Field numbers from onnx.proto: ModelProto.metadata_props, and StringStringEntryProto's key and value.
_METADATA_PROPS = 14
_KEY, _VALUE = 1, 2


@dataclass(frozen=True)
class ModelCheck:
    vocab_size: int
    transcript: str


def _read_varint(file: BinaryIO) -> int:
    value = 0
    for shift in range(0, 64, 7):
        byte = file.read(1)
        if not byte:
            raise EOFError
        value |= (byte[0] & 0x7F) << shift
        if byte[0] < 0x80:
            return value
    raise ValueError("varint longer than 64 bits")


def _fields(file: BinaryIO, size: int, wanted: int) -> list[bytes]:
    """The length-delimited values of field `wanted` in a protobuf message, seeking past every other field."""
    values = []
    while file.tell() < size:
        field, wire_type = divmod(_read_varint(file), 8)
        match wire_type:
            case 0:
                _read_varint(file)
            case 1:
                file.seek(8, io.SEEK_CUR)
            case 5:
                file.seek(4, io.SEEK_CUR)
            case 2:
                length = _read_varint(file)
                if field != wanted:
                    file.seek(length, io.SEEK_CUR)
                    continue
                value = file.read(length)
                if len(value) != length:
                    raise EOFError
                values.append(value)
            case _:
                raise ValueError(f"wire type {wire_type}")
    if file.tell() != size:
        raise EOFError
    return values


def read_metadata(model: Path) -> dict[str, str]:
    """The key-value metadata of an ONNX model, read without loading its graph."""
    try:
        with model.open("rb") as file:
            entries = _fields(file, model.stat().st_size, _METADATA_PROPS)
        metadata = {}
        for entry in entries:
            keys = _fields(io.BytesIO(entry), len(entry), _KEY)
            values = _fields(io.BytesIO(entry), len(entry), _VALUE)
            metadata[b"".join(keys).decode()] = b"".join(values).decode()
        return metadata
    except (EOFError, ValueError) as error:
        raise ValueError(f"{model} is not an ONNX model ({error or 'truncated'})") from None


def check_model(directory: Path, threads: int = 1) -> ModelCheck:
    """Check that the model's vocab_size matches tokens.txt and that it decodes a generated 1 s tone."""
    model, tokens = model_directory_files(directory)
    metadata = read_metadata(model)
    if "vocab_size" not in metadata:
        raise ValueError(f"{model} has no vocab_size in its metadata")
    vocab_size = int(metadata["vocab_size"])
    # Split on newlines only: str.splitlines would also split tokens holding other Unicode line breaks.
    token_count = len(tokens.read_text(encoding="utf-8").rstrip("\n").split("\n"))
    if vocab_size != token_count:
        raise ValueError(f"{model} has vocab_size {vocab_size} but {tokens} has {token_count} tokens")

    try:
        recogniser = SherpaOnnxRecogniser(model, tokens, threads)
    except RuntimeError as error:
        raise ValueError(f"{model} does not load: {error}") from None
    time = np.arange(TARGET_SAMPLE_RATE) / TARGET_SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    return ModelCheck(vocab_size=vocab_size, transcript=recogniser.transcribe(tone))
