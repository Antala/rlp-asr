"""Model registry and download into a local cache."""

import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CACHE = Path.home() / ".cache" / "rlp-asr" / "models"
# Applies to each socket operation, not the whole download.
DOWNLOAD_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ModelSpec:
    url: str
    directory: str
    model_file: str
    tokens_file: str


_OMNILINGUAL_300M = "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12"

MODELS: dict[str, ModelSpec] = {
    "omnilingual-300m-int8": ModelSpec(
        url=f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{_OMNILINGUAL_300M}.tar.bz2",
        directory=_OMNILINGUAL_300M,
        model_file="model.int8.onnx",
        tokens_file="tokens.txt",
    ),
}


def model_files(spec: ModelSpec, cache: Path) -> tuple[Path, Path]:
    """Paths of the model and tokens files; raises if they have not been fetched."""
    model = cache / spec.directory / spec.model_file
    tokens = cache / spec.directory / spec.tokens_file
    if not (model.is_file() and tokens.is_file()):
        raise FileNotFoundError(f"{model.parent} is incomplete; run `rlp-asr fetch-model` first")
    return model, tokens


def fetch_model(spec: ModelSpec, cache: Path = DEFAULT_CACHE) -> tuple[Path, Path]:
    """Download and unpack the model unless it is already in the cache."""
    try:
        return model_files(spec, cache)
    except FileNotFoundError:
        pass

    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as staging:
        archive = Path(staging) / "model.tar.bz2"
        print(f"Downloading {spec.url}", file=sys.stderr)
        with urllib.request.urlopen(spec.url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, archive.open("wb") as file:
            shutil.copyfileobj(response, file, length=1 << 20)
        with tarfile.open(archive) as tar:
            tar.extractall(staging, filter="data")
        # Move into place only once unpacked, so an interrupted fetch leaves no partial model.
        shutil.rmtree(cache / spec.directory, ignore_errors=True)
        (Path(staging) / spec.directory).rename(cache / spec.directory)
    return model_files(spec, cache)


def model_directory_files(directory: Path) -> tuple[Path, Path]:
    """Paths of a local model directory's `model.int8.onnx` and `tokens.txt`; raises naming any that is missing."""
    model = directory / "model.int8.onnx"
    tokens = directory / "tokens.txt"
    missing = [path.name for path in (model, tokens) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{directory} has no {' or '.join(missing)}")
    return model, tokens
