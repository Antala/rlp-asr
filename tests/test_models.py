import io
import tarfile
import urllib.request
from pathlib import Path

import pytest

from rlp_asr.models import MODELS, ModelSpec, fetch_model, model_directory_files, model_files


def make_archive(path: Path, directory: str) -> None:
    with tarfile.open(path, "w:bz2") as archive:
        for name, content in [("model.int8.onnx", b"onnx"), ("tokens.txt", b"a 0\n")]:
            info = tarfile.TarInfo(f"{directory}/{name}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


@pytest.fixture
def spec(tmp_path: Path) -> ModelSpec:
    archive = tmp_path / "model.tar.bz2"
    make_archive(archive, "fake-model")
    return ModelSpec(url=archive.as_uri(), directory="fake-model", model_file="model.int8.onnx", tokens_file="tokens.txt")


def test_omnilingual_is_registered_from_sherpa_onnx_releases():
    spec = MODELS["omnilingual-300m-int8"]
    assert spec.url.startswith("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/")
    assert spec.url.endswith(f"{spec.directory}.tar.bz2")


def test_fetch_unpacks_into_cache(spec, tmp_path):
    cache = tmp_path / "cache"
    model, tokens = fetch_model(spec, cache)
    assert model.read_bytes() == b"onnx"
    assert tokens == cache / "fake-model" / "tokens.txt"
    assert not list(cache.glob("*.tar.bz2"))


def test_fetch_skips_download_when_present(spec, tmp_path):
    cache = tmp_path / "cache"
    fetch_model(spec, cache)
    unreachable = ModelSpec(url="file:///nonexistent.tar.bz2", directory=spec.directory, model_file=spec.model_file, tokens_file=spec.tokens_file)
    model, _ = fetch_model(unreachable, cache)
    assert model.exists()


def test_model_files_reports_missing_model(spec, tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch-model"):
        model_files(spec, tmp_path)


def test_fetch_sets_a_network_timeout(spec, tmp_path, monkeypatch):
    real_urlopen = urllib.request.urlopen
    timeouts = []

    def urlopen(url, *arguments, **options):
        timeouts.append(options.get("timeout"))
        return real_urlopen(url, *arguments, **options)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    fetch_model(spec, tmp_path / "cache")
    assert timeouts and timeouts[0] is not None


def test_model_directory_files_are_the_int8_model_and_tokens(tmp_path):
    (tmp_path / "model.int8.onnx").write_bytes(b"onnx")
    (tmp_path / "tokens.txt").write_text("a 0\n")
    assert model_directory_files(tmp_path) == (tmp_path / "model.int8.onnx", tmp_path / "tokens.txt")


def test_model_directory_files_name_what_is_missing(tmp_path):
    (tmp_path / "tokens.txt").write_text("a 0\n")
    with pytest.raises(FileNotFoundError, match="model.int8.onnx"):
        model_directory_files(tmp_path)
