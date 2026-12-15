"""Fine-tuning an Omnilingual CTC model on a training split with a plain PyTorch loop.

Training needs the train extra, `uv sync --extra train`. The checks on a training split run without it.
"""

import importlib
import json
import os
import random
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rlp_asr.audio import (TARGET_SAMPLE_RATE, ClipTooLongError, check_clip_length, duration_seconds,
                           load_audio)
from rlp_asr.scoring import normalise
from rlp_asr.split import digest_rows

VOCABULARY_FILE = "vocab.json"
SEED = 0


@dataclass(frozen=True)
class Settings:
    steps: int
    learning_rate: float
    batch_seconds: float
    accumulate: int
    device: str


@dataclass(frozen=True)
class Clip:
    samples: np.ndarray
    labels: list[int]


@dataclass(frozen=True)
class TrainingResult:
    device: str
    losses: list[float]
    seconds: float


def import_train_extra(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        raise ValueError(f"fine-tune needs {name}; install the train extra with `uv sync --extra train`") from None


def base_vocabulary(base: str) -> tuple[dict[str, int], str | None]:
    """A base model's vocabulary, and for a Hub model the commit it resolved to, which pins every later download."""
    directory = Path(base)
    if directory.is_dir():
        return json.loads((directory / VOCABULARY_FILE).read_text(encoding="utf-8")), None
    hub = import_train_extra("huggingface_hub")
    revision = hub.model_info(base).sha
    path = hub.hf_hub_download(base, VOCABULARY_FILE, revision=revision)
    return json.loads(Path(path).read_text(encoding="utf-8")), revision


def encode_texts(rows: list[dict], vocabulary: dict[str, int]) -> list[list[int]]:
    """Each row's text as one token per character, as the Omnilingual tokenizer splits it.

    Refuses any character the base cannot emit, as fine-tuning cannot add one to the vocabulary.
    """
    texts = [normalise(row["text"], strip_punctuation=False) for row in rows]
    unknown = sorted({character for text in texts for character in text if character not in vocabulary})
    if unknown:
        clips = sum(1 for text in texts if any(character in unknown for character in text))
        code_points = ", ".join(f"U+{ord(character):04X}" for character in unknown)
        raise ValueError(f"{clips} clip(s) use characters outside the base vocabulary: {code_points}")
    return [[vocabulary[character] for character in text] for text in texts]


def load_samples(dataset: Path, rows: list[dict]) -> list[np.ndarray]:
    """Every clip's audio; refuses, naming them, clips too long for the model."""
    samples, too_long = [], []
    for row in rows:
        clip = load_audio(dataset / row["file_name"])
        try:
            check_clip_length(clip)
        except ClipTooLongError as error:
            too_long.append(f"{row['file_name']} ({error})")
        samples.append(clip)
    if too_long:
        raise ValueError(f"{len(too_long)} clip(s) too long to train on: {'; '.join(too_long)}")
    return samples


def length_batches(durations: list[float], batch_seconds: float) -> list[list[int]]:
    """Clip indices grouped by similar length so little padding is trained on.

    Each batch's padded audio stays within `batch_seconds`; a clip longer than that is a batch on its own.
    """
    batches, current = [], []
    for index in sorted(range(len(durations)), key=durations.__getitem__):
        if current and durations[index] * (len(current) + 1) > batch_seconds:
            batches.append(current)
            current = []
        current.append(index)
    if current:
        batches.append(current)
    return batches


def epochs(batches: list[list[int]], seed: int) -> Iterator[list[int]]:
    """Every batch once per epoch, in a seeded order that changes from epoch to epoch."""
    generator = random.Random(seed)
    while True:
        order = list(batches)
        generator.shuffle(order)
        yield from order


def choose_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(base: str, revision: str | None, clips: list[Clip], out: Path, settings: Settings) -> TrainingResult:
    """Fine-tune every weight of the base with AdamW, and save the checkpoint into `out`."""
    torch = import_train_extra("torch")
    transformers = import_train_extra("transformers")

    device = choose_device(torch, settings.device)
    torch.manual_seed(SEED)
    model = transformers.OmniASRForCTC.from_pretrained(base, revision=revision).to(device)
    # Zero the loss of a clip whose text needs more frames than its audio has, as its infinite loss would make every weight NaN.
    model.config.ctc_zero_infinity = True
    model.train()
    features = transformers.OmniASRFeatureExtractor()
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    batches = epochs(length_batches([duration_seconds(clip.samples) for clip in clips], settings.batch_seconds), SEED)

    losses = []
    start = time.perf_counter()
    for step in range(1, settings.steps + 1):
        step_loss = 0.0
        for _ in range(settings.accumulate):
            batch = [clips[index] for index in next(batches)]
            inputs = features([clip.samples for clip in batch], sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
            longest = max(len(clip.labels) for clip in batch)
            labels = torch.tensor([clip.labels + [-100] * (longest - len(clip.labels)) for clip in batch])
            loss = model(input_values=inputs["input_values"].to(device), padding_mask=inputs["padding_mask"].to(device),
                         labels=labels.to(device)).loss / settings.accumulate
            loss.backward()
            step_loss += loss.item()
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        losses.append(step_loss)
        print(f"step {step}/{settings.steps}\tloss {step_loss:.4f}\t{time.perf_counter() - start:.1f} s")
    seconds = time.perf_counter() - start

    model.save_pretrained(out)
    return TrainingResult(device=device, losses=losses, seconds=seconds)


def fine_tune(train_split: Path, base: str, out: Path, settings: Settings) -> dict:
    """Check the training split against the base, train, and write `training.json` beside the checkpoint.

    Returns the training record, which names the base and the split's digest but no speaker, recording or text.
    """
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; fine-tune writes into a new directory")
    dataset = train_split.parent
    rows = [json.loads(line) for line in train_split.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{train_split} has no clips")
    vocabulary, revision = base_vocabulary(base)
    labels = encode_texts(rows, vocabulary)
    clips = [Clip(samples, clip_labels) for samples, clip_labels in zip(load_samples(dataset, rows), labels)]
    digest = digest_rows(dataset, rows)

    out.mkdir(parents=True, exist_ok=True)
    result = train(base, revision, clips, out, settings)
    (out / VOCABULARY_FILE).write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    record = {
        "base": Path(base).resolve().name if revision is None else base,
        "base_revision": revision,
        "train_split_sha256": digest,
        "clips": len(clips),
        "hours": sum(row["duration_s"] for row in rows) / 3600,
        **{key: value for key, value in asdict(settings).items() if key != "device"},
        "seed": SEED,
        "device": result.device,
        "seconds": result.seconds,
        "seconds_per_step": result.seconds / settings.steps,
        "final_loss": result.losses[-1],
    }
    (out / "training.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
