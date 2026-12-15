"""Fine-tuning an Omnilingual CTC model on a training split with a plain PyTorch loop.

Training needs the train extra, `uv sync --extra train`. The checks on a training split run without it.
"""

import importlib
import json
import os
import random
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rlp_asr.audio import (TARGET_SAMPLE_RATE, ClipTooLongError, check_clip_length, duration_seconds,
                           load_audio)
from rlp_asr.scoring import ScoreResult, normalise, score_pairs
from rlp_asr.split import digest_rows

VOCABULARY_FILE = "vocab.json"
TRAINING_FILE = "training.json"
SPEAKERS_FILE = "speakers.txt"
TENSORBOARD_DIRECTORY = "tensorboard"
SEED = 0
# The convolutional front end needs 400 samples, 25 ms, to produce a single frame.
MIN_CLIP_SAMPLES = 400
# The most a default run takes, so the rest of the computer stays usable.
DEFAULT_MAX_MEMORY_GB = 32.0
# Train with every dropout and layerdrop off: the Hugging Face config's hidden dropout of 0.1, which upstream's own
# fine-tuning sets to 0, more than doubled the stock model's loss on FLEURS Burmese (docs/training-guide.md).
DROPOUT = 0.0
# The Omnilingual vocabulary's blank, padding, end and unknown tokens, none of which is text.
SPECIAL_TOKENS = frozenset({"<s>", "<pad>", "</s>", "<unk>"})


@dataclass(frozen=True)
class Settings:
    steps: int
    learning_rate: float
    batch_seconds: float
    accumulate: int
    device: str
    max_memory_gb: float | None = None
    eval_every: int | None = None
    warmup_fraction: float = 0.1
    freeze_feature_encoder: bool = True


@dataclass(frozen=True)
class Clip:
    samples: np.ndarray
    labels: list[int]


@dataclass(frozen=True)
class HeldOut:
    """Clips scored during training, with their reference texts and the vocabulary to decode with."""
    samples: list[np.ndarray]
    texts: list[str]
    vocabulary: dict[str, int]


@dataclass(frozen=True)
class TrainingResult:
    device: str
    losses: list[float]
    seconds: float
    max_memory_gb: float | None
    held_out: ScoreResult | None = None


class MemoryLimitError(ValueError):
    def __init__(self, limit_gb: float, device: str, batch_seconds: float):
        super().__init__(f"training needed more than the {limit_gb:g} GB that --max-memory-gb allows on {device}; "
                         f"try a smaller --batch-seconds than {batch_seconds:g}")


def memory_limit_gb(requested: float | None, device_bytes: float) -> float:
    """The memory training may use, in GB: the request, or half the device's memory up to the default."""
    device_gb = device_bytes / 1e9
    if requested is None:
        return min(DEFAULT_MAX_MEMORY_GB, round(device_gb / 2, 1))
    if requested > device_gb:
        raise ValueError(f"--max-memory-gb {requested:g} is more than the {device_gb:.1f} GB the device can use")
    return requested


def memory_fraction(limit_gb: float, device_bytes: float) -> float:
    return limit_gb * 1e9 / device_bytes


def is_out_of_memory(error: BaseException) -> bool:
    return "out of memory" in str(error)


def limit_memory(torch, device: str, requested: float | None) -> float | None:
    """Cap the memory training may use on MPS or CUDA, returning the cap in GB; a CPU has no cap to set."""
    if device == "mps":
        # PyTorch takes the MPS fraction of Metal's recommended working set, not of physical memory.
        device_bytes = torch.mps.recommended_max_memory()
        limit = memory_limit_gb(requested, device_bytes)
        torch.mps.set_per_process_memory_fraction(memory_fraction(limit, device_bytes))
        return limit
    if device.startswith("cuda"):
        device_bytes = torch.cuda.get_device_properties(device).total_memory
        limit = memory_limit_gb(requested, device_bytes)
        torch.cuda.set_per_process_memory_fraction(memory_fraction(limit, device_bytes), device)
        return limit
    return None


def import_train_extra(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        raise ValueError(f"fine-tune needs {name}; install the train extra with `uv sync --extra train`") from None


def looks_local(base: str) -> bool:
    """Whether a base names a local path rather than a Hub `namespace/name`, including a mistyped one."""
    return (base.startswith((".", "/", "~")) or "\\" in base or base.count("/") > 1 or Path(base).exists()
            or Path(base.split("/")[0]).is_dir())


def base_vocabulary(base: str) -> tuple[dict[str, int], str | None]:
    """A base model's vocabulary, and for a Hub model the commit it resolved to, which pins every later download."""
    directory = Path(base)
    if looks_local(base):
        if not directory.is_dir():
            raise ValueError(f"--base {base} is not a directory; a local base is a checkpoint directory")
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
    """Every clip's audio; refuses, naming them, clips too long or too short for the model."""
    samples, refused = [], []
    for row in rows:
        clip = load_audio(dataset / row["file_name"])
        try:
            check_clip_length(clip)
        except ClipTooLongError as error:
            refused.append(f"{row['file_name']} ({error})")
        if len(clip) < MIN_CLIP_SAMPLES:
            refused.append(f"{row['file_name']} ({duration_seconds(clip):.3f} s; the model needs at least "
                           f"{MIN_CLIP_SAMPLES / TARGET_SAMPLE_RATE} s)")
        samples.append(clip)
    if refused:
        raise ValueError(f"{len(refused)} clip(s) the model cannot train on: {'; '.join(refused)}")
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


def padded_labels(labels: list[list[int]]) -> list[list[int]]:
    """Labels of one batch padded to equal length with -100, which the CTC loss ignores."""
    longest = max(len(clip_labels) for clip_labels in labels)
    return [clip_labels + [-100] * (longest - len(clip_labels)) for clip_labels in labels]


def ctc_text(ids: list[int], tokens: dict[int, str]) -> str:
    """Greedy CTC output as text: repeated tokens collapse to one, then blank and the other special tokens drop."""
    collapsed = [token for position, token in enumerate(ids) if position == 0 or token != ids[position - 1]]
    return "".join(tokens[token] for token in collapsed if tokens[token] not in SPECIAL_TOKENS)


def learning_rate(step: int, steps: int, peak: float, warmup_fraction: float) -> float:
    """The learning rate of 1-based `step`: a linear rise to `peak` over the warm-up, then a linear fall towards zero."""
    warmup_steps = round(warmup_fraction * steps)
    if step <= warmup_steps:
        return peak * step / warmup_steps
    return peak * (steps - step + 1) / (steps - warmup_steps)


def choose_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(base: str, revision: str | None, clips: list[Clip], out: Path, settings: Settings,
          held_out: HeldOut | None = None) -> TrainingResult:
    """Fine-tune the base with AdamW, and save the checkpoint into `out`.

    Logs each step, and the held-out scores every `settings.eval_every` steps, to TensorBoard in `out/tensorboard`.
    """
    torch = import_train_extra("torch")
    transformers = import_train_extra("transformers")
    tensorboard = import_train_extra("torch.utils.tensorboard")

    device = choose_device(torch, settings.device)
    limit = limit_memory(torch, device, settings.max_memory_gb)
    writer = tensorboard.SummaryWriter(out / TENSORBOARD_DIRECTORY)
    try:
        losses, seconds, score = train_on_device(torch, transformers, writer, base, revision, clips, out, settings,
                                                 device, held_out)
    except RuntimeError as error:
        if limit is None or not is_out_of_memory(error):
            raise
        raise MemoryLimitError(limit, device, settings.batch_seconds) from None
    finally:
        writer.close()
    return TrainingResult(device=device, losses=losses, seconds=seconds, max_memory_gb=limit, held_out=score)


def train_on_device(torch, transformers, writer, base: str, revision: str | None, clips: list[Clip], out: Path,
                    settings: Settings, device: str,
                    held_out: HeldOut | None) -> tuple[list[float], float, ScoreResult | None]:
    """Train on the chosen device and save the checkpoint.

    Returns each step's loss, the seconds taken, and the last held-out score, if any.
    """
    torch.manual_seed(SEED)
    config = transformers.OmniASRCTCConfig.from_pretrained(base, revision=revision)
    audio = config.audio_config
    audio.hidden_dropout = audio.activation_dropout = audio.attention_dropout = audio.layerdrop = DROPOUT
    model = transformers.OmniASRForCTC.from_pretrained(base, revision=revision, config=config).to(device)
    if settings.freeze_feature_encoder:
        model.model.audio_tower.subsampling.conv_layers.requires_grad_(False)
    # Zero the loss of a clip whose text needs more frames than its audio has, as its infinite loss would make every weight NaN.
    model.config.ctc_zero_infinity = True
    model.train()
    features = transformers.OmniASRFeatureExtractor()
    optimiser = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad])
    batches = epochs(length_batches([duration_seconds(clip.samples) for clip in clips], settings.batch_seconds), SEED)

    score = None
    if held_out is not None:
        score = evaluate_and_log(torch, model, features, writer, held_out, settings.batch_seconds, device, step=0)
    losses = []
    start = time.perf_counter()
    for step in range(1, settings.steps + 1):
        step_start = time.perf_counter()
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, settings.steps, settings.learning_rate, settings.warmup_fraction)
        step_loss = train_step(torch, model, features, optimiser, clips, batches, device, settings.accumulate)
        log_memory(torch, writer, device, step)
        if device == "mps":
            # Free the blocks cached for this batch's shapes: MPS reuses few of them for the next batch's, so the
            # cache otherwise grows by gigabytes a step until it exhausts memory.
            torch.mps.empty_cache()
        log_step(writer, step, step_loss, optimiser.param_groups[0]["lr"], time.perf_counter() - step_start)
        losses.append(step_loss)
        print(f"step {step}/{settings.steps}\tloss {step_loss:.4f}\t{time.perf_counter() - start:.1f} s")
        if held_out is not None and (step % settings.eval_every == 0 or step == settings.steps):
            score = evaluate_and_log(torch, model, features, writer, held_out, settings.batch_seconds, device, step)
    seconds = time.perf_counter() - start

    model.save_pretrained(out)
    return losses, seconds, score


def log_step(writer, step: int, loss: float, learning_rate: float, seconds: float) -> None:
    writer.add_scalar("train/loss", loss, step)
    writer.add_scalar("train/learning_rate", learning_rate, step)
    writer.add_scalar("train/seconds_per_step", seconds, step)


def log_memory(torch, writer, device: str, step: int) -> None:
    """Log the memory a step left allocated and the memory the driver holds, on MPS or CUDA."""
    if device == "mps":
        writer.add_scalar("memory/allocated_gb", torch.mps.current_allocated_memory() / 1e9, step)
        writer.add_scalar("memory/driver_gb", torch.mps.driver_allocated_memory() / 1e9, step)
    elif device.startswith("cuda"):
        writer.add_scalar("memory/allocated_gb", torch.cuda.memory_allocated(device) / 1e9, step)
        writer.add_scalar("memory/driver_gb", torch.cuda.memory_reserved(device) / 1e9, step)


def evaluate_and_log(torch, model, features, writer, held_out: HeldOut, batch_seconds: float, device: str,
                     step: int) -> ScoreResult:
    """Score the held-out clips, log their CER and WER at `step`, and print them."""
    start = time.perf_counter()
    score = evaluate(torch, model, features, held_out, batch_seconds, device)
    writer.add_scalar("held_out/character_error_rate", score.character_error_rate, step)
    writer.add_scalar("held_out/word_error_rate", score.word_error_rate, step)
    writer.flush()
    print(f"held out at step {step}\tCER {score.character_error_rate:.2%}\tWER {score.word_error_rate:.2%}\t"
          f"{time.perf_counter() - start:.1f} s")
    return score


def evaluate(torch, model, features, held_out: HeldOut, batch_seconds: float, device: str) -> ScoreResult:
    """Transcribe the held-out clips greedily in eval mode and score them as `compare` does; leaves the model training."""
    tokens = {index: token for token, index in held_out.vocabulary.items()}
    hypotheses = [""] * len(held_out.samples)
    model.eval()
    for batch in length_batches([duration_seconds(samples) for samples in held_out.samples], batch_seconds):
        inputs = features([held_out.samples[index] for index in batch], sampling_rate=TARGET_SAMPLE_RATE,
                          return_tensors="pt")
        ids = model.generate(input_values=inputs["input_values"].to(device),
                             padding_mask=inputs["padding_mask"].to(device))
        for index, clip_ids in zip(batch, ids.tolist()):
            hypotheses[index] = ctc_text(clip_ids, tokens)
    model.train()
    if device == "mps":
        torch.mps.empty_cache()
    return score_pairs((str(index), text, hypothesis)
                       for index, (text, hypothesis) in enumerate(zip(held_out.texts, hypotheses)))


def train_step(torch, model, features, optimiser, clips: list[Clip], batches: Iterator[list[int]], device: str,
               accumulate: int) -> float:
    """One optimiser step over `accumulate` batches, returning its loss."""
    step_loss = 0.0
    for _ in range(accumulate):
        batch = [clips[index] for index in next(batches)]
        inputs = features([clip.samples for clip in batch], sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
        labels = torch.tensor(padded_labels([clip.labels for clip in batch]))
        loss = model(input_values=inputs["input_values"].to(device), padding_mask=inputs["padding_mask"].to(device),
                     labels=labels.to(device)).loss / accumulate
        loss.backward()
        step_loss += loss.item()
    optimiser.step()
    optimiser.zero_grad(set_to_none=True)
    return step_loss


def base_training(base: str) -> list[str]:
    """The training split digests behind a base, newest first; empty for a base that no run here produced."""
    record_path = Path(base) / TRAINING_FILE
    if not record_path.is_file():
        return []
    record = json.loads(record_path.read_text(encoding="utf-8"))
    return [record["train_split_sha256"], *record["base_training"]]


def read_speakers(path: Path) -> set[str]:
    return set(path.read_text(encoding="utf-8").splitlines())


def split_speakers(rows: list[dict]) -> set[str]:
    """The speaker of every clip; a clip without one is refused, as the model could not be traced to it."""
    missing = [row["file_name"] for row in rows if not isinstance(row.get("speaker"), str) or not row["speaker"]]
    if missing:
        raise ValueError(f"{len(missing)} clip(s) have no speaker: {', '.join(missing)}")
    return {row["speaker"] for row in rows}


def base_speakers(base: str) -> set[str]:
    """The speakers behind a base; empty for a base that no run here produced."""
    directory = Path(base)
    if not (directory / TRAINING_FILE).is_file():
        return set()
    if not (directory / SPEAKERS_FILE).is_file():
        raise ValueError(f"--base {base} has a {TRAINING_FILE} but no {SPEAKERS_FILE}, so a model built on it could not "
                         "be traced to its speakers")
    return read_speakers(directory / SPEAKERS_FILE)


def read_held_out(test_split: Path, vocabulary: dict[str, int]) -> tuple[HeldOut, list[dict]]:
    """The held-out clips and their rows; refuses a clip the model cannot take or that has nothing to score."""
    rows = [json.loads(line) for line in test_split.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{test_split} has no clips")
    unscorable = [row["file_name"] for row in rows if not normalise(row["text"])]
    if unscorable:
        raise ValueError(f"{len(unscorable)} held-out clip(s) have nothing to score once punctuation is removed: "
                         f"{', '.join(unscorable)}")
    return HeldOut(load_samples(test_split.parent, rows), [row["text"] for row in rows], vocabulary), rows


def discard_run(out: Path, fresh: bool) -> None:
    """Remove everything a failed run wrote into `out`, which held nothing before it."""
    shutil.rmtree(out, ignore_errors=True)
    if not fresh:
        out.mkdir()


def fine_tune(train_split: Path, base: str, out: Path, settings: Settings, test_split: Path | None = None) -> dict:
    """Check the training split against the base, train, and write `training.json` and `speakers.txt` beside the checkpoint.

    `speakers.txt` lists the split's speakers and those behind a base run. With `test_split` and `settings.eval_every`,
    training scores the test split as it goes. Returns the training record, which names the base and the splits'
    digests but no speaker, recording or text. A run that fails writes nothing; one interrupted keeps what it wrote.
    """
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if (settings.eval_every is None) != (test_split is None):
        raise ValueError("--eval-every and --eval go together: give both to score a held-out split during training")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; fine-tune writes into a new directory")
    dataset = train_split.parent
    rows = [json.loads(line) for line in train_split.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{train_split} has no clips")
    vocabulary, revision = base_vocabulary(base)
    speakers = split_speakers(rows) | (base_speakers(base) if revision is None else set())
    labels = encode_texts(rows, vocabulary)
    clips = [Clip(samples, clip_labels) for samples, clip_labels in zip(load_samples(dataset, rows), labels)]
    digest = digest_rows(dataset, rows)
    lineage = base_training(base) if revision is None else []
    held_out, held_out_rows = read_held_out(test_split, vocabulary) if test_split is not None else (None, [])

    fresh = not out.exists()
    try:
        result = train(base, revision, clips, out, settings, held_out)
    except Exception:
        discard_run(out, fresh)
        raise
    out.mkdir(parents=True, exist_ok=True)
    (out / VOCABULARY_FILE).write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    record = {
        "base": Path(base).resolve().name if revision is None else base,
        "base_revision": revision,
        "train_split_sha256": digest,
        "clips": len(clips),
        "hours": sum(row["duration_s"] for row in rows) / 3600,
        **{key: value for key, value in asdict(settings).items()
           if key not in ("device", "max_memory_gb", "eval_every")},
        "dropout": DROPOUT,
        "seed": SEED,
        "device": result.device,
        "max_memory_gb": result.max_memory_gb,
        "seconds": result.seconds,
        "seconds_per_step": result.seconds / settings.steps,
        "final_loss": result.losses[-1],
        "base_training": lineage,
        "held_out": None if result.held_out is None else {
            "every": settings.eval_every,
            "test_split_sha256": digest_rows(test_split.parent, held_out_rows),
            "clips": len(held_out_rows),
            "character_error_rate": result.held_out.character_error_rate,
            "word_error_rate": result.held_out.word_error_rate,
        },
    }
    (out / TRAINING_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (out / SPEAKERS_FILE).write_text("".join(f"{speaker}\n" for speaker in sorted(speakers)), encoding="utf-8")
    return record
