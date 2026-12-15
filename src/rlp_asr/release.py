"""Writing a released model's pack entry and model card from an export and its comparison.

Nothing is uploaded: publishing the files and adding the entry to the app's pack are done by hand.
"""

import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rlp_asr.export import MODEL_FILE, TOKENS_FILE
from rlp_asr.fine_tune import SPEAKERS_FILE, TRAINING_FILE
from rlp_asr.models import MODELS
from rlp_asr.split import file_sha256

ENTRY_FILE = "asr-model.json"
CARD_FILE = "MODEL_CARD.md"
# The app installs a model into a directory named by its id.
PLAIN_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")


@dataclass(frozen=True)
class Release:
    id: str
    url: str
    licence: str
    languages: list[str]
    approved_by: str
    day: date


def size_megabytes(total_bytes: int) -> int:
    """The download size as the app's pack gives it: whole mebibytes, rounded up."""
    return math.ceil(total_bytes / 2**20)


def file_entry(path: Path) -> dict:
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def pack_entry(details: Release, files: list[dict]) -> dict:
    """The pack's `asr_models` entry, with exactly the keys the app reads."""
    return {"id": details.id, "languages": details.languages, "url": details.url.rstrip("/"), "files": files,
            "licence": details.licence, "size_mb": size_megabytes(sum(file["bytes"] for file in files))}


def check_details(details: Release, base: str) -> None:
    if not details.approved_by.strip():
        raise ValueError("--approved-by is blank; a release needs its approver")
    if not details.licence.strip():
        raise ValueError("--licence is blank; a release needs its licence")
    if not PLAIN_ID.fullmatch(details.id):
        raise ValueError(f"--id {details.id!r} must be lower-case letters, digits, '.', '_' or '-', starting with a "
                         "letter or digit, as the app installs a model into a directory of that name")
    if details.id == base or details.id in MODELS:
        raise ValueError(f"--id {details.id} is the base or stock model's id; the app installs by id, so every release "
                         "needs a new one")
    if not details.url.startswith("https://"):
        raise ValueError(f"--url {details.url} is not an https:// base URL")


def percent(rate: float) -> str:
    return f"{rate:.2%}"


NOT_RECORDED = "not recorded"


def schedule(training: dict) -> str:
    """The learning-rate schedule a run recorded; runs before the schedule existed recorded none."""
    if "warmup_fraction" not in training:
        return NOT_RECORDED
    if training["warmup_fraction"] == 0:
        return "no warm-up, linear decay to zero"
    return f"warm-up over {training['warmup_fraction']:.0%} of steps, then linear decay to zero"


def feature_encoder(training: dict) -> str:
    if "freeze_feature_encoder" not in training:
        return f"feature encoder {NOT_RECORDED}"
    return "feature encoder frozen" if training["freeze_feature_encoder"] else "feature encoder trained"


def model_card(entry: dict, training: dict, comparison: dict, details: Release) -> str:
    revision = training["base_revision"] or "a local checkpoint"
    lineage = "".join(f"- `{digest}`\n" for digest in training["base_training"]) or "- none\n"
    files = "".join(f"| `{file['name']}` | {file['bytes']} | `{file['sha256']}` |\n" for file in entry["files"])
    baseline = comparison["baseline"]
    candidate = comparison["candidate"]
    return f"""# {entry['id']}

Speech recognition for {', '.join(entry['languages'])}, fine-tuned from `{training['base']}` at revision `{revision}`.

- Approved for release by: {details.approved_by}
- Release date: {details.day.isoformat()}
- Licence: {entry['licence']}

## Files

| File | Bytes | SHA-256 |
|---|---|---|
{files}
## Training

- Training split SHA-256: `{training['train_split_sha256']}`
- {training['clips']} clips, {training['hours']:.2f} h
- {training['steps']} step(s), peak learning rate {training['learning_rate']}, {training['batch_seconds']} s of audio per batch, \
{training['accumulate']} batch(es) per step, seed {training['seed']}
- Schedule: {schedule(training)}; {feature_encoder(training)}; dropout {training.get('dropout', NOT_RECORDED)}

Training splits behind the base, newest first:

{lineage}
## Evaluation

Scored by `rlp-asr compare` on a held-out test split of {comparison['clips']} clips, punctuation removed.

- Test split SHA-256: `{comparison['test_split_sha256']}`
- Dataset SHA-256: `{comparison['dataset_sha256']}`

| Model | CER | WER |
|---|---|---|
| {baseline['model']} (baseline) | {percent(baseline['character_error_rate'])} | {percent(baseline['word_error_rate'])} |
| {entry['id']} | {percent(candidate['character_error_rate'])} | {percent(candidate['word_error_rate'])} |
"""


def release(export: Path, comparison: dict, out: Path, details: Release) -> dict:
    """Write `asr-model.json`, `MODEL_CARD.md` and copies of the export's `training.json` and `speakers.txt` into `out`.

    Returns the pack entry.
    """
    missing = [name for name in (MODEL_FILE, TOKENS_FILE, TRAINING_FILE, SPEAKERS_FILE) if not (export / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{export} is not an export: it has no {' or '.join(missing)}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; release writes into a new directory")
    training = json.loads((export / TRAINING_FILE).read_text(encoding="utf-8"))
    check_details(details, training["base"])
    files = [file_entry(export / MODEL_FILE), file_entry(export / TOKENS_FILE)]
    if comparison["candidate"].get("model_sha256") != files[0]["sha256"]:
        raise ValueError("the comparison's candidate is not this export's model; run compare with --candidate on this export")

    entry = pack_entry(details, files)
    out.mkdir(parents=True, exist_ok=True)
    (out / ENTRY_FILE).write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    (out / CARD_FILE).write_text(model_card(entry, training, comparison, details), encoding="utf-8")
    for name in (TRAINING_FILE, SPEAKERS_FILE):
        shutil.copyfile(export / name, out / name)
    return entry
