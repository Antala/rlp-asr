"""Command line entry point: rlp-asr."""

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from rlp_asr.export import export
from rlp_asr.fine_tune import Settings, fine_tune
from rlp_asr.import_export import import_export
from rlp_asr.model_check import check_model
from rlp_asr.models import DEFAULT_CACHE, MODELS, fetch_model, model_directory_files, model_files
from rlp_asr.release import Release, release
from rlp_asr.scoring import ScoreResult, score_pairs
from rlp_asr.split import dataset_digest, digest_rows, file_sha256, split_dataset
from rlp_asr.trace import datasets_holding, models_trained_on
from rlp_asr.transcribe import (Recogniser, SherpaOnnxRecogniser, collect_audio_items, manifest_items,
                                transcribe_items)

MMS_MODEL = "mms-1b-all-kyu"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(rows: list[dict], destination: str) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if destination == "-":
        sys.stdout.write(text)
        return
    Path(destination).write_text(text, encoding="utf-8")


def run_fetch_model(arguments: argparse.Namespace) -> int:
    model, _ = fetch_model(MODELS[arguments.model], arguments.cache)
    print(f"{arguments.model}: {model.parent}")
    return 0


def create_recogniser(name: str, cache: Path, threads: int) -> Recogniser:
    if name == MMS_MODEL:
        from rlp_asr.mms import MmsRecogniser

        print("MMS weights are CC-BY-NC 4.0: internal evaluation only.", file=sys.stderr)
        return MmsRecogniser()
    model, tokens = model_files(MODELS[name], cache)
    return SherpaOnnxRecogniser(model, tokens, threads)


def load_recogniser(source: str, cache: Path, threads: int) -> Recogniser:
    """A registry model by name, or else a local model directory."""
    if source in MODELS or source == MMS_MODEL:
        return create_recogniser(source, cache, threads)
    return SherpaOnnxRecogniser(*model_directory_files(Path(source)), threads)


def model_label(source: str) -> str:
    """A registry model's name or a model directory's own name, never the path above it."""
    if source in MODELS or source == MMS_MODEL:
        return source
    return Path(source).resolve().name


def model_sha256(source: str) -> str | None:
    """A model directory's model.int8.onnx SHA-256, which ties a comparison to one export; None for a registry model."""
    if source in MODELS or source == MMS_MODEL:
        return None
    model, _ = model_directory_files(Path(source))
    return file_sha256(model)


def run_transcribe(arguments: argparse.Namespace) -> int:
    items = collect_audio_items(arguments.inputs)
    if not items:
        print("no audio found", file=sys.stderr)
        return 1
    if arguments.model_dir:
        recogniser = SherpaOnnxRecogniser(*model_directory_files(arguments.model_dir), arguments.threads)
    else:
        recogniser = create_recogniser(arguments.model, arguments.cache, arguments.threads)
    results, refused = transcribe_items(items, recogniser)
    write_jsonl(results, arguments.output)
    print(f"transcribed {len(results)}, refused {len(refused)}", file=sys.stderr)
    return 1 if refused else 0


def run_check_model(arguments: argparse.Namespace) -> int:
    transcript = check_model(arguments.directory, arguments.threads)
    print(f"decoded a generated 1 s tone: {transcript!r}")
    return 0


def reference_texts(rows: list[dict]) -> dict[str, str]:
    """Reference text by audio key; a key given twice is an error, as either text could be the right one."""
    keys = [row.get("audio") or row["file_name"] for row in rows]
    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate reference(s): {', '.join(duplicates)}")
    return {key: row["text"] for key, row in zip(keys, rows)}


def run_score(arguments: argparse.Namespace) -> int:
    hypotheses = {row["audio"]: row["hypothesis"] for row in read_jsonl(arguments.hypotheses)}
    references = reference_texts(read_jsonl(arguments.references))
    missing = sorted(set(references) - set(hypotheses))
    if missing:
        print(f"no hypothesis for {len(missing)} reference(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    result = score_pairs(
        ((audio, text, hypotheses[audio]) for audio, text in references.items()),
        strip_punctuation=not arguments.keep_punctuation,
    )
    for clip in result.clips:
        print(f"{clip.audio}\tCER {clip.character_error_rate:.2%}\tWER {clip.word_error_rate:.2%}")
    print(f"overall ({len(result.clips)} clips)\tCER {result.character_error_rate:.2%}\tWER {result.word_error_rate:.2%}")
    if arguments.output:
        summary = {
            "overall": {"character_error_rate": result.character_error_rate, "word_error_rate": result.word_error_rate},
            "clips": [
                {"audio": clip.audio, "character_error_rate": clip.character_error_rate, "word_error_rate": clip.word_error_rate,
                 "character_edits": clip.character_edits, "character_count": clip.character_count,
                 "word_edits": clip.word_edits, "word_count": clip.word_count}
                for clip in result.clips
            ],
        }
        arguments.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def score_model(test_split: Path, references: dict[str, str], recogniser: Recogniser) -> ScoreResult:
    """Transcribe every clip of the test split with one model and score it; a refused clip fails the comparison."""
    results, refused = transcribe_items(manifest_items(test_split), recogniser)
    if refused:
        raise ValueError(f"{len(refused)} clip(s) refused; a comparison needs every clip of the test split")
    hypotheses = {row["audio"]: row["hypothesis"] for row in results}
    return score_pairs((audio, text, hypotheses[audio]) for audio, text in references.items())


def run_compare(arguments: argparse.Namespace) -> int:
    test_split = arguments.test_split
    dataset = test_split.parent
    rows = read_jsonl(test_split)
    references = reference_texts(rows)
    test_split_digest = digest_rows(dataset, rows)
    full_digest = dataset_digest(dataset)

    scores = {}
    for role, source in (("baseline", arguments.baseline), ("candidate", arguments.candidate)):
        recogniser = load_recogniser(source, arguments.cache, arguments.threads)
        result = score_model(test_split, references, recogniser)
        scores[role] = {"model": model_label(source), "model_sha256": model_sha256(source),
                        "character_error_rate": result.character_error_rate,
                        "word_error_rate": result.word_error_rate}
    comparison = {
        "clips": len(references),
        "test_split_sha256": test_split_digest,
        "dataset_sha256": full_digest,
        **scores,
        "candidate_minus_baseline": {
            rate: scores["candidate"][rate] - scores["baseline"][rate] for rate in ("character_error_rate", "word_error_rate")
        },
    }
    arguments.output.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for role, score in scores.items():
        print(f"{role} {score['model']} ({len(references)} clips)\tCER {score['character_error_rate']:.2%}"
              f"\tWER {score['word_error_rate']:.2%}")
    return 0


def run_import_export(arguments: argparse.Namespace) -> int:
    report = import_export(arguments.export, arguments.out)
    if report.duplicate_speakers:
        print(f"warning: repeated speaker rows merged: {', '.join(report.duplicate_speakers)}", file=sys.stderr)
    print(f"kept {report.kept} recording(s)")
    for reason, count in sorted(report.excluded.items()):
        print(f"excluded {count}: {reason}")
    return 0


def run_split(arguments: argparse.Namespace) -> int:
    report = split_dataset(arguments.dataset, arguments.test_fraction)
    print(f"train: {report.train_clips} clip(s), {report.train_seconds / 3600:.2f} h")
    print(f"test: {report.test_clips} clip(s), {report.test_seconds / 3600:.2f} h")
    print(f"dataset sha256: {report.dataset_digest}")
    return 0


def run_fine_tune(arguments: argparse.Namespace) -> int:
    settings = Settings(steps=arguments.steps, learning_rate=arguments.lr, batch_seconds=arguments.batch_seconds,
                        accumulate=arguments.accumulate, device=arguments.device,
                        max_memory_gb=arguments.max_memory_gb, eval_every=arguments.eval_every,
                        warmup_fraction=arguments.warmup_fraction,
                        freeze_feature_encoder=arguments.freeze_feature_encoder)
    record = fine_tune(arguments.train_split, arguments.base, arguments.out, settings, arguments.eval)
    print(f"trained {record['steps']} step(s) on {record['device']} in {record['seconds']:.1f} s, "
          f"final loss {record['final_loss']:.4f}")
    return 0


def run_export(arguments: argparse.Namespace) -> int:
    tokens = export(arguments.run_directory, arguments.out)
    print(f"exported {tokens} tokens to {arguments.out}")
    transcript = check_model(arguments.out, arguments.threads)
    print(f"decoded a generated 1 s tone: {transcript!r}")
    return 0


def run_release(arguments: argparse.Namespace) -> int:
    details = Release(id=arguments.id, url=arguments.url, licence=arguments.licence, languages=arguments.languages,
                      approved_by=arguments.approved_by, day=date.today())
    comparison = json.loads(arguments.comparison.read_text(encoding="utf-8"))
    entry = release(arguments.export_directory, comparison, arguments.out, details)
    print(f"wrote the pack entry and model card for {entry['id']} ({entry['size_mb']} MB) to {arguments.out}")
    return 0


def run_trained_on(arguments: argparse.Namespace) -> int:
    models = models_trained_on(arguments.speaker, arguments.models)
    if arguments.datasets:
        datasets = datasets_holding(arguments.speaker, arguments.datasets)
        for dataset in datasets:
            print(f"dataset holding them: {dataset}")
        if not datasets:
            print("no dataset here holds this speaker")
    for model in models:
        print(f"model trained on them: {model}")
    if not models:
        print("no model here was trained on this speaker")
    return 0


def fraction(text: str) -> float:
    message = f"{text!r} is not a fraction between 0 and 1"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(message)
    return value


def warmup_fraction(text: str) -> float:
    message = f"{text!r} is not a fraction from 0 up to but not including 1"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError(message)
    return value


def gigabytes(text: str) -> float:
    message = f"{text!r} is not a positive number of GB"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not value > 0:
        raise argparse.ArgumentTypeError(message)
    return value


def count(text: str) -> int:
    message = f"{text!r} is not a whole number of 1 or more"
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if value < 1:
        raise argparse.ArgumentTypeError(message)
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rlp-asr", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch-model", help="download a model into the cache")
    fetch.add_argument("model", choices=sorted(MODELS))
    fetch.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    fetch.set_defaults(run=run_fetch_model)

    transcribe = commands.add_parser("transcribe", help="transcribe audio files, directories or a manifest.jsonl")
    transcribe.add_argument("inputs", nargs="+", type=Path)
    source = transcribe.add_mutually_exclusive_group()
    source.add_argument("--model", choices=[*sorted(MODELS), MMS_MODEL], default="omnilingual-300m-int8")
    source.add_argument("--model-dir", type=Path, help="a local directory holding model.int8.onnx and tokens.txt")
    transcribe.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    transcribe.add_argument("--threads", type=int, default=4)
    transcribe.add_argument("--output", "-o", default="-", help="JSONL of {audio, hypothesis}; - for stdout")
    transcribe.set_defaults(run=run_transcribe)

    checker = commands.add_parser("check-model", help="check that a local model directory loads and decodes")
    checker.add_argument("directory", type=Path, help="a directory holding model.int8.onnx and tokens.txt")
    checker.add_argument("--threads", type=int, default=4)
    checker.set_defaults(run=run_check_model)

    score = commands.add_parser("score", help="character and word error rates")
    score.add_argument("hypotheses", type=Path, help="JSONL of {audio, hypothesis}")
    score.add_argument("references", type=Path, help="JSONL of {audio or file_name, text}")
    score.add_argument("--keep-punctuation", action="store_true", help="score punctuation as characters")
    score.add_argument("--output", type=Path, help="write per-clip and overall scores as JSON")
    score.set_defaults(run=run_score)

    compare = commands.add_parser("compare", help="score a baseline and a candidate model on a held-out test split")
    compare.add_argument("test_split", type=Path, help="a test.jsonl that `split` wrote beside metadata.jsonl")
    model_help = "a registry model name or a local directory holding model.int8.onnx and tokens.txt"
    compare.add_argument("--baseline", required=True, help=model_help)
    compare.add_argument("--candidate", required=True, help=model_help)
    compare.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    compare.add_argument("--threads", type=int, default=4)
    compare.add_argument("--output", type=Path, required=True, help="where to write comparison.json")
    compare.set_defaults(run=run_compare)

    importer = commands.add_parser("import-export", help="convert an rlp-app export zip into a training dataset")
    importer.add_argument("export", type=Path)
    importer.add_argument("out", type=Path)
    importer.set_defaults(run=run_import_export)

    split = commands.add_parser("split", help="split a dataset by speaker into train.jsonl and a held-out test.jsonl")
    split.add_argument("dataset", type=Path, help="a directory holding metadata.jsonl")
    split.add_argument("--test-fraction", type=fraction, default=0.2, help="share of speakers held out for testing")
    split.set_defaults(run=run_split)

    tuner = commands.add_parser("fine-tune", help="fine-tune an Omnilingual CTC model on a training split (train extra)")
    tuner.add_argument("train_split", type=Path, help="a train.jsonl that `split` wrote beside metadata.jsonl")
    tuner.add_argument("--base", required=True, help="a Hugging Face model id, such as hf-audio/omniasr-ctc-300m-v2, or a "
                                                     "local checkpoint directory")
    tuner.add_argument("--out", type=Path, required=True, help="a new or empty directory for the checkpoint and training.json")
    tuner.add_argument("--steps", type=count, required=True, help="optimiser steps")
    tuner.add_argument("--lr", type=float, default=1e-6, help="peak AdamW learning rate")
    tuner.add_argument("--warmup-fraction", type=warmup_fraction, default=0.1,
                       help="share of steps over which the learning rate rises to --lr before falling towards zero")
    tuner.add_argument("--freeze-feature-encoder", action=argparse.BooleanOptionalAction, default=True,
                       help="keep the convolutional feature encoder's weights as the base has them")
    tuner.add_argument("--batch-seconds", type=float, default=60.0, help="padded audio per batch, in seconds")
    tuner.add_argument("--accumulate", type=count, default=1, help="batches per optimiser step")
    tuner.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    tuner.add_argument("--max-memory-gb", type=gigabytes, help="the most memory training may use on mps or cuda, in GB; "
                                                               "default half the device's, at most 32; not enforced on cpu")
    tuner.add_argument("--eval-every", type=count, help="score the held-out --eval split every this many steps, and "
                                                        "before the first and after the last; needs --eval")
    tuner.add_argument("--eval", type=Path, help="a test.jsonl that `split` wrote, scored during training; needs "
                                                 "--eval-every")
    tuner.set_defaults(run=run_fine_tune)

    exporter = commands.add_parser("export", help="export a fine-tune run to the int8 ONNX model the app loads (train extra)")
    exporter.add_argument("run_directory", metavar="run", type=Path, help="a directory that `fine-tune` wrote")
    exporter.add_argument("--out", type=Path, required=True, help="a new or empty directory for model.int8.onnx and tokens.txt")
    exporter.add_argument("--threads", type=int, default=4, help="threads for the decode check")
    exporter.set_defaults(run=run_export)

    releaser = commands.add_parser("release", help="write an approved export's pack entry and model card; uploads nothing")
    releaser.add_argument("export_directory", metavar="export", type=Path, help="a directory that `export` wrote")
    releaser.add_argument("--id", required=True, help="a new model id, never the base's or the stock model's")
    releaser.add_argument("--url", required=True, help="the base URL the files will be downloaded from, such as "
                                                       "https://github.com/Antala/rlp-asr/releases/download/<id>")
    # TODO(community): the licence of fine-tuned weights is the community's decision; there is no default.
    releaser.add_argument("--licence", required=True, help="an SPDX identifier or the licence's name")
    releaser.add_argument("--languages", nargs="+", required=True, help="language codes, as the pack lists them")
    releaser.add_argument("--comparison", type=Path, required=True, help="the comparison.json that `compare` wrote "
                                                                          "with this export as --candidate")
    # TODO(community): who approves a release; docs/stewardship.md in rlp-software proposes Antala and the community
    # guardians.
    releaser.add_argument("--approved-by", required=True, help="the approver, by role or by a name they agreed to")
    releaser.add_argument("--out", type=Path, required=True, help="a new or empty directory for the entry and card")
    releaser.set_defaults(run=run_release)

    tracer = commands.add_parser("trained-on", help="list the models trained on a speaker and the datasets holding them")
    tracer.add_argument("speaker", help="the speaker id, as in metadata.jsonl")
    tracer.add_argument("--models", type=Path, nargs="+", required=True,
                        help="run, export and release directories, or directories searched for them")
    tracer.add_argument("--datasets", type=Path, nargs="+",
                        help="dataset directories, or directories searched for them, to list those still holding the speaker")
    tracer.set_defaults(run=run_trained_on)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.run(arguments)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
