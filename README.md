# rlp-asr

Speech recognition baseline and dataset tools for the Refugee Language Project, with templates for consent and stewardship in [rlp-docs](https://github.com/Antala/rlp-docs). The first language is Karenni (Kayah).

This repository covers:

- **Phase 2, baseline:** transcribe consented community clips with existing open models and measure the character error rate.
- **Phase 4, data preparation:** turn recordings exported from the rlp-app into a training dataset.

## Documentation

- [Data steward's guide](docs/data-steward-guide.md): receive a snapshot or export, keep it safe, import it, handle a withdrawal, and score a model, step by step.
- [Training guide](docs/training-guide.md): fine-tune a model on a dataset, compare it with the current one, release it once approved and offer it to phones, and trace a withdrawn speaker to every model trained on them.
- [Training experiments](docs/training-experiments.md): the held-out curves and memory measurements behind `fine-tune`'s defaults, with charts.

The rest of this README is the command reference.

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.

```sh
uv sync
```

The optional MMS backend needs `uv sync --extra mms`. It pulls in PyTorch and transformers. See [Licences](#licences) before using it.

`fine-tune` and `export` need `uv sync --extra train`, which adds PyTorch, transformers, onnxruntime and TensorBoard, about 870 MB. Every other command runs without it.

## Commands

### `fetch-model`

Downloads the sherpa-onnx int8 build of Meta Omnilingual ASR CTC 300M, about 365 MB unpacked, into `~/.cache/rlp-asr/models`. Nothing is downloaded if the model is already there.

```sh
uv run rlp-asr fetch-model omnilingual-300m-int8
uv run rlp-asr fetch-model omnilingual-300m-int8 --cache ./models
```

Source: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2`.

### `transcribe`

Transcribes any of these:

- audio files
- directories, searched recursively for `.wav`, `.flac`, `.ogg` and `.mp3`
- a JSONL manifest whose rows have an `audio` or `file_name` path relative to the manifest.

Audio is downmixed to mono and resampled to 16 kHz. Output is JSONL of `{"audio", "hypothesis"}`. For a manifest, `audio` is the path as the manifest wrote it, so it matches the references when scoring.

```sh
uv run rlp-asr transcribe clips/ -o hypotheses.jsonl
uv run rlp-asr transcribe dataset/metadata.jsonl -o hypotheses.jsonl
uv run rlp-asr transcribe dataset/test.jsonl --model-dir exports/my-model -o hypotheses.jsonl
```

- The Omnilingual CTC models take no language hint. They cover Western Kayah in Kayah Li script (`kyu_Kali`); Eastern Kayah (`eky`) is not supported.
- Clips of 40 s or longer are refused, not truncated, because the model accepts only shorter clips. The command names each refused clip and exits with status 1. Split long recordings first.
- Audio that cannot be decoded is refused the same way; the other clips are still transcribed.
- `--model-dir <dir>` transcribes with a local model instead of `--model`: a directory holding `model.int8.onnx` and `tokens.txt` in the sherpa-onnx Omnilingual CTC format, such as a fine-tuned export. Run `check-model` on it first.

### `check-model`

Checks a local model directory before it is used or released:

```sh
uv run rlp-asr check-model ~/.cache/rlp-asr/models/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12
```

```text
decoded a generated 1 s tone: ''
```

- The directory must hold `model.int8.onnx` and `tokens.txt`.
- The model must load in sherpa-onnx and decode a generated 1 s tone without error. What it decodes is printed but not judged; a tone is not speech, so an empty result is normal. Accuracy comes only from `score`.
- On any failure the command prints one `error:` line and exits with status 1.

### `score`

Character error rate (CER) and word error rate (WER) for each clip and overall. Overall rates are pooled: total edits divided by total reference length.

```sh
uv run rlp-asr score hypotheses.jsonl dataset/metadata.jsonl --output scores.json
```

```text
tts-0.wav	CER 30.30%	WER 80.00%
tts-1.wav	CER 15.38%	WER 100.00%
…
overall (5 clips)	CER 15.41%	WER 88.64%
```

- References are JSONL with `audio` or `file_name`, and `text`, so an imported `metadata.jsonl` works as-is.
- Text is normalised to Unicode NFC and whitespace is collapsed.
- Unicode punctuation is removed unless `--keep-punctuation` is given. That includes the Kayah Li signs cwi (U+A92E) and shya (U+A92F); tone marks are kept.
- CER counts Unicode code points after NFC, spaces included.
- The command fails if there are no references, if any reference has no hypothesis, or if two references share an audio key.

### `import-export`

Converts an rlp-app export zip into a Hugging Face–style audio dataset:

```sh
uv run rlp-asr import-export export.zip datasets/2026-12
```

```text
kept 2 recording(s)
excluded 1: consent_withdrawn
excluded 1: empty_text
excluded 1: no_training_scope
```

The output directory must be empty or not yet exist. It receives:

- `audio/<id>.flac`: 16 kHz mono
- `metadata.jsonl`: one row per recording with exactly `file_name`, `text`, `language`, `script`, `speaker`, `variety`, `mode` and `duration_s`.

A recording is excluded, and counted under the first reason that applies, when:

- `invalid_id`: its `id` is not a single plain file name (empty, `.`, `..`, or containing `/` or `\`).
- `duplicate_id`: another recording has the same `id`. Every copy is excluded, as there is no telling which label is right.
- `unknown_speaker`: its speaker is not in `speakers.jsonl`.
- `consent_withdrawn`: its speaker has withdrawn consent.
- `no_training_scope`: its speaker has not given the `training` scope.
- `rejected_by_validator`: a validator marked it `bad` without a correction.
- `empty_text`: its text, after any correction, is empty.
- `audio_outside_audio_dir`: its audio is not directly under `audio/` in the export.
- `audio_missing`: its audio is not in the export.

Each `speakers.jsonl` row carries `speaker`, `variety`, `scopes`, `consent_audio`, `consented_on`, `consent_version` and `withdrawn`. `consent_version` is the version of the language pack's consent explanation the speaker heard: 1 to 64 characters, or null for a speaker registered before the app recorded it. A row from an older export may leave it out, which reads as null. It describes a speaker, not a recording, so it never goes into `metadata.jsonl`, a model card or anything else published.

The import fails, and writes nothing to the output directory, if the export is not a readable zip, a JSONL row is not valid JSON or lacks a required field or has one of the wrong type, or a `consent_version` that is empty or over 64 characters (the error names the file and line), any audio cannot be decoded, or any zip member is larger than 20 MB (JSONL) or 50 MB (anything else) uncompressed or inflates more than 100-fold. The dataset is written into a hidden sibling directory and renamed into place only once complete.

### `split`

Splits a dataset by speaker into `train.jsonl` and a held-out `test.jsonl`, written beside `metadata.jsonl` with the same rows, so `transcribe` and `score` take either as they take `metadata.jsonl`:

```sh
uv run rlp-asr split datasets/2026-12 --test-fraction 0.2
```

```text
train: 27 clip(s), 0.00 h
test: 3 clip(s), 0.00 h
dataset sha256: 6c8ca575fd0fdf695d916817845683a605e938cdcdc80a34ec5d73cc54c75a00
```

- Every clip of a speaker lands on the same side, so no voice is both trained on and tested on.
- A speaker's side is fixed by a hash of their id, not a random shuffle. A speaker keeps their side when later snapshots add others, so the test set stays comparable across datasets. Running the command again writes identical files.
- `--test-fraction` (default 0.2) is the expected share of speakers held out, not an exact one. With few speakers the actual share can be far from it; the output gives the clips and hours on each side.
- The command refuses, writing nothing, if either side would be empty.
- The dataset digest is a SHA-256 over the sorted metadata rows and each audio file's SHA-256. It changes if any row or any byte of audio changes, so it names exactly which recordings a model was trained or tested on. The output names no speaker.

### `compare`

Scores a baseline and a candidate model on the same held-out test split, such as the stock model against a fine-tune:

```sh
uv run rlp-asr compare datasets/2026-12/test.jsonl --baseline omnilingual-300m-int8 --candidate exports/my-model --output comparison.json
```

```text
baseline omnilingual-300m-int8 (6 clips)	CER 100.00%	WER 100.00%
candidate my-model (6 clips)	CER 100.00%	WER 100.00%
```

That output is from a generated test split of tones, which a model hears as silence.

- `--baseline` and `--candidate` each take a registry model name or a local model directory, as `transcribe` takes `--model` and `--model-dir`.
- The test split must be the `test.jsonl` that `split` wrote, beside its dataset's `metadata.jsonl`.
- Clips are scored as `score` scores them, punctuation removed. If either model refuses any clip, the command fails and writes nothing, so both rates always cover the same clips.
- `comparison.json` holds the clip count, each model's overall CER and WER, the candidate's rates minus the baseline's (negative is better), the test split's digest and the whole dataset's digest. Both digests are computed as `split` computes the dataset digest. It names a model directory by its own name and holds no speaker, recording or text.

### `fine-tune`

Fine-tunes Meta Omnilingual CTC on a training split. Needs `uv sync --extra train`.

```sh
uv run rlp-asr fine-tune datasets/2026-12/train.jsonl --base hf-audio/omniasr-ctc-300m-v2 --out runs/2026-12 --steps 10 --batch-seconds 32
```

```text
step 1/10	loss 12.5848	3.8 s
step 2/10	loss 9.5870	4.5 s
…
step 10/10	loss 4.3883	8.6 s
trained 10 step(s) on mps in 8.6 s, final loss 4.3883
```

- The training split must be the `train.jsonl` that `split` wrote, beside its dataset's `metadata.jsonl`.
- `--base` is a Hugging Face model id or a local checkpoint directory, such as an earlier run. A base that looks like a local path but is not a directory is refused, never looked up on the Hub. A Hub model is pinned to the commit it resolves to when the run starts; only the base is downloaded (about 1.3 GB for v2, into the Hugging Face cache), nothing is uploaded, and Hub telemetry is off.
- Before anything is trained, the command refuses, naming the problem:
  - text with characters outside the base's vocabulary, listing their code points. Fine-tuning cannot add a character. The Kayah Li digits U+A900–A909, U+A92B, cwi (U+A92E) and shya (U+A92F) are not in the Omnilingual vocabulary.
    TODO(community): transcripts with Kayah Li digits, plophu, cwi or shya are refused; whether to avoid them or extend the vocabulary is the community's choice.
  - clips of 40 s or longer, as `transcribe` does, or shorter than 0.025 s, the least the model takes; each is named.
  - an `--out` directory that is not empty.
- Training uses AdamW with dropout and layerdrop off. The learning rate rises linearly to `--lr` (default 1e-6) over the first `--warmup-fraction` of the steps (default 0.1, from 0 up to but not including 1), then falls linearly towards zero at the last step. The convolutional feature encoder, which turns raw audio into frames, keeps the base's weights unless `--no-freeze-feature-encoder` is given; every other weight is trained. These defaults are the one recipe that kept a FLEURS Burmese test within noise of the base model at every step; the [training guide](docs/training-guide.md#watch-it-in-tensorboard) has the curves. Clips are batched by similar length so that each batch holds at most `--batch-seconds` of padded audio (default 60); `--accumulate` batches make one step (default 1). `--steps` has no default.
- `--device` is `auto` (CUDA, then Apple MPS, then CPU) or one of `cuda`, `mps`, `cpu`.
- `--max-memory-gb` caps the memory training may use on MPS or CUDA, in GB (10^9 bytes). The default is half of what the device can use, at most 32 GB, so the computer stays usable. A CPU cannot be capped this way, so on `cpu` the option has no effect. If a batch needs more than the cap, the command stops with one `error:` line and writes nothing; use a smaller `--batch-seconds`. On MPS the device's memory is Metal's recommended working set, about 107.5 GB on a 128 GB Mac.
- Training prints each step's loss and the time so far. It also logs, for [TensorBoard](https://www.tensorflow.org/tensorboard), each step's loss, learning rate and seconds (`train/`), and on MPS or CUDA the memory left allocated and the memory the driver holds, in GB (`memory/`). Open them with `uv run tensorboard --logdir runs`, which serves only to this computer at http://localhost:6006. TensorBoard uploads nothing; its page loads its fonts from Google.
- `--eval-every N --eval <test.jsonl>`, given together, score the held-out split before the first step, every N steps and after the last: each clip is transcribed greedily in eval mode with the run's vocabulary and scored as `compare` scores, punctuation removed. The overall CER and WER are printed and logged (`held_out/`). The test split must be the `test.jsonl` that `split` wrote; a clip too long or short for the model, or with nothing to score once punctuation is removed, is refused before training. The printed time and `seconds` include the scoring.
- `--out` receives the checkpoint (`model.safetensors`, `config.json`), the base's `vocab.json`, and `training.json`: the base and its revision, the training split's digest (computed as `split` computes the dataset digest), the clip count and hours, the settings (`steps`, `learning_rate`, `batch_seconds`, `accumulate`, `warmup_fraction`, `freeze_feature_encoder`, and `dropout`, always 0), the device, the memory cap applied (`max_memory_gb`, null on CPU) and the timing, `base_training`: when the base is an earlier run, that run's training split digest followed by its own `base_training`, so every split behind a model can be traced, and `held_out`: null, or with `--eval` how often it was scored, the test split's digest and clip count, and the last CER and WER. It holds no speaker, recording or text. `--out` also receives `tensorboard/`, the event files, which hold numbers and their names only, though TensorBoard names each file with the computer's name; and `speakers.txt`: the speaker id of every clip in the split and, when the base is an earlier run, every id in that run's `speakers.txt`, one per line, sorted. [`trained-on`](#trained-on) reads it. A clip without a speaker is refused, and so is a base run without a `speakers.txt`. A run that fails writes nothing; one stopped with Ctrl-C keeps its event files. A run is derived from every speaker in the split: delete it as you would the dataset when one withdraws.

Measured on an M4 Max (MPS), base `hf-audio/omniasr-ctc-300m-v2`, generated 4–8 s clips in batches of up to 32 s: 0.53 s a step after the first, which took 3.8 s. The output above is from that run, less the model's loading messages.

### `export`

Exports a fine-tune run to the int8 model the app and `transcribe --model-dir` load, then checks it as `check-model` does. Needs `uv sync --extra train`.

```sh
uv run rlp-asr export runs/2026-12 --out exports/2026-12
```

```text
exported 10288 tokens to exports/2026-12
decoded a generated 1 s tone: ''
```

- The run must be a directory that `fine-tune` wrote, holding `config.json`, `vocab.json`, `training.json` and `speakers.txt`. An `--out` directory that is not empty is refused.
- The model is exported as sherpa-onnx exports Omnilingual CTC: raw 16 kHz samples in, one row of logits per 20 ms frame out, ONNX opset 14, with MatMul weights dynamically quantised to 8 bits. The model takes samples as they are; sherpa-onnx normalises each clip at runtime, as the feature extractor did in training.
- `--out` receives `model.int8.onnx`, `tokens.txt` (each token and its id, in id order, from the run's `vocab.json`) and copies of the run's `training.json` and `speakers.txt`, so an export can be traced to the splits and speakers it was trained on. Delete an export as you would its run when a speaker withdraws.
- The command fails if the model's output size differs from the number of tokens, or if the result does not load and decode in sherpa-onnx.

Measured on an M4 Max: exporting stock `hf-audio/omniasr-ctc-300m-v2` took 10 s. Its `tokens.txt` is byte-identical to sherpa-onnx's v2 release, and its transcripts of that release's four `test_wavs` equal the release model's.

### `release`

Writes the app pack's `asr_models` entry and a model card for an export that has been compared and approved. It uploads nothing and changes no pack.

```sh
uv run rlp-asr release exports/2026-12 --id karenni-ctc-2026-12 \
  --url https://github.com/Antala/rlp-asr/releases/download/karenni-ctc-2026-12 \
  --licence <licence> --languages kyu --comparison comparison.json \
  --approved-by "<approver>" --out release/karenni-ctc-2026-12
```

```text
wrote the pack entry and model card for karenni-ctc-2026-12 (350 MB) to release/karenni-ctc-2026-12
```

- `--approved-by`, `--licence` and `--comparison` have no defaults, and a blank approver or licence is refused.
  TODO(community): who approves a release. The proposal is Antala and the community guardians.
  TODO(community): the licence of fine-tuned weights, and whether they may be published at all.
- The comparison must be the `comparison.json` that `compare` wrote with this export as `--candidate`: the SHA-256 it recorded for the candidate's `model.int8.onnx` must match the export's.
- `--id` must be new: the app installs a model into a directory named by its id and checks only that the files are there, so the base's id or the stock pack model's id (`omnilingual-300m-int8`) is refused. It must be lower-case letters, digits, `.`, `_` or `-`.
- `--url` is the https base URL the files will be downloaded from. The app fetches each file from `<url>/<file name>`, so a GitHub release's download URL, `https://github.com/Antala/rlp-asr/releases/download/<tag>`, works as it is.
- `--out` must be empty or not yet exist. It receives:
  - `asr-model.json`: the entry, with exactly the keys the app reads: `id`, `languages`, `url`, `files` (each file's `name`, `bytes` and lower-case hex `sha256`), `licence`, and `size_mb`, the total size in mebibytes rounded up, as the app shows it. The stock model's two files give 349.
  - `MODEL_CARD.md`: the base and its revision, the training split's digest and the digests behind the base, the training clip count, hours and settings, the comparison's digests and both models' rates, the approver as given, the licence and the day. It names no speaker, recording, text or local path, and states no speaker count.
    TODO(community): whether the card may state the number of speakers.
  - Copies of the export's `training.json` and `speakers.txt`, so [`trained-on`](#trained-on) can trace the release. They are the steward's record and are never published. Keep them for as long as the model is in use, as a downloaded model cannot be recalled and a later withdrawal must still be traced to it.

Then, by hand, publish the files and offer them to phones:

1. Create the release with the two model files, the card as its notes. Upload nothing else: `speakers.txt` lists speaker ids and `training.json` is the steward's record.

   ```sh
   gh release create karenni-ctc-2026-12 -R Antala/rlp-asr --title karenni-ctc-2026-12 \
     --notes-file release/karenni-ctc-2026-12/MODEL_CARD.md \
     exports/2026-12/model.int8.onnx exports/2026-12/tokens.txt
   ```

2. Put `asr-model.json` first in `asr_models` of the language's pack, such as rlp-app's `packs/karenni/pack.json`, and give the pack a new `version`. The app transcribes with the first installed model in pack order, so a model listed after the stock one is not used on a phone that has both. Publish the new version on the community's server, from the dashboard's Language pack page; no app release is needed. Phones that add the language from then on get it; phones that added it from the server download it the next time the app starts on Wi-Fi without a data limit, or on any network if the volunteer has allowed mobile data, put it in place at the start after, and then offer the model to download in Settings. A phone that added the language from another address takes up versions only from that address.

### `trained-on`

Lists every model trained on a speaker, and optionally the datasets that still hold them, so a withdrawal reaches each one:

```sh
uv run rlp-asr trained-on spk-000000 --models runs exports release --datasets datasets
```

```text
dataset holding them: datasets/2026-12
model trained on them: runs/2026-12
model trained on them: exports/2026-12
model trained on them: release/karenni-ctc-2026-12
```

That output is from a generated dataset and a run whose training was skipped.

- `--models` takes directories, searched for models: a run, an export or a release, each a directory holding `training.json`. A model is listed when its `speakers.txt` holds the speaker. That list includes the speakers behind its base, so a model built on an earlier run is listed too.
- The trace needs no dataset, so it still works after the datasets a model was trained on are deleted. It does need each model's `speakers.txt`: a model directory without one is an error, as is a path holding no model, so a mistyped path cannot pass for "nothing found".
- `--datasets`, optional, takes directories searched for datasets (a directory holding `metadata.jsonl`) and lists those whose metadata still holds the speaker, for deletion.
- A speaker who trained no model, such as one held out in `test.jsonl`, gives `no model here was trained on this speaker`; with `--datasets`, one in no dataset gives `no dataset here holds this speaker`. Either way the command succeeds.
- The output names directories only: no other speaker, recording or text.

## Data safety

Recordings come from refugees whose families may still be in a conflict zone. The import enforces these rules, and tests cover each one:

- A recording is imported only if its speaker is listed, has not withdrawn consent, and has `training` among their consent scopes.
- If a speaker is listed more than once, the rows are merged to fail closed: a withdrawal in any row wins, and only scopes present in every row count. The command warns about each repeated speaker.
- Output files are named by recording id, and an id that is not a plain file name is excluded, so nothing is written outside the output directory.
- A validation's `corrected_text` replaces the recording's text, which the app exports as its speaker saved it. A `bad` verdict without a correction excludes the recording, and so does empty text. A validation counts only when its validator is listed in `speakers.jsonl` and has not withdrawn, so a withdrawn checker's corrections and rejections never reach a dataset.
- Consent audio is never read or copied. Only audio under `audio/` in the export is imported.
- The metadata carries only the fields listed above. Nothing about devices, dates, prompts or English glosses is passed on, and nothing is added.
- Import goes into an empty directory, so files from a speaker who has since withdrawn cannot carry over from an earlier import. When consent is withdrawn, re-import from a fresh export and delete the old dataset.

Never commit audio, exports, datasets or models; `.gitignore` excludes them. Tests use generated sine waves, never real speech.

## Licences

- **Code:** [AGPL-3.0](LICENSE).
- **Meta Omnilingual ASR**, the default model: Apache-2.0. It can be redistributed and shipped in apps. The `fine-tune` base `hf-audio/omniasr-ctc-300m-v2` is also Apache-2.0.
- **Fine-tuned weights** are derived from community voices. TODO(community): their licence, and whether they may be published, is the community's decision.
- **Meta MMS**: **CC-BY-NC 4.0**. This covers `facebook/mms-1b-all` with the `kyu` adapter, which is the optional `--model mms-1b-all-kyu` backend, and `facebook/mms-tts-kyu`. Use them for internal evaluation only. Never redistribute their weights and never make them a required dependency. The ASR model downloads about 4 GB from Hugging Face on first use.

## Development

```sh
make test         # pytest
make coverage     # pytest with coverage; fails under 80 %
make test-train   # fine-tunes and exports a tiny random model on CPU in seconds; needs the train extra
```
