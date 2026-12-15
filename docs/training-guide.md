# Training guide

This guide is for the data steward who trains a speech model on a community's dataset and offers it to phones. It follows on from the [data steward's guide](data-steward-guide.md), which ends with a dataset, and takes it through:

1. holding out a test set (`split`)
2. measuring the current model on it (`compare`)
3. fine-tuning (`fine-tune`)
4. exporting the result for phones and checking it (`export`, `check-model`)
5. comparing the new model with the current one (`compare`)
6. approval and the release files (`release`)
7. publishing the files and adding the model to the app.

It ends with what to delete when a speaker withdraws, what to keep, and how long each step takes. The [README](../README.md#commands) documents every option.

TODO(community): where training on community recordings runs. It must be a place the community has agreed and the consent explanation names. The project's plans so far name a European provider; this guide was tested on a Mac.

## The example in this guide

Nothing has been trained on community recordings yet. Every output below is from a test run on a public set, **FLEURS Burmese, not Kayah**: 450 clips of read Burmese from Google's [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC-BY-4.0), downloaded for the run and never kept with the code. FLEURS names no speakers, so the test gave each FLEURS sentence a made-up speaker id: its held-out clips are sentences the model never trained on, not voices it never heard. The run shows the tools working end to end. It says nothing about how a model will do on Kayah.

The commands name that dataset `datasets/fleurs-mya`; use your own dataset's folder instead. Long paths in the output are shortened. It ran on a MacBook Pro with an M4 Max and 128 GB of memory.

## Before you start

Install the training extra once. It adds PyTorch, transformers, ONNX Runtime and TensorBoard, about 870 MB:

```sh
uv sync --extra train
```

You need a dataset made by `import-export`, kept as the data steward's guide says. Everything below happens on the one computer that holds it; nothing is uploaded until you publish an approved release.

Keep what training makes in the `rlp-asr` folder's `datasets/`, `runs/`, `exports/` and `release/` folders, which git ignores, or beside your datasets elsewhere.

```text
datasets/fleurs-mya/          the dataset, with train.jsonl and test.jsonl
runs/fleurs-mya-300/          a fine-tune run: the full-precision checkpoint and its TensorBoard logs
exports/fleurs-mya-300/       the int8 model phones run
release/fleurs-mya-test-2026-12/   the pack entry and model card
```

## 1. Hold out a test set

```sh
uv run rlp-asr split datasets/fleurs-mya --test-fraction 0.2
```

```text
train: 353 clip(s), 1.42 h
test: 97 clip(s), 0.37 h
dataset sha256: 1b3323fc078af2e03a1ef4ffb639d7e499e341c8e027a18e0410d345bc2fc037
```

A speaker's clips all land on one side, and a speaker stays on the same side in every later dataset, so a model is always tested on voices it never trained on and scores stay comparable between releases. Write the dataset digest in your record: it names exactly which recordings this split came from.

## 2. Measure the current model

Before training anything, measure the model the new one must beat. To get one model's score alone, compare it with itself. Phones run `omnilingual-300m-int8` today; fine-tuning starts from its version 2, so the test measured both. A model folder works wherever a model name does; here `models/stock-v2` is version 2 as sherpa-onnx publishes it, `sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05` from its [asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models), unpacked by hand:

```sh
uv run rlp-asr compare datasets/fleurs-mya/test.jsonl --baseline omnilingual-300m-int8 --candidate models/stock-v2 --output v1-vs-v2.json
```

```text
baseline omnilingual-300m-int8 (97 clips)	CER 11.85%	WER 80.15%
candidate stock-v2 (97 clips)	CER 11.52%	WER 80.25%
```

The character error rate (CER) is roughly the share of characters wrong; lower is better. Burmese is written with few spaces, so nearly every "word" is a long phrase and the word error rate (WER) means little here.

## 3. Fine-tune

```sh
uv run rlp-asr fine-tune datasets/fleurs-mya/train.jsonl --base hf-audio/omniasr-ctc-300m-v2 \
  --out runs/fleurs-mya-300 --steps 300 --batch-seconds 40 --max-memory-gb 24 \
  --eval-every 25 --eval datasets/fleurs-mya/test.jsonl
```

```text
held out at step 0	CER 11.41%	WER 79.83%	6.5 s
step 1/300	loss 1.4326	0.8 s
step 2/300	loss 1.0164	1.3 s
step 3/300	loss 1.4810	1.8 s
…
step 25/300	loss 1.3288	16.3 s
held out at step 25	CER 13.82%	WER 85.14%	6.5 s
…
step 300/300	loss 0.6547	282.9 s
held out at step 300	CER 14.48%	WER 87.26%	7.9 s
trained 300 step(s) on mps in 290.7 s, final loss 0.6547
```

The model's loading messages are left out.

- `--base` is the model to start from. `hf-audio/omniasr-ctc-300m-v2` is Meta's Omnilingual CTC 300M, version 2 (Apache-2.0), downloaded once, about 1.3 GB. Only the base is downloaded; nothing is uploaded.
- `--steps` is how many updates to make, and has no default. Each step trains on up to `--batch-seconds` of audio, so `--steps` × `--batch-seconds` ÷ the training split's seconds is roughly the number of passes over it: here 300 × 40 s over 1.42 h, about 2.3 passes.
- `--max-memory-gb` caps the memory training may use. The default is half of what the computer's graphics memory allows, at most 32 GB. If a batch needs more, the command stops with one `error:` line and writes nothing; use a smaller `--batch-seconds`.
- The command refuses, before training, any transcript with a character the model cannot write, and lists the characters. The Kayah Li digits, plophu (U+A92B), cwi (U+A92E) and shya (U+A92F) are among them.
  TODO(community): whether transcripts avoid those characters or the vocabulary is extended, which is a larger change.
- `--eval-every 25 --eval datasets/fleurs-mya/test.jsonl` scores the held-out set before training, every 25 steps and at the end, as `compare` scores it. Give both or neither. It costs time: here 6.5–8.4 s a score, which made the run about 45% longer. Score less often, say every 50 or 100 steps, on a long run.
- The loss jumps from batch to batch; look at its trend.
- `runs/fleurs-mya-300` holds the checkpoint, `training.json` (what was trained, on which split, and how, and with `--eval` the last held-out CER and WER), `speakers.txt` (who it was trained on) and `tensorboard/`. Treat the whole run like the dataset.

### Watch it in TensorBoard

While a run trains, or after, open its logs in a second terminal in the `rlp-asr` folder:

```sh
uv run tensorboard --logdir runs
```

Then open http://localhost:6006 in a browser. TensorBoard serves only to this computer and uploads nothing; the page loads its fonts from Google. It shows every run under `runs/`, so runs can be compared on one chart. Stop it with Ctrl-C.

The logs hold numbers only, never a transcript or a speaker id:

- `train/loss`: the loss of each step. It falls as the model fits the training clips, and says nothing about clips it has not heard.
- `train/learning_rate` and `train/seconds_per_step`.
- `memory/allocated_gb` and `memory/driver_gb` on MPS or CUDA: what the weights and optimiser hold, and what the device has taken in all, which is what `--max-memory-gb` caps.
- `held_out/character_error_rate` and `held_out/word_error_rate`, with `--eval`: how the model does on the held-out speakers. This is the curve to watch. Step 0 is the base model. A falling curve means training is helping; one that rises above step 0 means the run is making the model worse, and one that falls and then rises again means it has started to learn the training clips by heart, so train again with `--steps` at its lowest point. A run saves only its last step.

The FLEURS run's held-out CER:

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CER % | 11.41 | 13.82 | 14.06 | 14.20 | 14.04 | 14.03 | 14.45 | 14.20 | 14.22 | 14.88 | 14.48 | 14.30 | 14.48 |

The model was at its best before training. Within 25 steps the CER had risen by 2.4 points, and it stayed there while the loss kept falling (mean 1.13 over the first 25 steps, 0.75 over the last 25). This run should have been stopped at step 25 and tried again with other settings, such as a lower `--lr`.

The held-out score is a guide while training. Scoring the exported model with `compare`, as in step 5, is what a release is judged on.

## 4. Export and check

Export the run to the int8 model phones run. The export is checked as `check-model` checks it:

```sh
uv run rlp-asr export runs/fleurs-mya-300 --out exports/fleurs-mya-300
```

```text
exported 10288 tokens to exports/fleurs-mya-300
decoded a generated 1 s tone: ''
```

A tone is not speech, so an empty result is normal; the check is that the model loads and runs. To check an export again later:

```sh
uv run rlp-asr check-model exports/fleurs-mya-300
```

```text
decoded a generated 1 s tone: ''
```

## 5. Compare

Score the model the new one would replace and the new one on the same held-out speakers:

```sh
uv run rlp-asr compare datasets/fleurs-mya/test.jsonl --baseline models/stock-v2 --candidate exports/fleurs-mya-300 --output comparison.json
```

```text
baseline stock-v2 (97 clips)	CER 11.52%	WER 80.25%
candidate fleurs-mya-300 (97 clips)	CER 14.48%	WER 88.00%
```

**This fine-tune is worse than the model it started from**, as its TensorBoard curve showed from step 25, and so was a 100-step run (CER 14.18%). The full-precision checkpoint was worse too, on 20 of the clips (13.42% against 11.15%), so the loss came from training, not from export. A test like this one would not be approved. Try other settings, compare again, and release only a model that does better than the current one on the held-out speakers.

`comparison.json` records both models' rates, the difference and which test split they were measured on. A release needs it, so keep it with the export.

## 6. Approve and release

Show the approver `comparison.json`. `release` does not judge the scores; the approver does.

TODO(community): who approves a release. `docs/stewardship.md` in rlp-software proposes Antala and the community guardians.
TODO(community): the licence of the fine-tuned weights, and whether they may be published at all. The base is Apache-2.0, but the weights are learned from community voices.

The test, with "test run" as the approver, the base's licence, and a tag that does not exist:

```sh
uv run rlp-asr release exports/fleurs-mya-300 --id fleurs-mya-test-2026-12 \
  --url https://github.com/Antala/rlp-asr/releases/download/fleurs-mya-test-2026-12 \
  --licence Apache-2.0 --languages mya --comparison comparison.json \
  --approved-by "test run" --out release/fleurs-mya-test-2026-12
```

```text
wrote the pack entry and model card for fleurs-mya-test-2026-12 (350 MB) to release/fleurs-mya-test-2026-12
```

- `--id` must be new for every release: a phone installs a model into a folder named by its id, so reusing one would leave phones on the old files.
- `--url` is where phones download the files from. For a GitHub release it is the release's download URL, as above.
- `--licence` and `--approved-by` have no defaults.
- The release folder receives:
  - `asr-model.json`: the entry for the app's language pack.
  - `MODEL_CARD.md`: what the model was trained from and on, its scores, the approver, the licence and the day. It names no speaker, recording or text, and states no number of speakers.
    TODO(community): whether the card may state the number of speakers.
  - `training.json` and `speakers.txt`: your record. Never publish them.

The pack entry from the test:

```json
{
  "id": "fleurs-mya-test-2026-12",
  "languages": [
    "mya"
  ],
  "url": "https://github.com/Antala/rlp-asr/releases/download/fleurs-mya-test-2026-12",
  "files": [
    {
      "name": "model.int8.onnx",
      "bytes": 365903504,
      "sha256": "c828959fe81cf04f1f34549ded73b6ac7713721562550507f15df26ab2813abf"
    },
    {
      "name": "tokens.txt",
      "bytes": 90630,
      "sha256": "7d99997ef207ff14c2cfe825f2aa037528ea250113cc3c6392bfe49326884ba6"
    }
  ],
  "licence": "Apache-2.0",
  "size_mb": 350
}
```

## 7. Publish and offer to phones

Each step here is by hand, after approval. None was done for the test.

1. **Publish the model files** as a GitHub release, with the card as its notes. Upload only the two model files: `speakers.txt` lists speaker ids, and `training.json` is your record.

   ```sh
   gh release create karenni-ctc-2026-12 -R Antala/rlp-asr --title karenni-ctc-2026-12 \
     --notes-file release/karenni-ctc-2026-12/MODEL_CARD.md \
     exports/2026-12/model.int8.onnx exports/2026-12/tokens.txt
   ```

2. **Open a pull request in [rlp-app](https://github.com/Antala/rlp-app)** that puts `asr-model.json` **first** in `asr_models` of the language's pack, `assets/languages/karenni.json`. A phone transcribes with the first installed model in pack order, so a model listed after the stock one is never used on a phone that has both. The same pull request updates the test "settings offer to remove a partial model download" in `test/ui/screens_test.dart`, which assumes the bundled pack lists one model (`pack.asrModels.single`).
3. **Build and release the app.** The pack is bundled in the app, so the model reaches phones only with the next app build. Each phone then offers it to download in Settings.

## When a speaker withdraws

Find everything trained on them first, while the records that trace them still exist:

```sh
uv run rlp-asr trained-on spk-008099 --models runs exports release --datasets datasets
```

```text
dataset holding them: datasets/fleurs-mya
model trained on them: runs/fleurs-mya-100
model trained on them: runs/fleurs-mya-300
model trained on them: exports/fleurs-mya-100
model trained on them: exports/fleurs-mya-300
model trained on them: release/fleurs-mya-test-2026-12
```

That is a made-up id the test gave to one training sentence. A speaker held out in `test.jsonl` trained no model:

```text
dataset holding them: datasets/fleurs-mya
no model here was trained on this speaker
```

Then delete, as the data steward's guide sets out for datasets:

- every dataset it lists, with the `train.jsonl`, `test.jsonl`, transcripts and score files made from them;
- every run and export it lists, and any `comparison.json` made with them.

Keep each release folder's `training.json` and `speakers.txt` for as long as its model is in use, and never publish them. A downloaded model cannot be recalled, so a later withdrawal must still be traced to it after its datasets are gone.
TODO(community): whether a withdrawn speaker's id may stay in a release's `speakers.txt` for that purpose.

TODO(community): what happens to a released model trained on a speaker who withdraws: retrain without them at once, or at the next release. Removing one voice from trained weights is not practical.

## How long it takes

Measured on the M4 Max for the FLEURS test above:

| Step | Time | Memory at peak |
|---|---|---|
| `split`, 450 clips | 0.2 s | |
| `compare`, 97 clips (0.37 h), two models on the CPU | 2 min 4 s | 2.6 GB |
| `fine-tune`, 300 steps of 40 s batches (1.42 h of audio, 2.3 passes), MPS | 3 min 19 s training, 3 min 25 s in all | 20.3 GB, capped at 24 GB |
| `fine-tune`, 100 steps, as above | 67 s training | |
| `fine-tune`, 300 steps with `--eval-every 25` (13 scores of 97 clips) | 4 min 51 s training, 7.1 s a score | 20.3 GB |
| `export` | 12 s | 5.7 GB |
| `check-model` | 0.5 s | |
| `release`, `trained-on` | under 1 s | |

On generated audio, fine-tuning took 0.015 s of computer time per second of training audio per pass, so a pass over 1 hour of audio takes about a minute and over 5 hours about 5 minutes. Meta's own recipe, 5,000 steps of 8 one-minute clips, would take about 10 hours here; that figure is extrapolated, not run. A CPU was about 5 times slower than MPS.
