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
held out at step 0	CER 11.41%	WER 79.83%	7.4 s
step 1/300	loss 0.7272	0.7 s
step 2/300	loss 0.4356	1.1 s
step 3/300	loss 1.1827	1.6 s
…
step 25/300	loss 0.3310	14.6 s
held out at step 25	CER 11.50%	WER 80.36%	7.2 s
…
step 300/300	loss 0.4933	249.3 s
held out at step 300	CER 11.40%	WER 80.15%	7.7 s
trained 300 step(s) on mps in 257.0 s, final loss 0.4933
```

The model's loading messages are left out.

- `--base` is the model to start from. `hf-audio/omniasr-ctc-300m-v2` is Meta's Omnilingual CTC 300M, version 2 (Apache-2.0), downloaded once, about 1.3 GB. Only the base is downloaded; nothing is uploaded.
- `--steps` is how many updates to make, and has no default. Each step trains on up to `--batch-seconds` of audio, so `--steps` × `--batch-seconds` ÷ the training split's seconds is roughly the number of passes over it: here 300 × 40 s over 1.42 h, about 2.3 passes.
- The recipe is the default one: a peak learning rate (`--lr`) of 1e-6, reached over the first 10% of the steps (`--warmup-fraction`) and falling to zero by the last; the convolutional feature encoder frozen (`--no-freeze-feature-encoder` trains it too); dropout off. It is the only recipe of those tried below that did not make this test worse at any step.
- `--max-memory-gb` caps the memory training may use. The default is half of what the computer's graphics memory allows, at most 32 GB. If a batch needs more, the command stops with one `error:` line and writes nothing; use a smaller `--batch-seconds`.
- The command refuses, before training, any transcript with a character the model cannot write, and lists the characters. The Kayah Li digits, plophu (U+A92B), cwi (U+A92E) and shya (U+A92F) are among them.
  TODO(community): whether transcripts avoid those characters or the vocabulary is extended, which is a larger change.
- `--eval-every 25 --eval datasets/fleurs-mya/test.jsonl` scores the held-out set before training, every 25 steps and at the end, as `compare` scores it. Give both or neither. It costs time: here 7.1–7.7 s a score, 95 s of the run's 257 s. Score less often, say every 50 or 100 steps, on a long run.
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

The FLEURS run's held-out CER, with the default recipe, stayed within 0.1 point of the base model throughout:

| Step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 | 225 | 250 | 275 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CER % | 11.41 | 11.50 | 11.46 | 11.48 | 11.48 | 11.45 | 11.47 | 11.45 | 11.48 | 11.48 | 11.50 | 11.44 | 11.40 |

**No recipe tried made this model better on this test; the default is the one that did not make it worse.** On 97 held-out clips, the CER of a run differs from the base model's by noise of about ±0.3 points (a 95% interval, resampling the clips). Each run below changes one or two settings from an earlier one, on the same split, with 300 steps of 40 s batches. The runs above "hidden dropout off" kept the dropout of the Hugging Face config:

| Run | 0 | 25 | 50 | 100 | 150 | 200 | 250 | 300 | Worst |
|---|---|---|---|---|---|---|---|---|---|
| `--lr` 1e-5 constant, every weight, dropout as the Hugging Face config has it | 11.41 | 13.82 | 14.06 | 14.04 | 14.45 | 14.22 | 14.48 | 14.48 | 14.88 |
| with a 10% warm-up and linear decay | 11.41 | 13.18 | 13.93 | 13.98 | 14.11 | 13.86 | 14.18 | 14.06 | 14.28 |
| and the feature encoder frozen | 11.41 | 12.92 | 13.80 | 13.56 | 13.58 | 13.44 | 13.88 | 13.68 | 13.95 |
| `--lr` 3e-6 | 11.41 | 12.93 | 12.63 | 12.75 | 12.64 | 12.67 | 12.91 | 12.88 | 12.93 |
| `--lr` 1e-6 | 11.41 | 12.10 | 12.34 | 12.26 | 12.25 | 12.25 | 12.30 | 12.35 | 12.35 |
| 1e-5, frozen encoder, transcripts without punctuation | 11.41 | 13.25 | 13.80 | 13.74 | 13.84 | 13.68 | 13.86 | 13.84 | 14.48 |
| also lower case, digit-only words dropped | 11.41 | 13.17 | 13.72 | 14.02 | 13.89 | 13.70 | 13.97 | 13.92 | 14.22 |
| 1e-5, frozen encoder, hidden dropout off | 11.41 | 12.08 | 12.25 | 12.53 | 12.54 | 12.80 | 12.97 | 12.89 | 13.33 |
| every dropout and layerdrop off | 11.41 | 12.09 | 12.55 | 12.80 | 12.70 | 12.28 | 12.09 | 12.26 | 13.10 |
| … and only the top 4 of 24 layers and the output trained | 11.41 | 11.64 | 12.01 | 11.85 | 12.00 | 11.80 | 11.64 | 11.71 | 12.01 |
| … every layer, `--lr` 3e-6 | 11.41 | 11.64 | 12.02 | 11.93 | 11.80 | 11.54 | 11.62 | 11.61 | 12.02 |
| … every layer, 1e-5, the 55 clips with Latin digits left out | 11.41 | 12.44 | 14.33 | 12.48 | 12.42 | 12.14 | 11.69 | 11.60 | 14.33 |
| hidden dropout off, `--lr` 1e-6 | 11.41 | 11.50 | 11.51 | 11.57 | 11.49 | 11.48 | 11.43 | 11.43 | 11.57 |
| the default: every dropout off, `--lr` 1e-6 | 11.41 | 11.50 | 11.46 | 11.48 | 11.47 | 11.48 | 11.50 | 11.40 | 11.50 |

What the runs showed:

- **Dropout did the most harm.** The Hugging Face config of the base sets a hidden dropout of 0.1, which Meta's own fine-tuning configuration sets to 0. With it, the base model's loss on the training clips in training mode was 1.37, against 0.62 with dropout off. Turning dropout off took the run at 1e-5 from 13.68 to 12.26 at step 300. `fine-tune` always trains with dropout off.
- Warm-up and decay, and freezing the feature encoder, each helped a little. Lower learning rates helped most, and only 1e-6 stayed within noise of step 0 at every step.
- Training only the top layers, at 1e-5, did about as well as every layer at 3e-6, so `fine-tune` has no option for it.
- The transcripts' punctuation is not the cause: the base never writes punctuation, and `compare` removes it before scoring, but training without it changed nothing.
- 102 of the 353 training transcripts mix in Latin letters or digits, such as years written `1990`; 55 have digits. The clips with Latin letters or digits in their held-out reference took over half of the extra errors, and leaving the 55 training clips with digits out ended the run lower (11.60 against 12.26) but jumped to 14.33 at step 50. It also trained on fewer clips, so the test does not settle it. How numbers are written in Kayah transcripts is a choice for the community before recording starts.
- These held-out clips may flatter the base model. All 450 clips come from FLEURS's own training set, and the base scored 16.48% on 97 clips from FLEURS's test set, against 11.41% here. That fits the base having been trained on FLEURS, though no source here confirms it. A fine-tune at 1e-5 with the feature encoder frozen made the FLEURS test clips worse too, from 16.48% to 18.57%.

[Training experiments](training-experiments.md) charts these curves and the memory measurements.

At 1e-6, 300 steps barely move the model: the default recipe is safe, not useful, on this test. Whether Kayah behaves the same is untested; the base model is further from it, and the curve to watch is the same. If a run's held-out CER falls and stays down, try more steps or a higher `--lr`, one change at a time, and keep the run only if it beats step 0 by more than noise.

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
candidate fleurs-mya-300 (97 clips)	CER 11.49%	WER 79.72%
```

**This fine-tune is no better than the model it started from**: 0.03 points apart, well within noise, as its TensorBoard curve showed. A test like this one would not be approved, as it gives phones nothing new. Release only a model that does better than the current one on the held-out speakers.

`comparison.json` records both models' rates, the difference and which test split they were measured on. A release needs it, so keep it with the export.

## 6. Approve and release

Show the approver `comparison.json`. `release` does not judge the scores; the approver does.

TODO(community): who approves a release. The proposal is Antala and the community guardians.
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

2. **Add the model to the language's pack.** Put `asr-model.json` **first** in its `asr_models`, in Karenni's case in [rlp-app](https://github.com/Antala/rlp-app)'s `packs/karenni/pack.json`, and give the pack a new `version`. A phone transcribes with the first installed model in pack order, so a model listed after the stock one is never used on a phone that has both. The rlp-app test "settings offer to remove a partial model download" in `test/ui/screens_test.dart` assumes the Karenni pack lists one model (`pack.asrModels.single`), so update it in the same pull request.
3. **Publish the new pack version** on the community's server, from the dashboard's Language pack page (`make pack PACK=karenni` in rlp-app builds the zip). No app release is needed. Phones that add the language from then on get the new version; phones that added the language from the server download it the next time the app starts on Wi-Fi without a data limit, or on any network if the volunteer has allowed mobile data in Settings, and put it in place at the start after. A phone that added the language from another address takes up versions only from that address. A phone with the new version offers the model to download in Settings.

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
| `fine-tune`, 300 steps of 40 s batches (1.42 h of audio, 2.3 passes), MPS, every weight trained with dropout on | 3 min 19 s training, 3 min 25 s in all | 20.3 GB, capped at 24 GB |
| `fine-tune`, 100 steps, as above | 67 s training | |
| `fine-tune`, 300 steps with `--eval-every 25` (13 scores of 97 clips), the default recipe | 4 min 17 s training, 7.1–7.7 s a score | 16.8 GB |
| `export` | 12 s | 5.7 GB |
| `check-model` | 0.5 s | |
| `release`, `trained-on` | under 1 s | |

On generated audio, fine-tuning took 0.015 s of computer time per second of training audio per pass, so a pass over 1 hour of audio takes about a minute and over 5 hours about 5 minutes. Meta's own recipe, 5,000 steps of 8 one-minute clips, would take about 10 hours here; that figure is extrapolated, not run. A CPU was about 5 times slower than MPS.
