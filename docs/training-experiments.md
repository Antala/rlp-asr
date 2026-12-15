# Training experiments

Why `fine-tune`'s defaults are what they are. The [training guide](training-guide.md) says how to train; this page shows the measurements behind it, so a later run, on Kayah or another language, can be compared with them.

Every number here comes from test runs on a public set, **FLEURS Burmese, not Kayah**, set up as in [the guide's example](training-guide.md#the-example-in-this-guide): 353 training clips (1.42 h) and 97 held-out clips, on a MacBook Pro with an M4 Max (128 GB), the `mps` device, 40 s batches and `--max-memory-gb 24`. Nothing has been trained on community recordings.

## Held-out error during training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/training-held-out-cer-dark.png">
  <img alt="Held-out CER against training step for four recipes. The old recipe jumps from 11.41% to 13.82% by step 25 and ends at 14.48%; warm-up with a frozen encoder ends at 13.68%; dropout off ends at 12.26%; the default at lr 1e-6 stays between 11.40% and 11.50% throughout." src="images/training-held-out-cer-light.png">
</picture>

Each run scored the 97 held-out clips every 25 steps (`--eval-every 25`). The dashed line is the base model before any training.

| Recipe | Step 0 | 25 | 100 | 200 | 300 |
|---|---|---|---|---|---|
| Old recipe: `--lr` 1e-5 constant, every weight, dropout as shipped | 11.41 | 13.82 | 14.04 | 14.22 | 14.48 |
| + 10% warm-up and linear decay, feature encoder frozen | 11.41 | 12.92 | 13.56 | 13.44 | 13.68 |
| + every dropout and layerdrop off | 11.41 | 12.09 | 12.80 | 12.28 | 12.26 |
| + `--lr` 1e-6: the default | 11.41 | 11.50 | 11.48 | 11.48 | 11.40 |

CER in %. Differences under about 0.3 points are noise on 97 clips (a 95% interval, resampling the clips).

- **The damage came early.** The old recipe lost 2.4 points in the first 25 steps, while its training loss kept falling. It was not slow overfitting: the first updates moved the model off what it already knew.
- **Dropout was the biggest cause.** The base's Hugging Face config ships a hidden dropout, an activation dropout and a layerdrop of 0.1 each. Meta's own fine-tuning configuration for this model sets the hidden dropout to 0. On 80 training clips, the base model's mean CTC loss was:

  | Mode | Mean loss |
  |---|---|
  | Evaluation (no dropout) | 0.621 |
  | Training, dropout as shipped | 1.372 |
  | Training, hidden dropout 0 | 0.717 |
  | Training, every dropout and layerdrop 0 | 0.621 |

  So with dropout on, the model's loss more than doubled before it had learned anything, and every update chased that. `fine-tune` always trains with dropout off.
- **The default is safe, not useful, here.** It stays within noise of the base at every step, and its export scored 11.49% against the stock model's 11.52% in `compare`. No recipe tried made this model better on this test. All 450 clips come from FLEURS's training split, which the base may have been trained on; no source was found to confirm or rule that out.

### What did not help

Each changed one thing from a run above; the full curves are in [`experiments/held-out-cer.csv`](experiments/held-out-cer.csv).

| Change | CER at step 300 | Compared with |
|---|---|---|
| Labels with punctuation removed | 13.84 | 13.68 (warm-up, frozen encoder) |
| Labels prepared as Meta's data preparation does (punctuation removed, lower case, digit-only words dropped) | 13.92 | 13.68 |
| Training only the top 4 of 24 layers and the head (61M of 326M parameters), dropout off, `--lr` 1e-5 | 11.71 | 11.61 (every layer, dropout off, `--lr` 3e-6) |
| Dropping the 55 training clips with Latin digits | 11.60, but 14.33 at step 50 | 12.26 (dropout off) |

Scored on 97 of FLEURS's own test clips instead, the warm-up and frozen-encoder recipe started at 16.48% and ended at 18.57%: the same damage on sentences from another split.

TODO(community): how numbers are written in Kayah transcripts, in Kayah Li digits or Latin ones. Clips mixing scripts carried over half of the added errors at step 25.

## Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/training-mps-memory-dark.png">
  <img alt="MPS driver memory against training step with the old recipe. With the cache kept it climbs from 15.1 GB to 23.0 GB in six steps and stops at the 24 GB cap; with the cache freed each step it stays between 10.9 and 13.1 GB for 70 steps." src="images/training-mps-memory-light.png">
</picture>

Apple's `mps` device keeps the memory freed by each batch in a cache. Batches differ in shape, so the cache is rarely reused and grows every step. In the first acceptance run it grew until the Mac ran out of memory at about step 62, and macOS warned that applications were out of memory.

`fine-tune` now empties that cache after every step and after each held-out scoring. Measured with the old recipe and the 24 GB cap:

| | Driver memory | Outcome |
|---|---|---|
| Cache kept | 15.1 GB at step 1, 23.0 GB at step 6 | stopped at step 7: `error: training needed more than the 24 GB that --max-memory-gb allows on mps; try a smaller --batch-seconds than 40` |
| Cache freed each step | 10.9–13.1 GB for 70 steps | finished |

The default recipe allocates less: with the cache kept it grew from 11.0 to 17.0 GB over 40 steps, and with it freed stayed at 9.8–14.1 GB. Those runs are in [`experiments/mps-memory.csv`](experiments/mps-memory.csv) as `new-keep` and `new-free`.

## Redrawing the charts

The charts are drawn from the two CSV files in [`experiments/`](experiments/), which hold only step numbers, error rates and memory figures:

```sh
uv run --no-project --with matplotlib python docs/experiments/plot.py
```

To add a run, append its held-out scores (the `held out at step` lines `fine-tune --eval-every` prints) to `held-out-cer.csv` under a new run name. A run on community recordings stays out of this repository, like its dataset: record its numbers here only once the community has agreed to publish them.
