# Data steward's guide

This guide is for the person who looks after a community's recordings once they leave the phones: the data steward. It assumes you can open a terminal and run a command, and nothing more.

You will:

1. install `rlp-asr`
2. receive a snapshot from the server, or an export from a phone
3. keep it safe
4. turn it into a training dataset with `import-export`, and read what was kept and left out
5. handle a speaker who withdraws later
6. try a speech model on the dataset and measure how well it does.

Templates for consent and stewardship agreements are in [rlp-docs](https://github.com/Antala/rlp-docs). Where this guide and your community's agreement differ, the agreement wins.

The example output below comes from running the commands on a made-up export: generated tones in place of speech, invented text and invented speaker numbers.

## 1. Install

You need [uv](https://docs.astral.sh/uv/), which installs Python for you. On macOS or Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then get `rlp-asr` and install what it needs:

```sh
git clone https://github.com/Antala/rlp-asr.git
cd rlp-asr
uv sync
```

Run every command in this guide from the `rlp-asr` folder. Check it works:

```sh
uv run rlp-asr --help
```

```text
usage: rlp-asr [-h]
               {fetch-model,transcribe,check-model,score,compare,import-export,split,fine-tune,export,release,trained-on} ...
…
```

## 2. Receive the data

The data arrives as a zip in one of two ways. Both hold the same files in the same format, so `rlp-asr` treats them alike.

**A snapshot from the server.** Whoever runs the community's `rlp-backend` server takes one with:

```sh
rlp-backend snapshot --out snapshot-2026-12-01.zip
```

It holds every speaker the server knows, every recording whose audio has arrived, the checks of those recordings, and spoken consent. A withdrawn speaker appears only as a row saying they withdrew. The server records each snapshot in its register on the dashboard, so the dashboard's Withdrawals page can show how many snapshots still hold a withdrawn speaker. It does not yet say which, so treat every snapshot taken on or before the withdrawal day and not yet destroyed as holding them.

**An export from a phone.** On the phone, Export hands a zip to the share sheet, from which it can be saved to Files or passed to you. An export holds every speaker on that phone who has not withdrawn, **including speakers who agreed only to the phrasebook**. `import-export` leaves those out of a dataset, but the zip itself still holds their voices.

Name each zip by the day it was made, as above, so you can tell later which ones a withdrawal touches.

## 3. Keep it safe

Treat a snapshot or export as the recordings themselves. It holds people's voices and spoken consent, and the people who gave them are refugees, some with family in an active conflict zone.

- Keep it on one computer with an encrypted disk (FileVault on macOS, BitLocker on Windows, LUKS on Linux), in a folder that no cloud service syncs.
- Never email it, put it in a chat, or upload it anywhere your community's agreement does not name.
- Only people the agreement names may see it, or any dataset made from it.
- Keep a record of every zip and every dataset you hold, and where. When someone withdraws, you will need to find them all.
- Never put a zip, a dataset or anything from one into git, an issue or a message asking for help. If something goes wrong, describe the error message, not the data.

A server snapshot is created readable by its owner only. Keep it that way when you copy it.

## 4. Import

`import-export` reads a zip and writes a dataset of only the recordings that may be used for training:

```sh
uv run rlp-asr import-export snapshot-2026-12-01.zip datasets/2026-12-01
```

```text
kept 4 recording(s)
excluded 1: empty_text
excluded 1: no_training_scope
excluded 1: rejected_by_validator
```

The folder you name must be new or empty. Importing into one that already holds a dataset is refused, so nothing from an earlier import can linger in a new one:

```text
error: datasets/2026-12-01 is not empty; import into a fresh directory so no withdrawn data lingers
```

### What you get

```text
datasets/2026-12-01/
  audio/rec-0001.flac
  audio/rec-0002.flac
  …
  metadata.jsonl
```

Each recording becomes a 16 kHz mono FLAC file. `metadata.jsonl` has one line per recording:

```json
{"file_name": "audio/rec-0001.flac", "text": "ꤊꤋ", "language": "kyu", "script": "Kali", "speaker": "spk-00000a", "variety": "kyu", "mode": "read", "duration_s": 0.5}
```

Those eight fields are all a dataset carries. Dates, devices, prompts and English glosses in the zip are left behind, and spoken consent is never copied.

### Why a recording was left out

Each excluded recording is counted once, under the first reason that applies:

| Reason | What it means | What to do |
|---|---|---|
| `invalid_id` | The recording's id could not be used safely as a file name. | Report it to whoever looks after the app; the zip may be damaged. |
| `duplicate_id` | Two recordings share an id, so neither label can be trusted. Both are left out. | Report it, as above. |
| `unknown_speaker` | The recording's speaker is not in the zip's speaker list. | Report it, as above. |
| `consent_withdrawn` | The speaker has withdrawn. | Nothing; this is working as intended. |
| `no_training_scope` | The speaker agreed to the phrasebook or sharing, but not to training. | Nothing. Their recordings must stay out unless the speaker themselves agrees to training. |
| `rejected_by_validator` | Another speaker checked it, marked it wrong and gave no correction. | Nothing, unless the community wants it re-checked on a phone. |
| `empty_text` | Nobody has written down what was said. | Transcribe it on a phone, then take a new snapshot or export. |
| `audio_outside_audio_dir` | The recording points at a file outside the zip's `audio/` folder. | Report it; this guards against a damaged or tampered zip. |
| `audio_missing` | Its audio is not in the zip, often because it has not finished uploading. | Take a later snapshot. |

A correction made by a checker replaces the original text, so a recording marked wrong *with* a correction is kept with the corrected text.

If a speaker appears more than once in the speaker list, a warning names them, and the strictest of their rows wins: a withdrawal in any row counts, and only consent given in every row counts.

### When the import stops

If the zip itself is broken, nothing is written, and the error says what is wrong:

```text
error: broken.zip is not a readable zip: File is not a zip file
```

```text
error: manifest.jsonl line 2: missing required field 'speaker'
```

Ask for a fresh snapshot or export. If that fails the same way, report the error message to whoever looks after the app or server, without sending the zip.

## 5. When a speaker withdraws

A speaker who withdraws is removed everywhere. The server deletes them once the withdrawal reaches it: a withdrawal made on a phone arrives the next time that phone is online. Your copies are your job.

1. **Check the speaker is listed** on the dashboard's Withdrawals page, then **take a new snapshot** from the server (or a new export from the phone), and import it into a new folder:

   ```sh
   uv run rlp-asr import-export snapshot-2026-12-15.zip datasets/2026-12-15
   ```

   ```text
   kept 2 recording(s)
   excluded 1: empty_text
   excluded 1: no_training_scope
   excluded 1: rejected_by_validator
   ```

   The withdrawn speaker's two recordings are gone: the server deleted them, so the snapshot lists the speaker only as withdrawn. `consent_withdrawn` counts recordings of a withdrawn speaker that a zip still holds, which a snapshot or export from current software never does.

2. **Find every model trained on them, and every dataset that holds them**, before deleting anything:

   ```sh
   uv run rlp-asr trained-on <speaker id> --models runs exports release --datasets datasets
   ```

   It lists each dataset that still holds the speaker, and each training run, export and release trained on them, including a model built on such a model. See [`trained-on`](../README.md#trained-on), and [when a speaker withdraws](training-guide.md#when-a-speaker-withdraws) in the training guide for what to delete and what to keep.
   TODO(community): what happens to a released model trained on a speaker who withdraws.

   Keep each release's `training.json` and `speakers.txt` for as long as its model is in use, and never publish them. A downloaded model cannot be recalled, so a later withdrawal must still be traced to it, and the datasets it was trained on will be gone by then.
   TODO(community): whether a withdrawn speaker's id may stay in a release's `speakers.txt` for that purpose.

3. **Delete every older dataset and zip** that holds the speaker: here `datasets/2026-12-01` and `snapshot-2026-12-01.zip`. Delete anything made from them too, such as transcription and score files (section 6), training runs and exports that `trained-on` listed, and copies on backup drives. Empty the bin afterwards.

4. **Mark each old snapshot destroyed** on the server's dashboard, under Snapshots, which needs the data-steward role. The Withdrawals page shows each withdrawal's progress, and counts the snapshots taken before it as done only once you have marked them. Do this only once the files are really gone.

An export from a phone is not on the dashboard's register. Delete it the same way, and note in your own record that you did.

## 6. Try a speech model

`rlp-asr` can measure how well an existing speech model does on your dataset. This is how the project finds out whether a model is good enough to help the community, so a claim that a model works for a language rests on a `score` run like this one, with the dataset it ran on named.

**Fetch the model.** The default is Meta's Omnilingual ASR, about 365 MB, kept in `~/.cache/rlp-asr/models`. It is downloaded once; running the command again does nothing.

```sh
uv run rlp-asr fetch-model omnilingual-300m-int8
```

```text
omnilingual-300m-int8: /Users/you/.cache/rlp-asr/models/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12
```

The download needs internet access, but transcribing does not: your recordings never leave the computer.

**Transcribe** the dataset:

```sh
uv run rlp-asr transcribe datasets/2026-12-15/metadata.jsonl -o hypotheses.jsonl
```

```text
transcribed 2, refused 0
```

`hypotheses.jsonl` holds what the model heard in each recording. Treat it like the dataset, and delete it with the dataset when someone withdraws.

Clips of 40 seconds or more are refused, as the model cannot take them; the command names each one. The model covers Western Kayah written in Kayah Li script, not Eastern Kayah.

**Score** what the model heard against what people wrote down:

```sh
uv run rlp-asr score hypotheses.jsonl datasets/2026-12-15/metadata.jsonl --output scores.json
```

```text
audio/rec-0001.flac	CER 100.00%	WER 100.00%
audio/rec-0002.flac	CER 100.00%	WER 100.00%
overall (2 clips)	CER 100.00%	WER 100.00%
```

The character error rate (CER) is roughly the share of characters the model got wrong; the word error rate (WER) is the same for words. Lower is better; 0% is perfect. Here the model heard nothing in the generated tones, so every character is wrong. `scores.json` holds the same numbers in a form other tools can read.

An optional second model, Meta MMS, can be installed with `uv sync --extra mms` and used with `--model mms-1b-all-kyu`. Its licence allows internal evaluation only, never redistribution, and it downloads about 4 GB on first use.

**Hold out a test set.** Before a model is trained on a dataset, set aside some speakers whose recordings it never hears, so it can be tested fairly on them:

```sh
uv run rlp-asr split datasets/2026-12-15 --test-fraction 0.2
```

This writes `train.jsonl` and `test.jsonl` inside the dataset folder, so they are deleted with it when someone withdraws. A speaker stays on the same side in every later dataset. The command prints the clips and hours on each side, and a dataset digest: a fingerprint that changes if any recording or text changes, used to record which recordings a model was trained on. Run `transcribe` and `score` on `test.jsonl` to measure a model on the held-out speakers only.

To train a model on `train.jsonl` and offer it to phones, see the [training guide](training-guide.md).

## What the tool does not do yet

- **Splitting long recordings.** Clips of 40 seconds or more must be split before they can be transcribed.
- **Tracking your copies.** It does not know which datasets, zips or score files you hold. Keep your own record so that a withdrawal reaches all of them.
