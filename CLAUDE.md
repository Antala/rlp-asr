# rlp-asr

The Refugee Language Project's speech model CLI: fetch and run models, score them, and turn rlp-app exports into consented training datasets. Its community data rules, at the end, outrank every other rule here. The README documents each command.

```
src/rlp_asr/cli.py            the eleven commands
src/rlp_asr/import_export.py  app export zip → dataset; the export contract's reader
src/rlp_asr/scoring.py        CER and WER
src/rlp_asr/split.py          by-speaker train/test split; dataset digest
src/rlp_asr/model_check.py    a local model directory loads and decodes
src/rlp_asr/fine_tune.py      fine-tune Omnilingual CTC, logging to TensorBoard; torch and transformers imported only to train
src/rlp_asr/export.py         fine-tune run → sherpa-onnx int8 model and tokens.txt, as sherpa's own export
src/rlp_asr/release.py        approved export → the app pack's asr_models entry and a model card; uploads nothing
src/rlp_asr/trace.py          a speaker → the models whose speakers.txt holds them, and datasets still holding them
src/rlp_asr/models.py, transcribe.py, audio.py, mms.py
```

Verify with `make test` (pytest) and `make coverage` (80% floor), and after a change to fine-tuning or export, `make test-train` (needs the `train` extra).

- The export zip is a contract with `rlp-app`. A change to it lands in both repos on one branch, app first.
- The `asr_models` entry `release` writes is part of the language pack format, a contract with `rlp-app`, `rlp-backend` and `rlp-docs`. A change to it lands in all four on one branch, app first; `tests/test_release.py` checks it against the keys rlp-app's pack reader requires.
- `import-export` decides who is in a dataset: a withdrawn speaker, a missing scope or a malformed row is excluded, and a malformed file stops the import before anything is written. Loosening any of that is a community decision, not a fix.
- Tests use generated audio and made-up text. Never commit a recording, a transcript or an export, and never commit a dataset built from one.
- A run's, export's or release's `speakers.txt` lists speaker ids so `trained-on` can trace a withdrawal: it stays with the steward and is never published, committed or logged.
- A run's TensorBoard event files (`<run>/tensorboard/`) hold numbers under fixed tag names: never a transcript, a hypothesis, a speaker id or a path. The held-out scores in them and in `training.json` are a training diagnostic; `compare` is what a release is judged on.
- Model weights are downloaded, not committed. MMS is CC-BY-NC and stays an optional extra.
- A model's accuracy is claimed only from a `score` run, with its clip set named.
- `fine-tune`'s recipe defaults change only with held-out curves from `--eval-every` against step 0, on a named split, recorded in `docs/training-guide.md`.

## Community data

The people whose voices this project collects are refugees, some with family in an active conflict zone. Their safety outranks every other goal here.

- Recordings, transcripts, consent, exports and anything else from a speaker never go into git, an issue, a PR, a log or a message. Test with generated audio and made-up text.
- No names, locations, phone numbers, device ids or clock times attach to a recording. A speaker is a random id issued at consent.
- A speaker who withdraws is removed everywhere: on the phone, on the server, in exports and in any dataset built from them.
- Nothing is collected until the community has agreed the variety, script and data licence. Choices the community has not made are TODOs, not defaults.
- Community contacts are named in the repository only once they have agreed to it.
