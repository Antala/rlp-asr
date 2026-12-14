# rlp-asr

The Refugee Language Project's speech model CLI: fetch and run models, score them, and turn rlp-app exports into consented training datasets. The workspace rules, above all on community data, are in `Antala/rlp-software`'s `CLAUDE.md`. The README documents each command.

```
src/rlp_asr/cli.py            the four commands
src/rlp_asr/import_export.py  app export zip → dataset; the export contract's reader
src/rlp_asr/scoring.py        CER and WER
src/rlp_asr/models.py, transcribe.py, audio.py, mms.py
```

Verify with `make test` (pytest) and `make coverage` (80% floor).

- The export zip is a contract with `rlp-app`. A change to it lands in both repos on one branch, app first.
- `import-export` decides who is in a dataset: a withdrawn speaker, a missing scope or a malformed row is excluded, and a malformed file stops the import before anything is written. Loosening any of that is a community decision, not a fix.
- Tests use generated audio and made-up text. Never commit a recording, a transcript or an export, and never commit a dataset built from one.
- Model weights are downloaded, not committed. MMS is CC-BY-NC and stays an optional extra.
- A model's accuracy is claimed only from a `score` run, with its clip set named.
