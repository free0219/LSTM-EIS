# Data Privacy Policy

This repository contains source code only. Real experiment data and artifacts
must never be committed.

## Never Commit

- Raw or processed experiment data, including CSV and BIN files.
- Generated manifests, because they may contain local absolute paths and file metadata.
- Prediction arrays, trained models, plots, logs, or run configuration files.
- Credentials, tokens, private keys, email addresses, usernames, or local machine paths.

The top-level `.gitignore` enforces these rules. Before every push, inspect
`git status` and `git ls-files` and run a secret/path scan over tracked files.

## Synthetic Example

Files under `examples/synthetic_data/` are generated entirely from mathematical
functions by `tools/generate_synthetic_eis.py`. They do not use or approximate
real experiment measurements.
