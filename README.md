# LSTM EIS Forecasting

TensorFlow/Keras time-series forecasting for electrochemical impedance
spectroscopy (EIS). The model uses sequences of `log10(|Z|)` and phase values,
with delta features, scheduled sampling, and multi-step rollout training.

## Privacy

This repository intentionally excludes all real experiment data, generated
manifests, predictions, models, plots, and local run configurations. Read
`DATA_PRIVACY.md` before adding files.

## Environment

```powershell
python -m pip install -r requirements.txt
```

On Windows, `tools/run_dataset.cmd` uses `python` by default. To select another
interpreter:

```powershell
$env:TF_PYTHON = "<python-with-tensorflow>"
```

## Real Data Layout

Keep private data locally under the ignored `data/` directory:

```text
data/
  #1/
    3.1day0-eis.csv
  #2/
    3.2day0-eis.csv
  #3/
    3.3day0-eis.csv
```

Only files matching `<sample>.<replicate>day<day>-eis.csv` are loaded. Raw CHI
CSV files must contain a `Freq/Hz` header row and magnitude/phase columns.

## Run

```powershell
tools\run_dataset.cmd --run-name baseline
```

Outputs are written under the ignored `codex_run_outputs/` directory.

## Synthetic Smoke Test

The committed synthetic example is generated without real measurements:

```powershell
python tools\generate_synthetic_eis.py
tools\run_dataset.cmd --run-name synthetic_smoke --base-dir examples\synthetic_data --manifest-path examples\synthetic_data\missing_manifest.csv --test-sample 7.2 --override EPOCHS=1
```

## Core Files

- `eis_training/dataset.py`: training, evaluation, and visualization.
- `tools/codex_run_dataset.py`: temporary run-time overrides and isolated outputs.
- `tools/prepare_518_eis_manifest.py`: local manifest builder for private data.
- `tools/generate_synthetic_eis.py`: deterministic synthetic smoke-test data.
- `tools/privacy_check.py`: release whitelist and sensitive-content check.
