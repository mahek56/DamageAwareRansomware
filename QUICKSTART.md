# DamageAware: quick start

A research evaluation, not a product: it replays recorded sandbox (CAPE) reports event by event and measures **how many files were already modified when each ransomware detector first raised its alarm**. Four detectors are included, already trained (5 seeds each): bag-of-APIs, GRU, an XRan-style CNN and a small causal Transformer.

## Install and launch (macOS / Linux)
```
./setup.sh      # once: creates .venv, installs dependencies, checks the 20 saved models (about 1-2 GB download, mostly PyTorch)
./run.sh        # starts http://127.0.0.1:8000 and opens it in your browser
```
Needs Python 3.10 to 3.13 (3.12 recommended). Node.js is **not** needed: the UI is pre-built in `frontend/dist`. `PYTHON=/path/to/python ./setup.sh` picks a specific interpreter, `PORT=9000 ./run.sh` a different port, `./setup.sh dev` also installs the test and evaluation tools.

Windows (not tested): in PowerShell, `py -3.12 -m venv .venv`, then `.venv\Scripts\pip install -r requirements-run.txt`, then `$env:PYTHONPATH="src"; .venv\Scripts\python -m uvicorn damageaware.api.app:app --port 8000`. WSL works with the scripts above.

## What you get
- **Live demo**: drop a CAPE `report.json` (or click a bundled sample from `demo_reports/`) and watch each detector read it, with the number of files modified so far, each detector's alert point and score against its threshold. Executables cannot be analysed here: that would need a sandbox.
- **Trace explorer**: replay any stored validation or test trace.
- **Stats**: the evaluation tables with 95% intervals, damage distributions, the question of whether ranking by trace fraction matches ranking by damage, and the dataset audit.

## What is in the folder
| Path | Contents |
|---|---|
| `results/models/` | **Trained weights**: `{bag,gru,cnn,transformer}_seed{0..4}` (16 MB) |
| `results/tables`, `results/figures`, `results/scores` | Evaluation outputs and per-trace scores |
| `data/processed/` | The processed dataset (3,214 traces, vocabulary, splits) |
| `demo_reports/` | Three real sample reports from the test split |
| `src/damageaware/` | Models, evaluator, parser and the FastAPI app |
| `frontend/` | React source (`dist/` is the built UI) |
| `docs/` | Project context, interfaces, decisions, audit and the handoff log (`STATUS.md`) |

## Good to know
- The data comes from the public EN2025 CAPE reports. The raw reports are **not** included, so retraining from scratch needs them; the app and the evaluation of the shipped scores do not.
- Uploads are parsed in memory, never saved, and capped at 250 MB (`DAMAGEAWARE_MAX_UPLOAD_MB`). The server listens on 127.0.0.1 only. Do not expose it publicly without adding a password and a lower cap.
- Read `docs/AUDIT.md` and the last entries of `docs/STATUS.md` before quoting any number: median damage is 0 for every detector, the detectors largely separate malware from benign rather than ransomware from other malware, and the Transformer is the weakest of the four on this data.
- Rebuild the UI after editing it: `cd frontend && npm install && npm run build`.
