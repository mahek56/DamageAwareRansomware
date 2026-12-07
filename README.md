# DamageAware

Damage-aware evaluation of streaming ransomware detectors on recorded sandbox traces.

Most ransomware detectors are compared by accuracy on a finished sandbox recording. In real use the cost is how many files are already modified when the alarm fires. DamageAware replays each recorded trace one API event at a time through four detectors and measures **how many distinct files the ransomware has modified before the first alert**, at the same false-alarm budget for every detector.

This is a research evaluation on recorded traces. It is not a live protection product.

## What is compared

| Detector | Idea |
|---|---|
| Bag-of-APIs | API counts in the prefix, logistic regression (order-free baseline) |
| GRU | One-layer unidirectional recurrent network, scores every prefix |
| CNN (XRan-style) | Embedding, two 1-D convolutions, global max pooling (after Gulmez et al., 2024) |
| Causal Transformer | Small 2-layer causal self-attention model |

All four are trained on random prefixes with class-weighted cross-entropy, 5 seeds each, on the same data and splits.

## Method in short

- **Data:** EN2025 raw CAPE sandbox reports, 4 classes (benign, ransomware, RAT, spyware). 3,260 reports, 3,214 after removing exact duplicates.
- **Trace:** all processes merged by timestamp, consecutive identical calls collapsed, first 1,024 events used as model input.
- **Splits:** 70/15/15 by near-duplicate clusters (MinHash), so near copies never straddle train and test.
- **Alert:** score is P(ransomware) at 44 checkpoints. Threshold is chosen on validation traces only, so at most 5% (or 10%) of benign validation traces ever reach it. Alert is the first checkpoint at or above the threshold.
- **Damage (D1):** distinct files first successfully modified (write, rename, delete, copy) before the alert. Ransomware never alerted is charged its full-trace damage.
- **Calibration modes:** benign only (primary), and benign + RAT + spyware (stricter sensitivity check).

## Main results (5% false-alarm budget, 107 test ransomware traces, mean of 5 seeds)

Primary, benign-only calibration:

| Detector | Recall | 90th pct files | Mean files | Non-ransomware flagged |
|---|---|---|---|---|
| Bag-of-APIs | 93.1% | 0 | 81.6 | 30.0% |
| GRU | 74.4% | 19.2 | 108.1 | 25.2% |
| CNN | 76.8% | 19.7 | 98.7 | 25.4% |
| Transformer | 69.2% | 94.9 | 145.4 | 27.0% |

Sensitivity, benign + RAT + spyware calibration:

| Detector | Recall | 90th pct files | Mean files |
|---|---|---|---|
| Bag-of-APIs | 63.7% | 91.9 | 158 |
| GRU | 65.0% | 45.7 | 145 |
| CNN | 63.0% | 77.6 | 147 |
| Transformer | 59.3% | 204.5 | 185 |

Median files modified is 0 for every detector. Confidence intervals overlap heavily, so no clear winner is claimed. Calibration changes the ranking.

## Known limitations

- Models see only the first 1,024 events. Many ransomware traces start damage later, so zero-damage catches are partly a window effect (a 4,096-event rerun is in progress).
- Most of the mean damage comes from missed traces charged full-trace damage.
- A length-and-process-count classifier alone separates classes well on this data (AUC 0.89 capped, ransomware vs benign). A length-only control detector is in progress.
- Classes were collected in different date ranges on one sandbox machine.
- Small test set (107 ransomware traces) and one fixed split.
- Offline replay of recorded traces only. Executables are not analysed.

## Repository layout

```
src/damageaware/     parser, splits, models, evaluation, API
scripts/             audit, data build, training, evaluation, experiments
configs/             default settings, frozen damaging-API list
docs/                project context, decisions, data audit
results/             saved scores, tables, audit, experiment outputs
results/experiments/    threshold check, paired bootstrap, cost split
results/experiments_A/  tie-order flip, raw vs collapsed paths, rebuild verification
frontend/            React demo interface (Vite)
demo_reports/        sample CAPE reports for the demo
tests/               unit and integration tests
roles/               task briefs used during development
```

## Data

The raw CAPE reports (about 83 GB) and the processed traces are **not** in this repository. See `docs/AUDIT.md` for the dataset audit. To rebuild, obtain the EN2025 reports and run the extract and build steps in `scripts/build_data.py` (see `--help`).

## Setup

Windows (PowerShell):

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="src"
$env:PYTHONUTF8="1"
```

Linux or macOS:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

`PYTHONUTF8=1` is needed on Windows: some CAPE reports contain bytes the default text encoding cannot read.

## Usage

Train one detector for one seed:

```
python scripts/run_model.py --model gru --seed 0
```

Models: `bag`, `gru`, `cnn`, `transformer`. Seeds 0 to 4 were used.

Make the result tables:

```
python scripts/evaluate.py --models bag gru cnn transformer
python scripts/evaluate.py --models bag gru cnn transformer --calibrate-on nonransom
```

Threshold check, paired bootstrap and cost split from saved scores:

```
python scripts/experiments_1_2_3.py
```

Run the demo (build the UI first with `npm run build` inside `frontend/`):

```
uvicorn damageaware.api.app:app --port 8000
```

Open http://127.0.0.1:8000. Pages: Live demo (upload a CAPE `report.json`), Trace explorer, Stats. Nothing uploaded is stored.

## Tests

```
pytest tests -q
```

On Windows, `test_end_to_end_on_stub_scores` fails because it clears environment variables and matplotlib cannot find the home folder. This is a test environment issue, not a pipeline fault.

## References

- Gulmez, S., et al. (2024). XRan: Explainable deep learning-based ransomware detection using dynamic analysis. Computers & Security.

## Author

Mahek Singh, Computer Science and Engineering (AI/ML), NGIT.
