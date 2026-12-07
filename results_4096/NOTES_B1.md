# B1: Configurable event window and 4,096-event data

## Changes

- Added `n_cap` to the shared checkpoint schedule while retaining 1,024 as the default. Model validation cuts now use the dataset cap; the Transformer positional embedding is sized from that cap and saved models retain it.
- Made the bag, GRU, CNN, Transformer, and LenProc training/validation paths read the cap from dataset metadata. `run_model.py` and `evaluate.py` already use `n_cap` from the selected config, so they needed no changes.
- Added `configs/cap4096.yaml` and the opt-in `--extend-cap` build path. The path uses the existing processed dataset as its metadata, split, and vocabulary template, rebuilds traces from compact records, and checks full-trace damage before writing.
- Added `scripts/verify_4096.py` to check IDs/order, labels, splits, vocabulary, trace metadata lengths, prefix identity, and late-window damage.
- Added focused checkpoint/Transformer regression tests.
- The CNN scorer's local convolution window is unrelated to the total event cap, so it remains unchanged.

## Build and verification

The configured checkpoint schedule includes 4,096. The user clarified that the endpoint should be included; the generated and tested schedule contains 140 checkpoints.

Build output: 3,214 traces, vocabulary size 304, cap 4,096. IDs, labels, splits, and vocabulary were copied from the original processed dataset without recomputing splits or vocabulary.

Verification output:

- First-1,024 token/damage prefix mismatches: 0 of 3,214.
- Longer than 1,024 events: 2,660 of 3,214 (82.7629%).
- At least one damaging event in events 1,025-4,096: 1,454 of 3,214 (45.2396%).
- Metadata `n_events` matched each trace length; the verification also confirmed matching labels/splits, vocabulary, and sample order.

No model was trained or evaluated on the 4,096-event dataset. The requested `test_models.py` suite performs its normal smoke-fit checks on generated stub data only.

## Tests and checks

- `tests/test_models.py` and `tests/test_eval.py` together: 14 passed, 1 failed. The only failure was `test_end_to_end_on_stub_scores`: its evaluator subprocess could not import `matplotlib` (`ModuleNotFoundError`). This is an environment/dependency issue; no dependency was installed and the unrelated test/evaluator behavior was not changed.
- `tests/test_contracts.py`: 6 passed. The cap-specific schedule check reported 140 checkpoints ending at 4,096.
- Pylance found no syntax errors in the changed Python source checked and confirmed the existing `val_cuts` call sites are compatible. Its test-file diagnostics were unresolved `make_stub_data` imports in `test_contracts.py` and `test_models.py`, plus an unused `np` import in `test_contracts.py`; pytest collected and ran the tests.
- `git status --short -- data\processed results` showed no changes. The build wrote only to `data\processed_4096`; no files under `D:\XRan` were accessed. No model training, model evaluation, commit, or push was performed.

## Commands

Run in PowerShell from the repository root:

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe scripts\build_data.py build --interim D:\XRan_compact --processed-data-dir data\processed --out data\processed_4096 --config configs\cap4096.yaml --extend-cap
.\.venv\Scripts\python.exe scripts\verify_4096.py --old-dir data\processed --new-dir data\processed_4096
.\.venv\Scripts\python.exe -m pytest -q tests\test_models.py tests\test_eval.py
.\.venv\Scripts\python.exe -m pytest -q tests\test_contracts.py
.\.venv\Scripts\python.exe -c "from damageaware.contracts import default_checkpoints; c=default_checkpoints(4096); print('4096 checkpoint count:', len(c), 'last:', c[-1])"
.\.venv\Scripts\python.exe -c "import sys, torch, sklearn, numpy, pandas; print('Python', sys.version.split()[0]); print('PyTorch', torch.__version__); print('scikit-learn', sklearn.__version__); print('numpy', numpy.__version__); print('pandas', pandas.__version__)"
.\.venv\Scripts\python.exe scripts\build_data.py build --help
```

## Software versions

- Python 3.12.6
- PyTorch 2.15.0+cpu
- scikit-learn 1.9.1
- NumPy 2.5.5
- pandas 3.1.1

## Problems found

- The requested checkpoint count conflicted with including the 4,096 endpoint. The user clarified that the endpoint should be included; the resulting schedule has 140 checkpoints.
- The end-to-end evaluator test remains blocked in this `.venv` by missing `matplotlib`; the other tests in the requested combined run passed.
