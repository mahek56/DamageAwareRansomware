# LenProc experiment notes

## Inputs and outputs

- Read compact records from `D:\XRan_compact` and existing processed metadata/traces from `data/processed`.
- Did not access `D:\XRan`.
- Wrote new features only to `data/processed_lenproc/` and new scores, models, tables, and figures only to `results_lenproc/`.
- The builder produced 3,214 sample rows, 44 checkpoints, and two requested features per checkpoint; its final-checkpoint event-count check passed for every trace.
- The feature archive stores the requested `(traces, checkpoints, 2)` `features` array keyed by `sample_ids`. It also stores per-event cumulative process counts in `prefix_n_procs` so the model can use the same arbitrary random prefix cuts as Bag without approximating counts between checkpoints.
- LenProc input columns are `n_events` and distinct process IDs, transformed by `log1p` then standardized using train prefixes only. The selected `C` and validation loss are recorded in each seed log.

## Problems and caveats found

- The baseline `pytest tests -q` command did not reach test execution: collection failed because this `.venv` lacks `httpx2`, required by the installed `starlette.testclient`. Pytest itself is present. No package was installed and the unrelated API test/environment issue was not changed. This differs from the baseline failure described in the task prompt.
- The evaluator initially could not import `matplotlib`, which is only needed to render figures. Added `--no-plots` (default off) and ran the requested CSV evaluation with it; the existing plotting behavior remains the default. No package was installed.
- The first focused LenProc test exposed object-typed `sample_ids`, which cannot be loaded with `allow_pickle=False`. The writer and test fixture were changed to store Unicode string arrays; the focused tests then passed.
- `.gitignore` already had an unrelated working-tree modification at task start; it was left untouched.
- The older `docs/PROJECT_CONTEXT.md` and `docs/DECISIONS.md` descriptions do not match the current five-seed configuration and four existing detector outputs. Those frozen documents were not edited.
- In the comparison CSV, FPR values are repeated for the `all` and `damaging` rows because FPR is computed on the same non-ransomware test populations, independent of the ransomware damage subset.
- The feature diagnostics found that 2,661 traces saturate at the final event cap. For each seed, validation maximum scores had 127 repeated benign entries and 345 repeated non-ransomware entries. Ransomware damage metrics and benign FPR are identical at the two alpha budgets and both calibrations; non-ransomware FPR varies by calibration and is retained in the tables.
- The detector selected the lowest candidate C in every seed and showed weak validation-prefix macro-F1 (about 0.23) and test recall (about 0.26), with about 0.74 never caught. These are poor but valid control results and remain in the tables.
- Full-suite validation before and after the change stopped at `tests/test_api.py` collection for missing `httpx2`. Excluding that file, 20 tests passed and the existing `test_end_to_end_on_stub_scores` failed because its default plotting path needs missing `matplotlib`; it does not pass the new opt-in `--no-plots` flag. This environment failure was not changed. The new LenProc tests passed.

## Runtime versions

- Python: 3.12.6
- PyTorch: 2.15.0+cpu
- scikit-learn: 1.9.1
- NumPy: 2.5.5
- pandas: 3.1.1

## Commands

PowerShell environment:

```powershell
$env:PYTHONPATH='src'; $env:PYTHONUTF8='1'
```

Feature generation:

```powershell
.\.venv\Scripts\python.exe scripts\build_data.py build --build-lenproc --interim 'D:\XRan_compact' --processed-data-dir 'data\processed' --lenproc-out 'data\processed_lenproc'
```

Five seeds:

```powershell
foreach ($seed in 0..4) {
    .\.venv\Scripts\python.exe scripts\run_model.py --model lenproc --data-dir data\processed --seed $seed --features-file data\processed_lenproc\lenproc_features.npz --out results_lenproc\scores --models-dir results_lenproc\models
    if ($LASTEXITCODE -ne 0) { throw "LenProc training failed for seed $seed" }
}
```

Evaluation and comparison:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py --data-dir data\processed --models lenproc --alphas 0.05 0.10 --seeds 0 1 2 3 4 --scores-dir results_lenproc\scores --out-dir results_lenproc --calibrate-on benign --no-plots
.\.venv\Scripts\python.exe scripts\evaluate.py --data-dir data\processed --models lenproc --alphas 0.05 0.10 --seeds 0 1 2 3 4 --scores-dir results_lenproc\scores --out-dir results_lenproc --calibrate-on nonransom --no-plots
.\.venv\Scripts\python.exe scripts\compare_lenproc.py --baseline-dir results --lenproc-dir results_lenproc --data-dir data\processed --features-file data\processed_lenproc\lenproc_features.npz
```

Validation commands:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests/test_api.py -q
.\.venv\Scripts\python.exe -m pytest tests\test_lenproc.py -q
```
