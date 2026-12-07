from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
REVERSED = ROOT / "data" / "processed_tierev"
MODELS_DIR = ROOT / "results" / "models"
THRESHOLDS = ROOT / "results" / "experiments" / "thresholds_per_seed.csv"
OUTPUT = ROOT / "results" / "experiments_A" / "tie_order_changes.csv"
MODEL_NAMES = ("bag", "gru", "cnn", "transformer")
SEEDS = range(5)
ALPHAS = (0.05, 0.10)

if sys.flags.utf8_mode != 1:
    raise SystemExit("Set PYTHONUTF8=1 before running this script.")

sys.path.insert(0, str(ROOT / "src"))

try:
    import torch
except (ImportError, OSError) as exc:
    raise SystemExit(f"PyTorch is required for fixed-model rescoring but is missing: {exc}")

from damageaware.contracts import default_checkpoints, load_meta, load_trace
from damageaware.models.registry import MODELS, model_path


def alert_and_damage(
    scores: np.ndarray,
    tau: float,
    checkpoints: np.ndarray,
    damage: np.ndarray,
    total_damage: int,
) -> tuple[int, int]:
    hit = np.asarray(scores) >= np.float32(tau)
    if not hit.any():
        return -1, int(total_damage)
    index = int(hit.argmax())
    seen = min(int(checkpoints[index]), len(damage))
    amount = int(np.asarray(damage[:seen], dtype=np.int64).sum()) if seen else 0
    return int(checkpoints[index]), amount


def validate_models() -> dict[tuple[str, int], Path]:
    paths: dict[tuple[str, int], Path] = {}
    missing: list[str] = []
    for model_name in MODEL_NAMES:
        if model_name not in MODELS:
            raise RuntimeError(f"Model registry does not contain required model {model_name!r}")
        for seed in SEEDS:
            path = Path(model_path(str(MODELS_DIR), model_name, seed))
            paths[(model_name, seed)] = path
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "Missing saved detector file(s); no models were loaded and no output was written:\n"
            + "\n".join(missing)
        )
    return paths


def load_thresholds() -> dict[tuple[str, int, float], float]:
    if not THRESHOLDS.is_file():
        raise FileNotFoundError(f"Missing fixed-threshold file: {THRESHOLDS}")
    table = pd.read_csv(THRESHOLDS)
    required = table[
        (table["calibration_set"] == "benign")
        & table["alpha"].isin(ALPHAS)
        & table["model"].isin(MODEL_NAMES)
        & table["seed"].isin(list(SEEDS))
    ]
    expected = {
        (model_name, seed, alpha)
        for model_name in MODEL_NAMES
        for seed in SEEDS
        for alpha in ALPHAS
    }
    thresholds: dict[tuple[str, int, float], float] = {}
    for row in required.itertuples(index=False):
        key = (str(row.model), int(row.seed), float(row.alpha))
        if key in thresholds:
            raise RuntimeError(f"Duplicate benign threshold row: {key}")
        tau = float(row.tau_recorded)
        if not math.isfinite(tau):
            raise RuntimeError(f"Non-finite tau_recorded for {key}: {tau}")
        thresholds[key] = tau
    if set(thresholds) != expected:
        missing = sorted(expected - set(thresholds))
        extra = sorted(set(thresholds) - expected)
        raise RuntimeError(
            f"Threshold rows do not match required benign calibration rows; "
            f"missing={missing}, extra={extra}"
        )
    return thresholds


def validate_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str], np.ndarray]:
    for path in (PROCESSED, REVERSED):
        if not path.is_dir():
            raise FileNotFoundError(f"Missing processed dataset: {path}")
    original_meta = load_meta(PROCESSED)
    reversed_meta = load_meta(REVERSED)
    original_ids = set(original_meta["sample_id"].astype(str))
    reversed_ids = set(reversed_meta["sample_id"].astype(str))
    if original_ids != reversed_ids:
        raise RuntimeError(
            f"Processed dataset IDs differ: missing reversed={len(original_ids - reversed_ids)}, "
            f"extra reversed={len(reversed_ids - original_ids)}"
        )

    original_test = original_meta[
        (original_meta["split"] == "test")
        & (original_meta["label"] == "ransomware")
    ]
    reversed_test = reversed_meta[
        (reversed_meta["split"] == "test")
        & (reversed_meta["label"] == "ransomware")
    ]
    ransomware_ids = sorted(original_test["sample_id"].astype(str))
    if ransomware_ids != sorted(reversed_test["sample_id"].astype(str)):
        raise RuntimeError("Test ransomware IDs differ between processed datasets")
    if original_test["sample_id"].duplicated().any() or reversed_test["sample_id"].duplicated().any():
        raise RuntimeError("Duplicate test ransomware sample IDs in processed metadata")

    checkpoints = np.asarray(default_checkpoints(), dtype=np.int64)
    return original_meta, reversed_meta, ransomware_ids, checkpoints


def score_dataset(
    detector: Any,
    traces: dict[str, dict[str, np.ndarray]],
    checkpoints: np.ndarray,
) -> dict[str, np.ndarray]:
    scores: dict[str, np.ndarray] = {}
    for sample_id, trace in traces.items():
        scores[sample_id] = np.asarray(
            detector.score_prefixes(trace["tok"], checkpoints), dtype=np.float32
        )
        if scores[sample_id].shape != checkpoints.shape:
            raise RuntimeError(
                f"{sample_id}: detector returned {scores[sample_id].shape}, "
                f"expected {checkpoints.shape}"
            )
    return scores


def main() -> int:
    print(f"PyTorch {torch.__version__}", flush=True)
    model_paths = validate_models()
    thresholds = load_thresholds()
    original_meta, reversed_meta, ransomware_ids, checkpoints = validate_data()
    original_by_id = original_meta.set_index("sample_id")
    reversed_by_id = reversed_meta.set_index("sample_id")
    original_traces = {
        sample_id: load_trace(PROCESSED, sample_id) for sample_id in ransomware_ids
    }
    reversed_traces = {
        sample_id: load_trace(REVERSED, sample_id) for sample_id in ransomware_ids
    }

    rows: list[dict[str, Any]] = []
    for model_name in MODEL_NAMES:
        for seed in SEEDS:
            detector_class = MODELS[model_name]
            detector = detector_class.load(str(model_paths[(model_name, seed)]))
            original_scores = score_dataset(detector, original_traces, checkpoints)
            reversed_scores = score_dataset(detector, reversed_traces, checkpoints)
            for alpha in ALPHAS:
                tau = thresholds[(model_name, seed, alpha)]
                changed_alert = 0
                changed_damage = 0
                either_changed = 0
                for sample_id in ransomware_ids:
                    old_row = original_by_id.loc[sample_id]
                    new_row = reversed_by_id.loc[sample_id]
                    old_alert, old_damage = alert_and_damage(
                        original_scores[sample_id],
                        tau,
                        checkpoints,
                        original_traces[sample_id]["dmg"],
                        int(old_row["total_damage_full"]),
                    )
                    new_alert, new_damage = alert_and_damage(
                        reversed_scores[sample_id],
                        tau,
                        checkpoints,
                        reversed_traces[sample_id]["dmg"],
                        int(new_row["total_damage_full"]),
                    )
                    alert_changed = old_alert != new_alert
                    damage_changed = old_damage != new_damage
                    changed_alert += alert_changed
                    changed_damage += damage_changed
                    either_changed += alert_changed or damage_changed
                rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "alpha": alpha,
                        "n_ransomware_test": len(ransomware_ids),
                        "alert_checkpoint_changed": int(changed_alert),
                        "damage_before_alert_changed": int(changed_damage),
                        "either_changed": int(either_changed),
                    }
                )
            print(
                f"rescored {model_name} seed {seed} on "
                f"{len(ransomware_ids)} ransomware test traces",
                flush=True,
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
