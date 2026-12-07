from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
COMPACT_ROOT = Path(r"D:\XRan_compact")
RAW_ROOT = Path(r"D:\XRan")
PROCESSED = ROOT / "data" / "processed"
OUTPUT_FILES = (
    "baseline_comparison.csv",
    "tie_order_model_free.csv",
    "raw_vs_collapsed_paths.csv",
)

if sys.flags.utf8_mode != 1:
    raise SystemExit("Set PYTHONUTF8=1 before running this script.")

sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from damageaware import parse as parse_module
from damageaware.contracts import LABELS, N_CAP


def load_experiment_module() -> ModuleType:
    path = ROOT / "results" / "experiments_A" / "run_experiments_A.py"
    spec = importlib.util.spec_from_file_location("experiment_a", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load experiment driver: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def merge_order_desc(rec: dict[str, Any]) -> dict[str, Any]:
    processes = rec["procs"]
    lengths = [proc["n"] for proc in processes]
    count = sum(lengths)

    def concatenate(key: str, dtype: Any) -> np.ndarray:
        if not count:
            return np.zeros(0, dtype=dtype)
        return np.concatenate([np.asarray(proc[key], dtype=dtype) for proc in processes])

    timestamps = concatenate("ts", np.int64)
    process_ids = np.repeat(
        [
            proc["process_id"] if isinstance(proc["process_id"], int) else -1
            for proc in processes
        ],
        lengths,
    ).astype(np.int64)
    bad_timestamps = bool((timestamps < 0).any()) or any(
        len(proc["ts"]) > 1
        and bool((np.diff(np.asarray(proc["ts"])) < 0).any())
        for proc in processes
    )
    if bad_timestamps:
        order = np.arange(count)
    else:
        order = np.lexsort((np.arange(count), -process_ids, timestamps))

    process_indexes = np.repeat(np.arange(len(processes)), lengths)
    call_indexes = (
        np.concatenate([np.arange(length) for length in lengths])
        if count
        else np.zeros(0, np.int64)
    )

    def ordered(values: np.ndarray) -> np.ndarray:
        return values[order]

    return {
        "order": order,
        "bad_ts": bad_timestamps,
        "ts": ordered(timestamps),
        "proc": ordered(process_indexes),
        "call": ordered(call_indexes),
        "api": ordered(concatenate("api", np.int32)),
        "cat": ordered(concatenate("cat", np.int32)),
        "st": ordered(concatenate("st", np.int8)),
        "rep": ordered(concatenate("rep", np.int64)),
    }


def compact_report_paths(compact_root: Path) -> dict[str, dict[str, Path]]:
    sources: dict[str, dict[str, Path]] = {}
    for label in LABELS:
        class_dir = compact_root / label
        manifest_path = class_dir / "_manifest.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing compact manifest: {manifest_path}")
        manifest = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        invalid = [row for row in manifest if row["status"] != "ok"]
        if invalid:
            raise RuntimeError(
                f"{label}: manifest has non-ok records: "
                f"{[(row['id'], row['status']) for row in invalid[:5]]}"
            )
        sources[label] = {
            path.name[:-8]: path for path in class_dir.glob("*.json.gz")
        }
        print(
            f"{label}: {len(sources[label])} compact records from {class_dir}",
            flush=True,
        )
    return sources


def install_runtime_patches(
    experiment: ModuleType,
    compact_root: Path,
    output_dir: Path,
    reversed_dir: Path,
    capture_csvs: dict[str, bytes] | None = None,
) -> None:
    original_build_trace = experiment.build_trace
    original_check_baseline = experiment.check_baseline
    original_save_reversed = experiment.save_reversed_dataset
    compact_context: dict[str, Any] = {
        "sample_id": None,
        "baseline": {},
        "changes": defaultdict(
            lambda: {
                "n_samples": 0,
                "token_sequence_changed": 0,
                "damage_array_changed": 0,
            }
        ),
    }
    vocab = experiment.vocab_map()
    metadata = experiment.load_meta(PROCESSED).set_index("sample_id")

    experiment.OUT = output_dir
    experiment.PROCESSED = PROCESSED
    experiment.REVERSED = reversed_dir
    experiment.report_paths = lambda _raw_root: compact_report_paths(compact_root)
    experiment.check_raw_layout = lambda _raw_root, _meta, _sources: None
    def load_compact_with_context(path: Path) -> dict[str, Any]:
        compact_context["sample_id"] = Path(path).name[:-8]
        return parse_module.load_compact(path)

    experiment.extract_compact = load_compact_with_context

    def build_trace_with_tie(
        rec: dict[str, Any],
        rules: dict[str, Any],
        n_cap: int = N_CAP,
        tie_order: str | None = None,
    ) -> tuple[list[str], np.ndarray, int, int, int, int]:
        if tie_order is None:
            result = original_build_trace(rec, rules, n_cap)
            sample_id = compact_context["sample_id"]
            if sample_id is not None:
                compact_context["baseline"][sample_id] = (
                    np.asarray([vocab.get(name, 1) for name in result[0]], dtype=np.int32),
                    np.asarray(result[1], dtype=np.int32),
                )
            return result
        if tie_order != "desc":
            raise ValueError(f"Unsupported tie order: {tie_order}")
        original_merge_order = parse_module.merge_order
        parse_module.merge_order = merge_order_desc
        try:
            result = original_build_trace(rec, rules, n_cap)
        finally:
            parse_module.merge_order = original_merge_order
        sample_id = compact_context["sample_id"]
        if sample_id is not None:
            baseline_tokens, baseline_damage = compact_context["baseline"].pop(sample_id)
            reversed_tokens = np.asarray(
                [vocab.get(name, 1) for name in result[0]], dtype=np.int32
            )
            sample = metadata.loc[sample_id]
            counts = compact_context["changes"][(sample.label, sample.split)]
            counts["n_samples"] += 1
            counts["token_sequence_changed"] += not np.array_equal(
                baseline_tokens, reversed_tokens
            )
            counts["damage_array_changed"] += not np.array_equal(
                baseline_damage, np.asarray(result[1], dtype=np.int32)
            )
        return result

    def check_baseline_capped(
        sid: str,
        label: str,
        split: str,
        result: tuple[Any, ...],
        vocab: dict[str, int],
        meta_row: Any,
        saved: dict[str, np.ndarray],
    ) -> tuple[dict[str, Any], np.ndarray]:
        row, rebuilt_tokens = original_check_baseline(
            sid, label, split, result, vocab, meta_row, saved
        )
        row["event_count_matches"] = len(result[0]) == int(meta_row.n_events)
        return row, rebuilt_tokens

    def save_reversed_capped(
        meta: Any, extra: Any, records: dict[str, tuple[Any, ...]], vocab: dict[str, int]
    ) -> Any:
        if capture_csvs is not None:
            result = meta.copy()
            result["n_events"] = [len(records[sid][0]) for sid in result.sample_id]
            result["total_damage_full"] = [
                int(records[sid][2]) for sid in result.sample_id
            ]
            return result
        result = original_save_reversed(meta, extra, records, vocab)
        result["n_events"] = [len(records[sid][0]) for sid in result.sample_id]
        result.to_csv(reversed_dir / "meta.csv", index=False)
        return result

    experiment.build_trace = build_trace_with_tie
    experiment.check_baseline = check_baseline_capped
    experiment.save_reversed_dataset = save_reversed_capped
    experiment.score_reversed = lambda *_args, **_kwargs: None
    experiment.write_notes = lambda *_args, **_kwargs: None
    experiment._compact_phase_class_changes = compact_context["changes"]

    if capture_csvs is not None:
        original_to_csv = experiment.pd.DataFrame.to_csv

        def capture_to_csv(
            frame: Any, path_or_buf: Any = None, *args: Any, **kwargs: Any
        ) -> Any:
            if (
                isinstance(path_or_buf, (str, Path))
                and Path(path_or_buf).name in OUTPUT_FILES
                and Path(path_or_buf).parent.resolve() == output_dir.resolve()
            ):
                buffer = io.StringIO(newline="")
                original_to_csv(frame, buffer, *args, **kwargs)
                capture_csvs[Path(path_or_buf).name] = buffer.getvalue().encode("utf-8")
                return None
            return original_to_csv(frame, path_or_buf, *args, **kwargs)

        experiment.pd.DataFrame.to_csv = capture_to_csv


def run_phase(
    compact_root: Path,
    output_dir: Path,
    reversed_dir: Path,
    capture_csvs: dict[str, bytes] | None = None,
) -> ModuleType:
    experiment = load_experiment_module()
    install_runtime_patches(
        experiment, compact_root, output_dir, reversed_dir, capture_csvs
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_argv = sys.argv
    sys.argv = [
        str(ROOT / "results" / "experiments_A" / "run_experiments_A.py"),
        "--raw-root",
        str(RAW_ROOT),
        "--phase",
        "all",
    ]
    try:
        experiment.main()
    finally:
        sys.argv = previous_argv
    return experiment


def class_change_report(experiment: ModuleType) -> dict[str, Any]:
    changes = experiment._compact_phase_class_changes
    report = {}
    for (label, split), counts in sorted(changes.items()):
        report[f"{label}/{split}"] = dict(counts)
    return report


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def verify_existing_outputs() -> int:
    output_dir = ROOT / "results" / "experiments_A"
    captured: dict[str, bytes] = {}
    experiment = run_phase(
        COMPACT_ROOT,
        output_dir,
        ROOT / "data" / "processed_tierev",
        captured,
    )
    comparisons = {}
    for name in OUTPUT_FILES:
        existing = output_dir / name
        if name not in captured or not existing.is_file():
            raise RuntimeError(f"Missing generated or existing output CSV: {name}")
        expected_hash = hashlib.sha256(existing.read_bytes()).hexdigest().upper()
        generated_hash = sha256_bytes(captured[name])
        comparisons[name] = {
            "existing_sha256": expected_hash,
            "rerun_sha256": generated_hash,
            "identical": expected_hash == generated_hash,
        }
    result = {"identical": all(row["identical"] for row in comparisons.values()), "csvs": comparisons}
    result["tie_order_changes_by_class_split"] = class_change_report(experiment)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["identical"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild Experiment A outputs from compact records only."
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Recompute CSVs in memory and compare hashes without overwriting outputs.",
    )
    parser.add_argument("--compact-root", type=Path, default=COMPACT_ROOT)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "experiments_A"
    )
    parser.add_argument(
        "--reversed-dir", type=Path, default=ROOT / "data" / "processed_tierev"
    )
    args = parser.parse_args()

    if args.verify_existing:
        if args.compact_root != COMPACT_ROOT:
            raise SystemExit("--verify-existing uses the verified D:\\XRan_compact root.")
        return verify_existing_outputs()

    for name in OUTPUT_FILES:
        if (args.output_dir / name).exists():
            raise FileExistsError(
                f"Refusing to overwrite {args.output_dir / name}; "
                "use --verify-existing to compare hashes."
            )
    start = time.perf_counter()
    experiment = run_phase(args.compact_root, args.output_dir, args.reversed_dir)
    print(
        json.dumps(
            {"tie_order_changes_by_class_split": class_change_report(experiment)},
            indent=2,
        ),
        flush=True,
    )
    print(f"Completed compact phase in {time.perf_counter() - start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
