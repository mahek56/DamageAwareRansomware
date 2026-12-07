import argparse
import csv
import importlib.metadata
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from damageaware.contracts import LABELS, N_CAP, default_checkpoints, load_meta, load_trace
from damageaware.models.registry import MODELS, model_path
from damageaware.parse import (
    build_trace,
    collapse_index,
    damage_path,
    extract_compact,
    load_damage_rules,
    merge_order,
)

OUT = ROOT / "results" / "experiments_A"
PROCESSED = ROOT / "data" / "processed"
REVERSED = ROOT / "data" / "processed_tierev"
CLASSES = {
    "benign": ROOT.parent / "XRan" / "benign",
    "ransomware": ROOT.parent / "XRan" / "ransomware" / "ransomware",
    "rat": ROOT.parent / "XRan" / "rat" / "rat",
    "spyware": ROOT.parent / "XRan" / "spyware" / "spyware",
}


def report_paths(raw_root):
    sources = {}
    for label, configured in CLASSES.items():
        src = raw_root / label
        nested = src / label
        if nested.is_dir():
            src = nested
        dirs = sorted(p for p in src.iterdir() if p.is_dir())
        paths = {p.name: p / "report.json" for p in dirs if (p / "report.json").is_file()}
        if len(paths) != len(dirs):
            raise RuntimeError(f"{label}: builder expects report.json directly under each hash folder in {src}")
        sources[label] = paths
        print(f"{label}: {len(paths)} report.json files at {src}", flush=True)
    return sources


def check_raw_layout(raw_root, meta, sources):
    for row in meta.itertuples(index=False):
        label = row.label
        if row.sample_id not in sources[label]:
            raise RuntimeError(f"missing raw report for processed sample {row.sample_id} ({label})")
    for label in LABELS:
        if not (raw_root / label).is_dir():
            raise RuntimeError(f"missing expected class folder: {raw_root / label}")


def vocab_map():
    with open(PROCESSED / "vocab.json", encoding="utf-8") as f:
        return json.load(f)


def check_baseline(sid, label, split, result, vocab, meta_row, saved):
    names, dmg, total, n_events, _, _ = result
    rebuilt_tok = np.asarray([vocab.get(name, 1) for name in names], dtype=np.int32)
    tok_equal = np.array_equal(rebuilt_tok, saved["tok"])
    dmg_equal = np.array_equal(np.asarray(dmg, dtype=np.int32), saved["dmg"])
    total_equal = int(total) == int(meta_row.total_damage_full)
    events_equal = int(n_events) == int(meta_row.n_events)
    return {
        "sample_id": sid,
        "label": label,
        "split": split,
        "token_arrays_match": tok_equal,
        "damage_arrays_match": dmg_equal,
        "full_damage_matches": total_equal,
        "event_count_matches": events_equal,
        "processed_events": int(meta_row.n_events),
        "rebuilt_events": int(n_events),
        "processed_full_damage": int(meta_row.total_damage_full),
        "rebuilt_full_damage": int(total),
    }, rebuilt_tok


def merged_path_counts(rec, rules, n_cap=N_CAP):
    merged = merge_order(rec)
    event_index, starts = collapse_index(merged)
    lengths = [p["n"] for p in rec["procs"]]
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    raw_position = np.empty(len(merged["order"]), dtype=np.int64)
    raw_position[merged["order"]] = np.arange(len(merged["order"]))
    first_event = {}
    raw_full, raw_in_cap = set(), set()

    for proc_index, proc in enumerate(rec["procs"]):
        for call_index, args in proc["fs"].items():
            if proc["st"][call_index] != 1:
                continue
            api = rec["apis"][proc["api"][call_index]]
            path = damage_path(api, args, rules)
            if path is None:
                continue
            key = path.lower()
            event = int(event_index[raw_position[offsets[proc_index] + call_index]])
            raw_full.add(key)
            if event < n_cap:
                raw_in_cap.add(key)
            if key not in first_event or event < first_event[key]:
                first_event[key] = event

    collapsed_full = set(first_event)
    collapsed_in_cap = {path for path, event in first_event.items() if event < n_cap}
    return len(raw_full), len(collapsed_full), len(raw_in_cap), len(collapsed_in_cap)


def save_reversed_dataset(meta, extra, records, vocab):
    if REVERSED.exists():
        info_path = REVERSED / "build_info.json"
        if not info_path.is_file():
            raise RuntimeError(f"refusing to overwrite existing data directory {REVERSED}")
        with open(info_path, encoding="utf-8") as f:
            if json.load(f).get("experiment") != "tie_order_desc":
                raise RuntimeError(f"refusing to overwrite unrelated data directory {REVERSED}")
    REVERSED.mkdir(parents=True, exist_ok=True)
    (REVERSED / "traces").mkdir(exist_ok=True)

    meta_out = meta.copy()
    extra_out = extra.copy()
    updated = {sid: result for sid, result in records.items()}
    meta_out["n_events"] = [int(updated[sid][3]) for sid in meta_out.sample_id]
    meta_out["total_damage_full"] = [int(updated[sid][2]) for sid in meta_out.sample_id]
    extra_out["n_events_full"] = [int(updated[sid][3]) for sid in extra_out.sample_id]

    for sid, (names, dmg, _, _, _, _) in records.items():
        tok = np.asarray([vocab.get(name, 1) for name in names], dtype=np.int32)
        np.savez(REVERSED / "traces" / f"{sid}.npz", tok=tok, dmg=np.asarray(dmg, dtype=np.int32))

    meta_out.to_csv(REVERSED / "meta.csv", index=False)
    extra_out.to_csv(REVERSED / "meta_extra.csv", index=False)
    for filename in ("vocab.json", "checkpoints.json"):
        shutil.copy2(PROCESSED / filename, REVERSED / filename)
    with open(PROCESSED / "build_info.json", encoding="utf-8") as f:
        build_info = json.load(f)
    build_info["experiment"] = "tie_order_desc"
    build_info["tie_order"] = "desc"
    with open(REVERSED / "build_info.json", "w", encoding="utf-8") as f:
        json.dump(build_info, f, indent=1)
    return meta_out


def alert_and_damage(scores, tau, checkpoints, dmg, total):
    hit = np.asarray(scores) >= np.float32(tau)
    if not hit.any():
        return -1, int(total)
    index = int(hit.argmax())
    seen = min(int(checkpoints[index]), len(dmg))
    damage = int(np.asarray(dmg[:seen], dtype=np.int64).sum()) if seen else 0
    return int(checkpoints[index]), damage


def score_reversed(meta_reversed, meta_original):
    thresholds = pd.read_csv(ROOT / "results" / "experiments" / "thresholds_per_seed.csv")
    thresholds = thresholds[thresholds.calibration_set == "benign"]
    expected = {(model, seed, alpha) for model in MODELS for seed in range(5) for alpha in (0.05, 0.10)}
    threshold_rows = {}
    for row in thresholds.itertuples(index=False):
        key = (row.model, int(row.seed), float(row.alpha))
        if key in threshold_rows:
            raise RuntimeError(f"duplicate threshold row {key}")
        threshold_rows[key] = float(row.tau_recorded)
    if set(threshold_rows) != expected:
        raise RuntimeError("threshold file does not contain exactly the required model/seed/alpha benign rows")

    cps = np.asarray(default_checkpoints(), dtype=np.int64)
    original_by_id = meta_original.set_index("sample_id")
    reversed_by_id = meta_reversed.set_index("sample_id")
    ransomware_ids = meta_original[
        (meta_original.split == "test") & (meta_original.label == "ransomware")
    ].sample_id.tolist()
    rows = []

    for model in MODELS:
        for seed in range(5):
            original_score_file = ROOT / "results" / "scores" / f"{model}_test_seed{seed}.npz"
            original_scores = np.load(original_score_file, allow_pickle=False)
            ids = original_scores["sample_ids"].astype(str).tolist()
            if set(ids) != set(meta_original[meta_original.split == "test"].sample_id):
                raise RuntimeError(f"saved {model} seed {seed} test IDs do not match processed metadata")
            score_by_id = {sid: original_scores["scores"][i] for i, sid in enumerate(ids)}
            detector = MODELS[model].load(model_path(str(ROOT / "results" / "models"), model, seed))
            rescored = {}
            for sid in ransomware_ids:
                tok = load_trace(REVERSED, sid)["tok"]
                rescored[sid] = detector.score_prefixes(tok, cps)
            np.savez(
                OUT / "reversed_scores" / f"{model}_test_seed{seed}.npz",
                sample_ids=np.asarray(ransomware_ids),
                checkpoints=cps,
                scores=np.asarray([rescored[sid] for sid in ransomware_ids], dtype=np.float32),
            )
            for alpha in (0.05, 0.10):
                tau = threshold_rows[(model, seed, alpha)]
                changed_alert = changed_damage = either_changed = 0
                for sid in ransomware_ids:
                    old_dmg = load_trace(PROCESSED, sid)["dmg"]
                    new_dmg = load_trace(REVERSED, sid)["dmg"]
                    old_row, new_row = original_by_id.loc[sid], reversed_by_id.loc[sid]
                    old_alert, old_damage = alert_and_damage(
                        score_by_id[sid], tau, cps, old_dmg, old_row.total_damage_full
                    )
                    new_alert, new_damage = alert_and_damage(
                        rescored[sid], tau, cps, new_dmg, new_row.total_damage_full
                    )
                    changed_alert += old_alert != new_alert
                    changed_damage += old_damage != new_damage
                    either_changed += old_alert != new_alert or old_damage != new_damage
                rows.append({
                    "model": model,
                    "seed": seed,
                    "alpha": alpha,
                    "n_ransomware_test": len(ransomware_ids),
                    "alert_checkpoint_changed": int(changed_alert),
                    "damage_before_alert_changed": int(changed_damage),
                    "either_changed": int(either_changed),
                })
            print(f"rescored {model} seed {seed} on {len(ransomware_ids)} ransomware test traces", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "tie_order_changes.csv", index=False)


def write_notes(commands, model_free, path_counts):
    versions = {
        "Python": sys.version.split()[0],
        "PyTorch": importlib.metadata.version("torch"),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    diff_full = [r for r in path_counts if r["differs_full"]]
    diff_cap = [r for r in path_counts if r["differs_in_cap"]]
    any_diff = [r for r in path_counts if r["differs_full"] or r["differs_in_cap"]]
    max_diff = max(
        [abs(r["raw_paths_full"] - r["collapsed_paths_full"]) for r in path_counts]
        + [abs(r["raw_paths_in_cap"] - r["collapsed_paths_in_cap"]) for r in path_counts]
    )
    free_totals = {
        col: int(sum(r[col] for r in model_free))
        for col in ("token_sequence_changed", "damage_array_changed", "full_total_damage_changed")
    }
    lines = [
        "# Experiment A notes",
        "",
        "## Results",
        f"- Tie-order model-free changes across ransomware traces: {free_totals}.",
        f"- Raw/collapsed path counts differ on {len(diff_full)} traces in the full trace and {len(diff_cap)} traces in the model cap; {len(any_diff)} traces differ in either comparison.",
        f"- Among differing traces: {sum(r['label'] == 'ransomware' for r in any_diff)} ransomware traces; largest absolute count difference: {max_diff}.",
        "- `raw_paths_in_cap` uses successful raw calls mapped to the first 1,024 collapsed events, so the comparison uses the same event window as the model.",
        "- `build_trace` examines every successful underlying call, maps it to its collapsed event, and records the earliest event for each case-insensitive path. Therefore consecutive same-process/same-API calls touching different paths are both retained in D1 counts.",
        "",
        "## Versions",
    ]
    lines.extend(f"- {name}: {version}" for name, version in versions.items())
    lines.extend(["", "## Commands", *[f"- `{command}`" for command in commands], "", "## Problems"])
    lines.append("- Full baseline pytest had one failure in `test_end_to_end_on_stub_scores`: the spawned test subprocess receives a restricted environment without a home directory, causing Matplotlib `Path.home()` to raise; 27 other tests passed.")
    lines.append("- The raw CAPE folder layout matched the builder after selecting the class-named inner folder for ransomware, rat, and spyware; benign reports were directly under `D:\\XRan\\benign`.")
    (OUT / "NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--phase", choices=("baseline", "all"), required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    raw_root = args.raw_root.resolve()
    meta = load_meta(PROCESSED)
    sources = report_paths(raw_root)
    check_raw_layout(raw_root, meta, sources)
    rules = load_damage_rules(ROOT / "configs" / "damaging_apis.yaml")
    if rules["status"] != "frozen":
        raise RuntimeError("damage rules are not frozen")
    vocab = vocab_map()
    meta_index = meta.set_index("sample_id")
    baseline_rows, variant_records, free_rows, path_rows = [], {}, [], []
    started = time.time()
    meta_extra = pd.read_csv(PROCESSED / "meta_extra.csv").set_index("sample_id")

    for index, row in enumerate(meta.itertuples(index=False), 1):
        sid, label = row.sample_id, row.label
        report = sources[label][sid]
        rec = extract_compact(report)
        result = build_trace(rec, rules, N_CAP)
        saved = load_trace(PROCESSED, sid)
        baseline, rebuilt_tok = check_baseline(
            sid, label, row.split, result, vocab, row, saved
        )
        baseline_rows.append(baseline)
        if args.phase == "all":
            reversed_result = build_trace(rec, rules, N_CAP, tie_order="desc")
            variant_records[sid] = reversed_result
            if label == "ransomware":
                free_rows.append({
                    "sample_id": sid,
                    "split": row.split,
                    "token_sequence_changed": int(not np.array_equal(
                        rebuilt_tok,
                        np.asarray([vocab.get(name, 1) for name in reversed_result[0]], dtype=np.int32),
                    )),
                    "damage_array_changed": int(not np.array_equal(
                        np.asarray(result[1], dtype=np.int32),
                        np.asarray(reversed_result[1], dtype=np.int32),
                    )),
                    "full_total_damage_changed": int(int(result[2]) != int(reversed_result[2])),
                })
            raw_full, collapsed_full, raw_cap, collapsed_cap = merged_path_counts(rec, rules)
            path_rows.append({
                "sample_id": sid,
                "label": label,
                "split": row.split,
                "raw_paths_full": raw_full,
                "collapsed_paths_full": collapsed_full,
                "raw_paths_in_cap": raw_cap,
                "collapsed_paths_in_cap": collapsed_cap,
                "differs_full": raw_full != collapsed_full,
                "differs_in_cap": raw_cap != collapsed_cap,
            })
        if index % 250 == 0:
            print(f"checked {index}/{len(meta)} reports in {time.time() - started:.0f}s", flush=True)

    baseline_frame = pd.DataFrame(baseline_rows)
    baseline_frame.to_csv(OUT / "baseline_comparison.csv", index=False)
    mismatches = baseline_frame[
        ~baseline_frame[[
            "token_arrays_match", "damage_arrays_match", "full_damage_matches", "event_count_matches"
        ]].all(axis=1)
    ]
    if len(mismatches):
        print(mismatches.to_string(index=False), file=sys.stderr)
        raise SystemExit(f"baseline mismatch in {len(mismatches)} processed traces; stopping")
    print(f"default parser matches all {len(meta)} processed traces", flush=True)
    if args.phase == "baseline":
        return

    OUT.mkdir(parents=True, exist_ok=True)
    original_meta = meta.copy()
    extra = meta_extra.reset_index()
    reversed_meta = save_reversed_dataset(meta, extra, variant_records, vocab)
    counts = []
    for split in ("train", "val", "test"):
        items = [r for r in free_rows if r["split"] == split]
        counts.append({
            "split": split,
            "n_ransomware": len(items),
            "token_sequence_changed": sum(r["token_sequence_changed"] for r in items),
            "damage_array_changed": sum(r["damage_array_changed"] for r in items),
            "full_total_damage_changed": sum(r["full_total_damage_changed"] for r in items),
        })
    counts.append({
        "split": "all",
        "n_ransomware": len(free_rows),
        "token_sequence_changed": sum(r["token_sequence_changed"] for r in free_rows),
        "damage_array_changed": sum(r["damage_array_changed"] for r in free_rows),
        "full_total_damage_changed": sum(r["full_total_damage_changed"] for r in free_rows),
    })
    pd.DataFrame(counts).to_csv(OUT / "tie_order_model_free.csv", index=False)
    pd.DataFrame(path_rows).to_csv(OUT / "raw_vs_collapsed_paths.csv", index=False)
    (OUT / "reversed_scores").mkdir(exist_ok=True)
    score_reversed(reversed_meta, original_meta)
    commands = [
        "PYTHONPATH=src pytest tests -q (baseline and after changes)",
        "PYTHONPATH=src .venv\\Scripts\\python.exe scripts\\build_data.py --help",
        "PYTHONPATH=src .venv\\Scripts\\python.exe results\\experiments_A\\run_experiments_A.py --raw-root D:\\XRan --phase baseline",
        "PYTHONPATH=src .venv\\Scripts\\python.exe results\\experiments_A\\run_experiments_A.py --raw-root D:\\XRan --phase all",
    ]
    write_notes(commands, counts, path_rows)
    print("wrote Experiment A outputs to results/experiments_A", flush=True)


if __name__ == "__main__":
    main()
