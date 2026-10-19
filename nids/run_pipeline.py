#!/usr/bin/env python3
"""
run_pipeline.py — one command from a labeled CSV to comparison figures.

  preprocess  ->  train (edge, bipartite, node)  ->  evaluate (x3)  ->  figures

Put this file in nids/ (next to trafficgen_nidmk1.py and netgenfeature_schema.py).

Usage:
  python run_pipeline.py                                   # default CSV + prefix
  python run_pipeline.py ../netgen/groundtruth/labeled_dataset.csv
  python run_pipeline.py new_data.csv --prefix run2        # new dataset, new outputs
  python run_pipeline.py --start eval                      # re-run from a later stage
  python run_pipeline.py --dry-run                         # print commands only

Stages (in order): prep, train, eval, compare.   --start picks where to begin.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT   = Path(__file__).resolve().parent
TRAIN  = ROOT / "training"
KINDS  = ["edge", "bipartite", "node"]
STAGES = ["prep", "train", "eval", "compare"]

DEFAULT_CSV = "../netgen/groundtruth/labeled_dataset.csv"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default=DEFAULT_CSV, help="labeled flow CSV")
    ap.add_argument("--prefix", default="netgen_mac",
                    help="name prefix for graphs/models/results/figures (default: netgen_mac)")
    ap.add_argument("--prep", default="trafficgen_nidmk1.py",
                    help="preprocessing script in nids/ (default: trafficgen_nidmk1.py)")
    ap.add_argument("--src-col", default="src_mac")
    ap.add_argument("--dst-col", default="dst_mac")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--start", choices=STAGES, default="prep",
                    help="first stage to run (default: prep)")
    ap.add_argument("--force", action="store_true",
                    help="continue even if the label check finds too few attack/benign rows")
    ap.add_argument("--dry-run", action="store_true", help="print commands without running")
    return ap.parse_args()


def find_csv(csv: str) -> Path:
    p = Path(csv)
    if p.exists():
        return p
    q = ROOT / csv
    return q if q.exists() else p


def label_preflight(csv: Path, label_col: str, force: bool):
    """Mirror the preprocessing label conversion and refuse degenerate datasets."""
    import pandas as pd
    print(f"Label check on {csv} ...", flush=True)
    try:
        lab = pd.read_csv(csv, usecols=lambda c: c.strip() == label_col)
    except Exception as e:
        sys.exit(f"[ERROR] could not read label column '{label_col}': {e}")
    lab = lab.iloc[:, 0]
    print("Raw label values:\n" + lab.value_counts(dropna=False).head(10).to_string(), flush=True)

    if pd.api.types.is_numeric_dtype(lab):
        y = (lab.fillna(0) != 0).astype(int)
    else:
        y = (~lab.astype(str).str.strip().str.lower()
             .isin(["benign", "normal", "0", "false", "legit"])).astype(int)
    n_att, n_ben = int(y.sum()), int((y == 0).sum())
    print(f"After conversion: {n_ben} benign / {n_att} attack\n", flush=True)

    problems = []
    if n_att == 0 or n_ben == 0:
        problems.append("only one class present")
    elif min(n_att, n_ben) < 50:
        problems.append(f"very few samples in one class ({min(n_att, n_ben)}); the 20% "
                        f"test split may contain none of them")
    if problems and not force:
        sys.exit("[ABORT] " + "; ".join(problems) + ".\n"
                 "Fix the labels / collect more data, or pass --force to run anyway.")
    if problems:
        print("[WARN] " + "; ".join(problems) + " — continuing because of --force.\n")


def run(step: str, cmd: list, dry: bool):
    print("\n" + "=" * 70)
    print(f"▶ {step}")
    print("  $ " + " ".join(str(c) for c in cmd))
    print("=" * 70, flush=True)
    if dry:
        return 0.0
    t0 = time.time()
    rc = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode
    dt = time.time() - t0
    if rc != 0:
        sys.exit(f"\n[FAILED] {step} (exit code {rc}). Pipeline stopped.")
    print(f"✓ {step} done in {dt:.1f}s", flush=True)
    return dt


def main():
    a = parse_args()
    py = sys.executable
    start = STAGES.index(a.start)
    csv = find_csv(a.csv)
    timings = {}

    # ── required files ───────────────────────────────────────────────
    needed = [TRAIN / f"{p}_{k}.py" for p in ("train", "evaluate") for k in KINDS]
    needed += [TRAIN / "compare_models.py", TRAIN / "models.py", TRAIN / "eval_common.py",
               ROOT / "netgenfeature_schema.py"]
    if start == 0:
        needed += [ROOT / a.prep, csv]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        sys.exit("[ERROR] missing files:\n  " + "\n  ".join(missing))

    # ── 1. preprocess ────────────────────────────────────────────────
    if start <= 0:
        if not a.dry_run:
            label_preflight(csv, a.label_col, a.force)
        timings["preprocess"] = run(
            "1/4 Preprocess (build graphs)",
            [py, ROOT / a.prep, csv.resolve(), a.src_col, a.dst_col, a.label_col, a.prefix],
            a.dry_run)

    # ── 2. train ─────────────────────────────────────────────────────
    if start <= 1:
        for k in KINDS:
            graph = ROOT / f"{a.prefix}_{k}_graph.pt"
            timings[f"train_{k}"] = run(
                f"2/4 Train {k}", [py, TRAIN / f"train_{k}.py", graph], a.dry_run)

    # ── 3. evaluate ──────────────────────────────────────────────────
    if start <= 2:
        for k in KINDS:
            model = ROOT / "models" / f"{a.prefix}_{k}_trained.pth"
            timings[f"eval_{k}"] = run(
                f"3/4 Evaluate {k}",
                [py, TRAIN / f"evaluate_{k}.py", a.prefix, model], a.dry_run)

    # ── 4. compare / figures ─────────────────────────────────────────
    timings["compare"] = run(
        "4/4 Comparison figures", [py, TRAIN / "compare_models.py", a.prefix], a.dry_run)

    # ── summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE" + ("  (dry run)" if a.dry_run else ""))
    print("=" * 70)
    for name, t in timings.items():
        print(f"  {name:<18}{t:7.1f}s")
    if not a.dry_run:
        print("\nFigures:")
        for p in sorted((ROOT / "figures").glob(f"{a.prefix}_*.png")):
            print(f"  {p}")
        print("\nResults JSON:")
        for p in sorted((ROOT / "eval_results").glob(f"{a.prefix}_*__eval_{a.prefix}.json")):
            print(f"  {p}")


if __name__ == "__main__":
    main()
