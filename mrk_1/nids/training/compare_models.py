"""
compare_models.py — Compare Edge, Bipartite, and Node GNN results.
Saves 4 separate plain figures to nids/figures/.

Usage (from nids/ or training/):
  python training/compare_models.py [dataset] [edge_json] [bipartite_json] [node_json]

  dataset: eval dataset prefix (default: netgen_mac)
  *_json : optional explicit paths. If omitted, the in-distribution files
           nids/eval_results/<dataset>_<type>__eval_<dataset>.json are used.
           For cross-dataset comparisons pass the three JSONs explicitly.
"""

import sys
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
ROOT = HERE.parent
RES_DIR = ROOT / "eval_results"

DATASET = sys.argv[1] if len(sys.argv) > 1 else "netgen_mac"


def default_json(kind):
    return RES_DIR / f"{DATASET}_{kind}__eval_{DATASET}.json"


EDGE_JSON      = sys.argv[2] if len(sys.argv) > 2 else default_json("edge")
BIPARTITE_JSON = sys.argv[3] if len(sys.argv) > 3 else default_json("bipartite")
NODE_JSON      = sys.argv[4] if len(sys.argv) > 4 else default_json("node")

OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)


def load(path):
    p = Path(path)
    if not p.exists():
        alt = ROOT / path
        p = alt if alt.exists() else p
    if not p.exists():
        sys.exit(f"[ERROR] results file not found: {path}\n"
                 f"Run the matching evaluate_*.py first (they write to {RES_DIR}).")
    with open(p) as f:
        return json.load(f)


edge = load(EDGE_JSON)
bip  = load(BIPARTITE_JSON)
node = load(NODE_JSON)

models = ["Edge", "Bipartite", "Node"]
data   = [edge, bip, node]
COLORS = ["steelblue", "tomato", "mediumseagreen"]
LIGHT  = ["#c6dbef", "#fcc5bb", "#c7e9c0"]    # readable cell fills for the table

# ── Sanity: are these three results comparable? ───────────────────────────────
splits = {d.get("eval_split", "unknown") for d in data}
if len({d.get("eval_dataset") for d in data}) > 1 or len({d.get("model_trained") for d in data}) > 1:
    print("[WARN] The three JSONs differ in eval_dataset or model_trained — "
          "the comparison may not be apples to apples.")
if len(splits) > 1:
    print(f"[WARN] eval_split differs across results: {sorted(splits)}")
split_note = "held-out test split" if splits == {"holdout_test"} else \
             "full dataset" if splits == {"full"} else "mixed/unknown split"
SUBTITLE = f"{DATASET} · {split_note}"
FOOTNOTE = "Edge/Bipartite score flows; Node scores MAC addresses (different units)."


def val(d, key):
    v = d.get(key)
    return 0.0 if v is None else float(v)


# ── 1. Key Metrics ────────────────────────────────────────────────────────────
metrics = ["accuracy", "macro_f1", "f1_attack", "roc_auc"]
labels  = ["Accuracy", "Macro F1", "F1 Attack", "ROC-AUC"]
x = np.arange(len(metrics))
w = 0.22

fig, ax = plt.subplots(figsize=(8, 4))
for i, (d, color, name) in enumerate(zip(data, COLORS, models)):
    ax.bar(x + (i - 1) * w, [val(d, m) for m in metrics],
           w * 0.9, label=name, color=color)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title(f"Key Metrics — {SUBTITLE}")
ax.legend()
fig.text(0.5, 0.005, FOOTNOTE, ha="center", fontsize=7, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT_DIR / f"{DATASET}_key_metrics.png", dpi=150)
plt.close(fig)
print(f"Saved → {OUT_DIR}/{DATASET}_key_metrics.png")

# ── 2. Precision & Recall ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, cls, pk, rk in zip(
    axes,
    ["Benign", "Attack"],
    ["precision_benign", "precision_attack"],
    ["recall_benign",    "recall_attack"],
):
    for i, (d, color) in enumerate(zip(data, COLORS)):
        ax.bar(i - 0.2, val(d, pk), 0.35, color=color)
        ax.bar(i + 0.2, val(d, rk), 0.35, color=color, alpha=0.45, hatch="///")
    ax.set_xticks(range(3))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.1)
    ax.set_title(cls)
    ax.set_ylabel("Score")

fig.suptitle(f"Precision (solid) & Recall (hatched) — {SUBTITLE}")
fig.text(0.5, 0.005, FOOTNOTE, ha="center", fontsize=7, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT_DIR / f"{DATASET}_precision_recall.png", dpi=150)
plt.close(fig)
print(f"Saved → {OUT_DIR}/{DATASET}_precision_recall.png")

# ── 3. Radar ──────────────────────────────────────────────────────────────────
r_metrics = ["accuracy", "macro_f1", "f1_attack", "recall_attack", "precision_attack", "roc_auc"]
r_labels  = ["Accuracy", "Macro F1", "F1 Attack", "Recall Atk", "Prec Atk", "ROC-AUC"]
N      = len(r_metrics)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist() + [0]

fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
for d, color, name in zip(data, COLORS, models):
    vals = [val(d, m) for m in r_metrics] + [val(d, r_metrics[0])]
    ax.plot(angles, vals, color=color, linewidth=2, label=name)
    ax.fill(angles, vals, color=color, alpha=0.1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(r_labels, fontsize=8)
ax.set_ylim(0, 1)
ax.set_title(f"Metric Radar — {SUBTITLE}", pad=14, fontsize=10)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
fig.tight_layout()
fig.savefig(OUT_DIR / f"{DATASET}_radar.png", dpi=150)
plt.close(fig)
print(f"Saved → {OUT_DIR}/{DATASET}_radar.png")

# ── 4. Summary Table ──────────────────────────────────────────────────────────
# (label, key, higher_is_better)
row_keys = [
    ("Accuracy",  "accuracy",         True),
    ("Macro F1",  "macro_f1",         True),
    ("F1 Attack", "f1_attack",        True),
    ("F1 Benign", "f1_benign",        True),
    ("Prec Atk",  "precision_attack", True),
    ("Rec Atk",   "recall_attack",    True),
    ("ROC-AUC",   "roc_auc",          True),
    ("Infer (s)", "inference_sec",    False),   # lower is better
]

cell_text, cell_colors = [], []
for display, key, higher_better in row_keys:
    vals = [d.get(key) for d in data]
    present = [v for v in vals if v is not None]
    best = (max(present) if higher_better else min(present)) if present else None
    row_text = [display]
    row_col  = ["white"]
    for v, light in zip(vals, LIGHT):
        row_text.append(f"{v:.4f}" if v is not None else "N/A")
        row_col.append(light if (v is not None and v == best) else "white")
    cell_text.append(row_text)
    cell_colors.append(row_col)

fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.axis("off")
table = ax.table(
    cellText=cell_text,
    colLabels=["Metric", "Edge", "Bipartite", "Node"],
    cellLoc="center", loc="center",
    cellColours=cell_colors,
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.4)
ax.set_title(f"Summary — {SUBTITLE}  (highlighted = best)", pad=12, fontsize=10)
fig.text(0.5, 0.01, FOOTNOTE, ha="center", fontsize=7, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT_DIR / f"{DATASET}_summary.png", dpi=150)
plt.close(fig)
print(f"Saved → {OUT_DIR}/{DATASET}_summary.png")
