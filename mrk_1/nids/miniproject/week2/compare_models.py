"""
compare_models.py — Compare Edge, Bipartite, and Node GNN results.
Saves 4 separate plain figures.

Usage:
  python compare_models.py <dataset> <edge_json> <bipartite_json> <node_json>
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

if len(sys.argv) < 5:
    print(__doc__)
    sys.exit(1)

DATASET        = sys.argv[1]
EDGE_JSON      = sys.argv[2]
BIPARTITE_JSON = sys.argv[3]
NODE_JSON      = sys.argv[4]

OUT_DIR = Path("./figures")
OUT_DIR.mkdir(exist_ok=True)

def load(path):
    with open(path) as f:
        return json.load(f)

edge = load(EDGE_JSON)
bip  = load(BIPARTITE_JSON)
node = load(NODE_JSON)

models = ["Edge", "Bipartite", "Node"]
data   = [edge, bip, node]
COLORS = ["steelblue", "tomato", "mediumseagreen"]

# ── 1. Key Metrics ────────────────────────────────────────────────────────────
metrics = ["accuracy", "macro_f1", "f1_attack", "roc_auc"]
labels  = ["Accuracy", "Macro F1", "F1 Attack", "ROC-AUC"]
x = np.arange(len(metrics))
w = 0.22

fig, ax = plt.subplots(figsize=(8, 4))
for i, (d, color, name) in enumerate(zip(data, COLORS, models)):
    ax.bar(x + (i - 1) * w, [d.get(m) or 0 for m in metrics],
           w * 0.9, label=name, color=color)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title(f"Key Metrics — {DATASET}")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / f"{DATASET}_key_metrics.png", dpi=150)
plt.close()
print(f"Saved → {OUT_DIR}/{DATASET}_key_metrics.png")

# ── 2. Precision & Recall ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, cls, pk, rk in zip(
    axes,
    ["Benign", "Attack"],
    ["precision_benign", "precision_attack"],
    ["recall_benign",    "recall_attack"],
):
    for i, (d, color, name) in enumerate(zip(data, COLORS, models)):
        ax.bar(i - 0.2, d.get(pk, 0), 0.35, color=color)
        ax.bar(i + 0.2, d.get(rk, 0), 0.35, color=color, alpha=0.45, hatch="///")
    ax.set_xticks(range(3))
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.1)
    ax.set_title(cls)
    ax.set_ylabel("Score")

fig.suptitle(f"Precision (solid) & Recall (hatched) — {DATASET}")
fig.tight_layout()
fig.savefig(OUT_DIR / f"{DATASET}_precision_recall.png", dpi=150)
plt.close()
print(f"Saved → {OUT_DIR}/{DATASET}_precision_recall.png")

# ── 3. Radar ──────────────────────────────────────────────────────────────────
r_metrics = ["accuracy", "macro_f1", "f1_attack", "recall_attack", "precision_attack", "roc_auc"]
r_labels  = ["Accuracy", "Macro F1", "F1 Attack", "Recall Atk", "Prec Atk", "ROC-AUC"]
N      = len(r_metrics)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist() + [0]

fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
for d, color, name in zip(data, COLORS, models):
    vals = [d.get(m) or 0 for m in r_metrics] + [d.get(r_metrics[0]) or 0]
    ax.plot(angles, vals, color=color, linewidth=2, label=name)
    ax.fill(angles, vals, color=color, alpha=0.1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(r_labels, fontsize=8)
ax.set_ylim(0, 1)
ax.set_title(f"Metric Radar — {DATASET}", pad=14)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
fig.tight_layout()
fig.savefig(OUT_DIR / f"{DATASET}_radar.png", dpi=150)
plt.close()
print(f"Saved → {OUT_DIR}/{DATASET}_radar.png")

# ── 4. Summary Table ──────────────────────────────────────────────────────────
row_keys = [
    ("Accuracy",  "accuracy"),
    ("Macro F1",  "macro_f1"),
    ("F1 Attack", "f1_attack"),
    ("F1 Benign", "f1_benign"),
    ("Prec Atk",  "precision_attack"),
    ("Rec Atk",   "recall_attack"),
    ("ROC-AUC",   "roc_auc"),
    ("Infer (s)", "inference_sec"),
]

cell_text   = []
cell_colors = []
for display, key in row_keys:
    vals = [d.get(key) for d in data]
    best = max(v for v in vals if v is not None)
    row_text = [display]
    row_col  = ["white"]
    for v, color in zip(vals, COLORS):
        row_text.append(f"{v:.4f}" if v is not None else "N/A")
        row_col.append(color if v == best else "white")
    cell_text.append(row_text)
    cell_colors.append(row_col)

fig, ax = plt.subplots(figsize=(6, 4))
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
ax.set_title(f"Summary — {DATASET}  (highlighted = best)", pad=12)
fig.tight_layout()
fig.savefig(OUT_DIR / f"{DATASET}_summary.png", dpi=150)
plt.close()
print(f"Saved → {OUT_DIR}/{DATASET}_summary.png")
