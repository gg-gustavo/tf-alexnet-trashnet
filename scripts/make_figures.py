#!/usr/bin/env python3
"""Figuras compostas para o relatório/slides a partir dos artefatos do pipeline."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
LOGS = ROOT / "results" / "logs"

GREEN = "#1B5E20"
SLATE = "#37474F"

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

TAGS = [("frozen", "Frozen (ImageNet, convs congeladas)"),
        ("finetune", "Fine-tuning parcial (ImageNet)"),
        ("scratch", "Treino do zero")]
COLORS = {"frozen": GREEN, "finetune": "#2E7D32", "scratch": SLATE}

# 1) Curvas comparativas (acurácia e loss de validação)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for tag, label in TAGS:
    hist = json.loads((LOGS / f"{tag}.json").read_text())["history"]
    ep = hist["epoch"]
    axes[0].plot(ep, hist["val_acc"], "-o", ms=3, color=COLORS[tag], label=label)
    axes[1].plot(ep, hist["val_loss"], "-o", ms=3, color=COLORS[tag], label=label)
axes[0].set_xlabel("época"); axes[0].set_ylabel("acurácia de validação")
axes[0].set_title("Acurácia (validação)")
axes[1].set_xlabel("época"); axes[1].set_ylabel("loss de validação")
axes[1].set_title("Loss (validação)")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "curves_comparison.png", dpi=150)
plt.close(fig)
print("curves_comparison.png ok")

# 2) Dataset: uma imagem por classe do conjunto de teste
classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
PT = {"cardboard": "papelão", "glass": "vidro", "metal": "metal",
      "paper": "papel", "plastic": "plástico", "trash": "lixo"}

splits = json.loads((ROOT / "results" / "splits.json").read_text())
test_files = splits["files"]["test"]

fig, axes = plt.subplots(1, 6, figsize=(11, 2.4))
picked = set()
for ax, cls in zip(axes, classes):
    path = next(f for f in test_files if f"/{cls}/" in f and f not in picked)
    picked.add(path)
    ax.imshow(plt.imread(path))
    ax.set_title(PT[cls], fontsize=10, color=SLATE)
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIG / "dataset_examples.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("dataset_examples.png ok")

# 3) Comparativo de acurácia final (barras) para slides
tags_all = ["frozen", "finetune", "scratch", "scratch_nodropout", "scratch_batchnorm"]
import csv
rows = {r["tag"]: r for r in csv.DictReader((ROOT / "results" / "metrics" / "summary.csv").open())}
labels = ["frozen", "finetune", "scratch", "scratch\nsem dropout", "scratch\n+ batchnorm"]
vals = [float(rows[t]["test_acc"]) * 100 for t in tags_all]
f1s = [float(rows[t]["f1_macro"]) for t in tags_all]
x = range(len(tags_all))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
b1 = ax.bar([i - 0.2 for i in x], vals, 0.4, color=GREEN, label="acurácia (%)")
ax2 = ax.twinx(); ax2.grid(False)
b2 = ax2.bar([i + 0.2 for i in x], f1s, 0.4, color="#F9A825", label="F1-macro")
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("acurácia (%)"); ax2.set_ylabel("F1-macro")
for b, v in zip(b1, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}".replace(".", ","), ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "summary_bars.png", dpi=150)
plt.close(fig)
print("summary_bars.png ok")
