"""Avaliação no test set, relatório completo e robustez a perturbações."""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score)

from .models import count_params
from .utils import (IMAGENET_MEAN, IMAGENET_STD, ensure_dir, load_json,
                    save_json)


@torch.no_grad()
def evaluate(model, loader, device, class_names=None):
    model.eval()
    y_true, y_pred = [], []
    t0 = time.time()
    for x, y in loader:
        out = model(x.to(device))
        y_pred.append(out.argmax(1).cpu().numpy())
        y_true.append(y.numpy())
    infer_time = time.time() - t0
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    labels = list(range(len(class_names))) if class_names else None
    acc = float((y_true == y_pred).mean())
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    report = classification_report(y_true, y_pred, labels=labels,
                                   target_names=class_names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {"acc": acc, "f1_macro": f1, "report": report,
            "confusion": cm, "y_true": y_true, "y_pred": y_pred,
            "infer_time_s": infer_time}


def full_report(tag, model, loaders, device, run_dir=None,
                train_time=None, params=None):
    """Salva metrics/{tag}.json, confusion_{tag}.png e .csv."""
    run_dir = Path(run_dir) if run_dir else Path("results")
    class_names = loaders["class_names"]
    res = evaluate(model, loaders["test"], device, class_names)

    if train_time is None:
        log_path = run_dir / "logs" / f"{tag}.json"
        train_time = load_json(log_path)["train_time_s"] if log_path.exists() else None
    if params is None:
        params = count_params(model)

    metrics = {
        "tag": tag,
        "test_acc": res["acc"],
        "f1_macro": res["f1_macro"],
        "per_class": {k: v for k, v in res["report"].items()
                      if isinstance(v, dict)},
        "params_total_M": params[0],
        "params_trainable_M": params[1],
        "train_time_s": train_time,
        "infer_time_s": res["infer_time_s"],
        "n_test": int(len(res["y_true"])),
        "class_names": class_names,
    }
    save_json(metrics, ensure_dir(run_dir / "metrics") / f"{tag}.json")

    _plot_confusion(res["confusion"], class_names, tag,
                    ensure_dir(run_dir / "figures") / f"confusion_{tag}.png")
    pd.DataFrame(res["confusion"], index=class_names, columns=class_names
                 ).to_csv(run_dir / "metrics" / f"confusion_{tag}.csv")
    return metrics


def _plot_confusion(cm, class_names, tag, path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=40, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predito")
    ax.set_ylabel("real")
    ax.set_title(f"Matriz de confusão — {tag}")
    thresh = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Robustez: perturbações aplicadas diretamente em tensores normalizados
# ---------------------------------------------------------------------------
def _denorm(x):
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def _norm(x):
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def add_noise(x, sigma, seed=42):
    g = torch.Generator().manual_seed(seed)
    x01 = _denorm(x)
    x01 = (x01 + sigma * torch.randn(x01.shape, generator=g)).clamp(0, 1)
    return _norm(x01)


def _gauss_kernel(radius):
    size = 2 * radius + 1
    sigma = max(radius, 0.5)
    coords = torch.arange(size, dtype=torch.float32) - radius
    k = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    return k


def gaussian_blur(x, radius, seed=42):
    k = _gauss_kernel(radius)
    x01 = _denorm(x)
    c = x01.shape[1]
    # convolução separável
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    pad = radius
    out = F.conv2d(F.pad(x01, (0, 0, pad, pad), mode="reflect"), ky, groups=c)
    out = F.conv2d(F.pad(out, (pad, pad, 0, 0), mode="reflect"), kx, groups=c)
    return _norm(out.clamp(0, 1))


def rotate(x, degrees, seed=42):
    x01 = _denorm(x)
    theta = torch.tensor([[np.cos(np.deg2rad(degrees)),
                           -np.sin(np.deg2rad(degrees)), 0.0],
                          [np.sin(np.deg2rad(degrees)),
                           np.cos(np.deg2rad(degrees)), 0.0]],
                         dtype=torch.float32).unsqueeze(0).repeat(x01.size(0), 1, 1)
    grid = F.affine_grid(theta, x01.shape, align_corners=False)
    out = F.grid_sample(x01, grid, align_corners=False, padding_mode="reflection")
    return _norm(out.clamp(0, 1))


def adjust_brightness(x, factor, seed=42):
    return _norm((_denorm(x) * factor).clamp(0, 1))


def occlude_center(x, frac=0.2, seed=42):
    """Caixa preta central cobrindo frac (em área) da imagem."""
    x01 = _denorm(x).clone()
    h, w = x01.shape[-2:]
    side_h = int(round((frac ** 0.5) * h))
    side_w = int(round((frac ** 0.5) * w))
    top, left = (h - side_h) // 2, (w - side_w) // 2
    x01[:, :, top:top + side_h, left:left + side_w] = 0.0
    return _norm(x01)


ROBUSTNESS_OPS = [
    ("ruído σ=0.05", lambda x: add_noise(x, 0.05)),
    ("ruído σ=0.15", lambda x: add_noise(x, 0.15)),
    ("blur r=1", lambda x: gaussian_blur(x, 1)),
    ("blur r=2", lambda x: gaussian_blur(x, 2)),
    ("rotação 5°", lambda x: rotate(x, 5)),
    ("rotação 15°", lambda x: rotate(x, 15)),
    ("brilho x0.6", lambda x: adjust_brightness(x, 0.6)),
    ("brilho x1.4", lambda x: adjust_brightness(x, 1.4)),
    ("oclusão 20%", lambda x: occlude_center(x, 0.2)),
]


@torch.no_grad()
def _eval_with_op(model, loader, device, op, class_names):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = op(x) if op is not None else x
        y_pred.append(model(x.to(device)).argmax(1).cpu().numpy())
        y_true.append(y.numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    return (float((y_true == y_pred).mean()),
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)))


def robustness_report(model, test_set, device, run_dir=None, tag=None):
    """Avalia degradação sob perturbações sintéticas no test set."""
    run_dir = Path(run_dir) if run_dir else Path("results")
    class_names = getattr(test_set, "class_names", None)
    if class_names is None:
        class_names = [str(i) for i in range(6)]

    rows = []
    base_acc, base_f1 = _eval_with_op(model, test_set, device, None, class_names)
    rows.append({"perturbacao": "sem perturbação", "acc": base_acc,
                 "f1_macro": base_f1, "delta_acc": 0.0})
    for name, op in ROBUSTNESS_OPS:
        acc, f1 = _eval_with_op(model, test_set, device, op, class_names)
        rows.append({"perturbacao": name, "acc": acc, "f1_macro": f1,
                     "delta_acc": acc - base_acc})
        print(f"[robustez] {name}: acc {acc:.3f} (Δ {acc - base_acc:+.3f})")

    df = pd.DataFrame(rows)
    metrics_dir = ensure_dir(run_dir / "metrics")
    df.to_csv(metrics_dir / "robustness.csv", index=False)
    save_json({"tag": tag, "base_acc": base_acc, "results": rows},
              metrics_dir / "robustness.json")
    _plot_robustness(df, run_dir / "figures" / "robustness.png")
    return rows


def _plot_robustness(df, path):
    ensure_dir(Path(path).parent)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#4c72b0" if i == 0 else "#dd8452" for i in range(len(df))]
    ax.bar(range(len(df)), df["acc"], color=colors)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["perturbacao"], rotation=35, ha="right")
    ax.set_ylabel("acurácia")
    ax.set_ylim(0, 1.02)
    ax.set_title("Robustez no test set")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
