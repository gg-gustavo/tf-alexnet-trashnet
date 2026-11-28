"""Laço de treino com validação, early stopping e curvas."""
import copy
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from .utils import ensure_dir, save_json, set_seed


def _make_optimizer(model, lr):
    """Adam com lr separado p/ features quando o modelo define lr_features."""
    lr_features = getattr(model, "lr_features", None)
    if lr_features is None:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=lr)
    feat = [p for p in model.features.parameters() if p.requires_grad]
    head = [p for p in model.classifier.parameters() if p.requires_grad]
    groups = [{"params": feat, "lr": lr_features},
              {"params": head, "lr": lr}]
    return torch.optim.Adam(groups, lr=lr)


def _run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    torch.set_grad_enabled(training)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        if training:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    torch.set_grad_enabled(True)
    return total_loss / max(n, 1), correct / max(n, 1)


def train_model(model, loaders, epochs, lr, device, tag, run_dir,
                patience=4, seed=42):
    """Treina e salva checkpoint/log/curvas. Retorna (modelo, info)."""
    set_seed(seed)
    run_dir = Path(run_dir)
    ckpt_dir = ensure_dir(run_dir / "checkpoints")
    log_dir = ensure_dir(run_dir / "logs")
    fig_dir = ensure_dir(run_dir / "figures")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = _make_optimizer(model, lr)

    train_loader, val_loader = loaders["train"], loaders["val"]
    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "time_s": []}
    best_acc, best_state, best_epoch, no_improve = -1.0, None, -1, 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion,
                                     optimizer, device)
        va_loss, va_acc = _run_epoch(model, val_loader, criterion, None, device)
        dt = time.time() - t0
        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["time_s"].append(dt)
        print(f"[{tag}] ep {epoch}/{epochs} | train loss {tr_loss:.4f} "
              f"acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f} "
              f"| {dt:.1f}s")

        if va_acc > best_acc:
            best_acc, best_epoch, no_improve = va_acc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "epoch": epoch,
                        "val_acc": va_acc, "tag": tag},
                       ckpt_dir / f"{tag}.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{tag}] early stopping na época {epoch}.")
                break

    train_time = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    info = {
        "tag": tag,
        "epochs_run": len(history["epoch"]),
        "epochs_planned": epochs,
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "train_time_s": train_time,
        "lr": lr,
        "history": history,
    }
    save_json(info, log_dir / f"{tag}.json")
    _plot_curves(history, tag, fig_dir / f"curves_{tag}.png")
    return model, info


def _plot_curves(history, tag, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = history["epoch"]
    axes[0].plot(ep, history["train_loss"], "o-", label="treino")
    axes[0].plot(ep, history["val_loss"], "s-", label="validação")
    axes[0].set_title(f"{tag} — loss")
    axes[0].set_xlabel("época")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(ep, history["train_acc"], "o-", label="treino")
    axes[1].plot(ep, history["val_acc"], "s-", label="validação")
    axes[1].set_title(f"{tag} — acurácia")
    axes[1].set_xlabel("época")
    axes[1].set_ylabel("acurácia")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
