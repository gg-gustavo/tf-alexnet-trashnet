"""Runner dos experimentos: treino, avaliação, robustez e interpretabilidade."""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from .data import download_dataset, get_dataloaders
from .evaluate import full_report, robustness_report
from .interpret import run_interpretability
from .models import build_alexnet, count_params
from .train import train_model
from .utils import RESULTS_DIR, ensure_dir, get_device, load_json, set_seed

# (tag, mode, epochs, lr)
EXPERIMENTS = [
    ("frozen", "frozen", 8, 1e-3),
    ("finetune", "finetune", 10, 1e-3),
    ("scratch", "scratch", 15, 1e-4),
    ("scratch_nodropout", "scratch_nodropout", 15, 1e-4),
    ("scratch_batchnorm", "scratch_batchnorm", 15, 1e-4),
]
BEST_CANDIDATES = {"frozen", "finetune", "scratch"}


def _load_model(tag, mode, run_dir, device, num_classes=6):
    model = build_alexnet(num_classes, mode)
    ckpt = torch.load(Path(run_dir) / "checkpoints" / f"{tag}.pt",
                      map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)


def _best_candidate(run_dir):
    rows = []
    for tag in BEST_CANDIDATES:
        path = Path(run_dir) / "metrics" / f"{tag}.json"
        if path.exists():
            m = load_json(path)
            rows.append((m["f1_macro"], tag))
    if not rows:
        raise RuntimeError("Nenhuma métrica base encontrada para escolher o melhor.")
    return max(rows)[1]


def build_summary(run_dir):
    metrics_dir = Path(run_dir) / "metrics"
    rows = []
    for tag, mode, epochs, lr in EXPERIMENTS:
        path = metrics_dir / f"{tag}.json"
        if not path.exists():
            continue
        m = load_json(path)
        log = run_dir / "logs" / f"{tag}.json"
        epochs_run = load_json(log)["epochs_run"] if log.exists() else None
        rows.append({
            "tag": tag, "mode": mode, "epochs": epochs_run or epochs, "lr": lr,
            "test_acc": round(m["test_acc"], 4),
            "f1_macro": round(m["f1_macro"], 4),
            "params_total_M": round(m["params_total_M"], 2),
            "params_trainable_M": round(m["params_trainable_M"], 2),
            "train_time_s": round(m.get("train_time_s") or 0, 1),
        })
    df = pd.DataFrame(rows)
    ensure_dir(metrics_dir)
    df.to_csv(metrics_dir / "summary.csv", index=False)
    return df


def run(quick=False, seed=42):
    set_seed(seed)
    device = get_device()
    t_start = time.time()

    run_dir = Path(RESULTS_DIR) / "quick" if quick else Path(RESULTS_DIR)
    ensure_dir(run_dir)

    print("=" * 70)
    print(f"PIPELINE {'QUICK (smoke)' if quick else 'COMPLETO'} | device={device}")
    print("=" * 70)

    data_dir = download_dataset()
    print(f"[pipeline] dataset em: {data_dir}")

    max_samples = 300 if quick else None
    batch_size = 16 if quick else 32
    loaders = get_dataloaders(
        data_dir, batch_size=batch_size, img_size=224, seed=seed,
        max_samples=max_samples,
        splits_path=run_dir / "splits.json",
        num_workers=2)
    loaders["test"].class_names = loaders["class_names"]
    print(f"[pipeline] splits: {loaders['sizes']} | classes: {loaders['class_names']}")

    # 1-5) experimentos
    for tag, mode, epochs, lr in EXPERIMENTS:
        metrics_path = run_dir / "metrics" / f"{tag}.json"
        if metrics_path.exists():
            print(f"[pipeline] {tag}: já existe, pulando treino.")
            continue
        epochs_run = min(epochs, 3) if quick else epochs
        print(f"\n>>> {tag} (mode={mode}, epochs={epochs_run}, lr={lr})")
        model = build_alexnet(len(loaders["class_names"]), mode, seed=seed)
        total, trainable = count_params(model)
        print(f"[{tag}] params: {total:.1f}M total / {trainable:.1f}M treináveis")
        model, info = train_model(model, loaders, epochs_run, lr, device,
                                  tag, run_dir, seed=seed)
        met = full_report(tag, model, loaders, device, run_dir=run_dir,
                          train_time=info["train_time_s"],
                          params=(total, trainable))
        print(f"[{tag}] TEST acc={met['test_acc']:.4f} f1={met['f1_macro']:.4f}")

    # 6) melhor modelo -> robustez + interpretabilidade
    best_tag = _best_candidate(run_dir)
    best_mode = dict((t, m) for t, m, _, _ in EXPERIMENTS)[best_tag]
    print(f"\n[pipeline] melhor modelo base: {best_tag}")
    best_model = _load_model(best_tag, best_mode, run_dir, device,
                             len(loaders["class_names"]))

    rob_path = run_dir / "metrics" / "robustness.json"
    if not rob_path.exists():
        robustness_report(best_model, loaders["test"], device, run_dir=run_dir,
                          tag=best_tag)
    else:
        print("[pipeline] robustez já existe, pulando.")

    tsne_path = run_dir / "figures" / "interp" / "tsne_features.png"
    if not tsne_path.exists():
        run_interpretability(best_model, loaders, device,
                             run_dir / "figures", best_tag)
    else:
        print("[pipeline] interpretabilidade já existe, pulando.")

    # 7) sumário
    summary = build_summary(run_dir)
    print("\n" + "=" * 70)
    print("RESUMO FINAL")
    print(summary.to_string(index=False))
    print(f"\nArtefatos em: {run_dir}")
    print(f"Tempo total: {(time.time() - t_start) / 60:.1f} min")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Pipeline AlexNet/TrashNet")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 3 épocas, ~300 imagens, saída em results/quick")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(quick=args.quick, seed=args.seed)


if __name__ == "__main__":
    main()
