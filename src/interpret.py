"""Interpretabilidade: filtros, mapas de ativação, Grad-CAM e t-SNE."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torchvision.transforms.functional import to_pil_image

from .utils import IMAGENET_MEAN, IMAGENET_STD, ensure_dir, set_seed

FIG_DIRNAME = "interp"


def _denorm(x):
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x.detach().cpu() * std + mean).clamp(0, 1)


def _load_image(image, img_size=224):
    """Aceita tensor normalizado (1,3,H,W) ou PIL; devolve tensor normalizado."""
    if isinstance(image, torch.Tensor):
        x = image.detach().float()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.shape[-1] != img_size:
            x = F.interpolate(x, size=(img_size, img_size), mode="bilinear",
                              align_corners=False)
        return x
    from PIL import Image
    from torchvision import transforms

    tf = transforms.Compose([
        transforms.Resize(232), transforms.CenterCrop(img_size),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return tf(image.convert("RGB")).unsqueeze(0)


def visualize_filters(model, out_dir):
    """Grid com os 64 kernels 11x11 da primeira conv."""
    out_dir = ensure_dir(out_dir)
    w = model.features[0].weight.detach().cpu().clone()  # (64,3,11,11)
    n = min(64, w.shape[0])
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.35))
    axes = np.atleast_2d(axes)
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        ax.axis("off")
        if i < n:
            k = w[i]
            k = (k - k.min()) / (k.max() - k.min() + 1e-8)
            ax.imshow(k.permute(1, 2, 0).numpy())
            ax.set_title(str(i), fontsize=6)
    fig.suptitle("Filtros da primeira convolução (features[0])")
    fig.tight_layout()
    path = out_dir / "filters_conv1.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def activation_maps(model, image, out_dir, layers=(0, 3, 6, 8), n_maps=16,
                    suffix=""):
    """Mapas de ativação das camadas indicadas + imagem original."""
    out_dir = ensure_dir(out_dir)
    model.eval()
    x = _load_image(image)
    acts, handles = {}, []
    for idx in layers:
        def hook(_m, _i, o, idx=idx):
            acts[idx] = o.detach()
        handles.append(model.features[idx].register_forward_hook(hook))
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()

    paths = []
    for idx in layers:
        a = acts[idx][0]  # (C,H,W)
        n = min(n_maps, a.shape[0])
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols + 1,
                                 figsize=((cols + 1) * 1.5, rows * 1.5))
        axes = np.atleast_2d(axes)
        for r in range(rows):
            for c in range(cols + 1):
                axes[r, c].axis("off")
        orig = _denorm(x)[0].permute(1, 2, 0).numpy()
        axes[0, 0].imshow(orig)
        axes[0, 0].set_title("original", fontsize=8)
        for i in range(n):
            r, c = i // cols, i % cols + 1
            m = a[i].numpy()
            axes[r, c].imshow(m, cmap="viridis")
            axes[r, c].set_title(f"canal {i}", fontsize=6)
        fig.suptitle(f"Ativações features[{idx}]")
        fig.tight_layout()
        path = out_dir / f"activations_layer{idx}{suffix}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def grad_cam(model, image, target_class=None, out_dir=None, layer_idx=10):
    """Grad-CAM manual na última conv (features[10])."""
    out_dir = ensure_dir(out_dir or "results")
    model.eval()
    x = _load_image(image)
    x.requires_grad_(True)

    store = {}

    def fwd(_m, _i, o):
        store["act"] = o
        o.retain_grad()

    target_layer = model.features[layer_idx]
    h = target_layer.register_forward_hook(fwd)
    out = model(x)
    h.remove()
    if target_class is None:
        target_class = int(out.argmax(1).item())
    model.zero_grad()
    out[0, target_class].backward()

    act = store["act"][0]            # (C,h,w)
    grad = store["act"].grad[0]      # (C,h,w)
    weights = grad.mean(dim=(1, 2))  # (C,)
    cam = F.relu((weights[:, None, None] * act).sum(0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam[None, None], size=(224, 224), mode="bilinear",
                        align_corners=False)[0, 0].detach()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    orig = _denorm(x)[0].permute(1, 2, 0).numpy()
    axes[0].imshow(orig); axes[0].set_title("original"); axes[0].axis("off")
    axes[1].imshow(cam.numpy(), cmap="jet"); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    axes[2].imshow(orig)
    axes[2].imshow(cam.numpy(), cmap="jet", alpha=0.5)
    axes[2].set_title(f"overlay (classe {target_class})"); axes[2].axis("off")
    fig.tight_layout()
    path = out_dir / f"gradcam_classe{target_class}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


@torch.no_grad()
def tsne_features(model, loader, device, out_dir=None, max_samples=500,
                  class_names=None):
    """t-SNE das features 4096-d (classifier[5], ReLU) colorido por classe."""
    out_dir = ensure_dir(out_dir or "results")
    model.eval()
    feats, labels = [], []
    n = 0
    for x, y in loader:
        h = model.features(x.to(device)).flatten(1)
        h = model.classifier[:6](h)  # até o ReLU de 4096
        feats.append(h.cpu().numpy())
        labels.append(y.numpy())
        n += x.size(0)
        if n >= max_samples:
            break
    feats = np.concatenate(feats)[:max_samples]
    labels = np.concatenate(labels)[:max_samples]

    perp = max(2.0, min(30.0, (len(feats) - 1) / 3.0))
    emb = TSNE(n_components=2, perplexity=perp, random_state=42,
               init="pca").fit_transform(feats)

    out_dir = Path(out_dir)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    uniq = sorted(set(labels.tolist()))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(uniq):
        mask = labels == c
        name = class_names[c] if class_names else str(c)
        ax.scatter(emb[mask, 0], emb[mask, 1], s=14, alpha=0.75,
                   color=cmap(i % 10), label=name)
    ax.set_title("t-SNE das features (penúltima camada, 4096-d)")
    ax.legend(fontsize=8, framealpha=0.8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = out_dir / "tsne_features.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    np.savez(out_dir / "tsne_embedding.npz", embedding=emb, labels=labels)
    return path


def run_interpretability(model, loaders, device, out_dir, tag):
    """Gera todas as figuras de interpretação para o melhor modelo."""
    set_seed(42)
    out_dir = ensure_dir(Path(out_dir) / FIG_DIRNAME)
    paths = {"filters": visualize_filters(model, out_dir)}

    test_ds = loaders["test_dataset"]
    # uma imagem de exemplo por classe (se possível)
    seen, examples = set(), []
    for img, label in test_ds:
        if label not in seen:
            seen.add(label)
            examples.append((img, label))
        if len(examples) == len(loaders["class_names"]):
            break

    act_paths, cam_paths = [], []
    for i, (img, label) in enumerate(examples[:3]):
        act_paths += activation_maps(model, img, out_dir,
                                     suffix=f"_classe{label}")
        cam_paths.append(grad_cam(model, img, target_class=label,
                                  out_dir=out_dir))
    paths["activations"] = act_paths
    paths["gradcam"] = cam_paths
    paths["tsne"] = tsne_features(model, loaders["test"], device, out_dir,
                                  class_names=loaders["class_names"])
    return paths
