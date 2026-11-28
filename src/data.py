"""Dataset TrashNet: download, split estratificado e dataloaders."""
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .utils import (IMAGENET_MEAN, IMAGENET_STD, RESULTS_DIR, ensure_dir,
                    save_json)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HF_MIRROR = ("https://huggingface.co/datasets/garythung/trashnet/"
             "resolve/main/dataset-resized.zip")


def _find_image_root(base: Path) -> Path:
    """Localiza a pasta que contém as subpastas de classe."""
    base = Path(base)
    candidates = [base]
    for d in base.rglob("*"):
        if not d.is_dir():
            continue
        subs = [s for s in d.iterdir()
                if s.is_dir() and s.name not in {"__MACOSX", "__pycache__"}
                and any(f.suffix.lower() in IMG_EXTS for f in s.iterdir() if f.is_file())]
        if len(subs) >= 2:
            return d
    return candidates[0]


def _download_hf_fallback(dest: Path) -> Path:
    """Fallback: mirror oficial do mesmo zip no Hugging Face."""
    import urllib.request

    dest = ensure_dir(dest)
    zip_path = dest / "dataset-resized.zip"
    if not zip_path.exists():
        print(f"[data] kagglehub indisponível; baixando mirror HF -> {zip_path}")
        req = urllib.request.Request(HF_MIRROR, headers={"User-Agent": "tf-alexnet"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(zip_path, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
    extract_dir = dest / "trashnet"
    if not extract_dir.exists():
        print("[data] extraindo zip...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
    return _find_image_root(extract_dir)


def download_dataset(data_dir=None):
    """Baixa o dataset e retorna a pasta que contém as classes.

    Tenta kagglehub; se a API do Kaggle exigir autenticação (403), usa o
    mirror público do Hugging Face com o mesmo zip.
    """
    from .utils import DATA_DIR

    data_dir = Path(data_dir) if data_dir else DATA_DIR

    # cache local: se já extraído, reutiliza
    local = data_dir / "trashnet"
    if local.exists():
        root = _find_image_root(local)
        if _count_by_class(root):
            return root

    try:
        import kagglehub

        print("[data] baixando via kagglehub...")
        path = Path(kagglehub.dataset_download("garythung/trashnet"))
        root = _find_image_root(path)
        if _count_by_class(root):
            return root
        print("[data] kagglehub sem pastas de classe; tentando mirror.")
    except Exception as exc:  # credenciais/403/rede
        print(f"[data] kagglehub falhou ({type(exc).__name__}: {exc}).")

    return _download_hf_fallback(data_dir)


def _scan(root):
    """Lista (caminho, label) e nomes de classe em ordem alfabética."""
    root = Path(root)
    dirs = sorted([d for d in root.iterdir()
                   if d.is_dir() and d.name not in {"__MACOSX"}],
                  key=lambda d: d.name.lower())
    samples, class_names = [], []
    for d in dirs:
        files = sorted([f for f in d.rglob("*")
                        if f.is_file() and f.suffix.lower() in IMG_EXTS])
        if not files:
            continue
        class_names.append(d.name)
        samples += [(f, len(class_names) - 1) for f in files]
    return samples, class_names


def _count_by_class(root):
    return Counter(label for _, label in _scan(root)[0])


class TrashDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_transforms(img_size=224):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 232 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def _stratified_subsample(samples, max_samples, labels, seed):
    if max_samples is None or max_samples >= len(samples):
        return samples
    idx = np.arange(len(samples))
    keep, _ = train_test_split(idx, train_size=max_samples, stratify=labels,
                               random_state=seed)
    return [samples[i] for i in sorted(keep)]


def get_dataloaders(data_dir, batch_size=32, img_size=224, seed=42,
                    max_samples=None, splits_path=None, num_workers=2):
    """Split estratificado 70/15/15 + dataloaders.

    Retorna dict com loaders 'train','val','test', class_names,
    contagens e o dataset de teste (para robustez).
    """
    samples, class_names = _scan(data_dir)
    if not samples:
        raise RuntimeError(f"Nenhuma imagem encontrada em {data_dir}")
    labels = [y for _, y in samples]
    samples = _stratified_subsample(samples, max_samples, labels, seed)
    labels = np.array([y for _, y in samples])

    # 70/15/15: primeiro separa 30% (val+test), depois divide ao meio
    train_s, rest_s, y_train, y_rest = train_test_split(
        samples, labels, test_size=0.30, stratify=labels, random_state=seed)
    val_s, test_s, _, _ = train_test_split(
        rest_s, y_rest, test_size=0.50, stratify=y_rest, random_state=seed)

    train_tf, eval_tf = build_transforms(img_size)
    train_ds = TrashDataset(train_s, train_tf)
    val_ds = TrashDataset(val_s, eval_tf)
    test_ds = TrashDataset(test_s, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False,
                              generator=torch_generator(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=False)

    splits_path = Path(splits_path) if splits_path else RESULTS_DIR / "splits.json"

    def _rel(sub):
        return [str(Path(p).resolve()) for p, _ in sub]

    save_json({
        "seed": seed,
        "class_names": class_names,
        "sizes": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "counts": {split: _counts(sub, class_names) for split, sub in
                   [("train", train_s), ("val", val_s), ("test", test_s)]},
        "files": {"train": _rel(train_s), "val": _rel(val_s), "test": _rel(test_s)},
    }, splits_path)

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "class_names": class_names,
        "test_dataset": test_ds,
        "sizes": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
    }


def _counts(sub, class_names):
    c = Counter(label for _, label in sub)
    return {class_names[i]: int(c.get(i, 0)) for i in range(len(class_names))}


def torch_generator(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


if __name__ == "__main__":
    root = download_dataset()
    loaders = get_dataloaders(root)
    print("Classes:", loaders["class_names"])
    print("Sizes:", loaders["sizes"])
