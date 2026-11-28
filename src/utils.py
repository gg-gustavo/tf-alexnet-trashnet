"""Utilitários comuns: paths, seeds e constantes."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

# raiz do repositório (tf-alexnet-trashnet/)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device():
    """Usa CPU sempre (projeto roda torch CPU-only)."""
    if torch.cuda.is_available():  # pragma: no cover
        print("[aviso] CUDA disponível, mas o protocolo usa CPU.")
    return torch.device("cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
