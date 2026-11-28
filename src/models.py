"""Construção dos modelos AlexNet e variações de ablação."""
import torch.nn as nn
from torchvision import models

from .utils import set_seed


def _replace_head(model, num_classes):
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model


def _insert_batchnorm(features):
    """Insere BatchNorm2d após cada ReLU de features."""
    layers = []
    for module in features:
        layers.append(module)
        if isinstance(module, nn.ReLU):
            layers.append(nn.BatchNorm2d(_last_channels(layers)))
    return nn.Sequential(*layers)


def _last_channels(layers):
    for m in reversed(layers):
        if isinstance(m, nn.Conv2d):
            return m.out_channels
    raise ValueError("nenhuma conv encontrada")


def build_alexnet(num_classes=6, mode="scratch", seed=42):
    """Cria AlexNet no modo desejado.

    modes: scratch | frozen | finetune | scratch_nodropout | scratch_batchnorm
    """
    set_seed(seed)
    if mode in ("scratch", "scratch_nodropout", "scratch_batchnorm"):
        model = models.alexnet(weights=None)
    else:
        model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)

    if mode == "scratch_batchnorm":
        model.features = _insert_batchnorm(model.features)

    model = _replace_head(model, num_classes)

    if mode == "scratch_nodropout":
        for m in model.classifier:
            if isinstance(m, nn.Dropout):
                m.p = 0.0

    if mode == "frozen":
        # congela todo o extrator
        for p in model.features.parameters():
            p.requires_grad = False
    elif mode == "finetune":
        # descongela apenas o último bloco conv + classifier
        for p in model.features.parameters():
            p.requires_grad = False
        for p in model.features[10:].parameters():
            p.requires_grad = True
        model.lr_features = 1e-4  # usado pelo train para param groups
    return model


def count_params(model):
    """(total, treináveis) em milhões."""
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad) / 1e6
    return total, trainable
