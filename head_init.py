from __future__ import annotations

import os
import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

_CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
_CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def _make_balanced_subset(dataset, n_classes: int, samples_per_class: int):
    """Возвращает Subset с ровно samples_per_class примерами из каждого класса."""
    counts = [0] * n_classes
    indices = []
    for idx, label in enumerate(dataset.targets):
        if counts[label] < samples_per_class:
            indices.append(idx)
            counts[label] += 1
        if all(c == samples_per_class for c in counts):
            break
    return Subset(dataset, indices)


def init_last_layer(layer: nn.Linear) -> None:
    """
    Инициализация весов финального слоя как центроидов классов.
    Используется 40 изображений на класс (всего 4000 семплов).
    Признаки нормализуются перед усреднением, финальные прототипы не нормализуются.
    """
    torch.manual_seed(42)

    n_classes = layer.out_features      # 100
    in_features = layer.in_features     # 512
    samples_per_class = 40              # 40 * 100 = 4000 < 8192
    data_dir = os.environ.get("CIFAR100_DATA_DIR", "./data")
    batch_size = 256
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(mean=_CIFAR100_MEAN, std=_CIFAR100_STD),
    ])

    full_train = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform)
    subset = _make_balanced_subset(full_train, n_classes, samples_per_class)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

    backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.eval().to(device)

    sums = torch.zeros(n_classes, in_features, device=device)
    counts = torch.zeros(n_classes, device=device)

    print(f"[head_init] Building prototypes from {len(subset)} images ({samples_per_class}/class)")
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Prototypes", leave=False):
            images = images.to(device)
            features = backbone(images)                     # (B, 512)
            features = features / (features.norm(dim=1, keepdim=True) + 1e-8)  # L2-нормировка
            sums.index_add_(0, labels.to(device), features)
            counts.index_add_(0, labels.to(device), torch.ones(len(labels), device=device))

    prototypes = sums / counts[:, None]   # усреднение, финальной нормализации НЕТ

    with torch.no_grad():
        layer.weight.copy_(prototypes.to(device=layer.weight.device, dtype=layer.weight.dtype))
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)