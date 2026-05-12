"""
augmentation.py — Data augmentation pipeline for CIFAR100 (student-modified).
"""

import torchvision.transforms as T

_CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
_CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def get_transforms(train: bool) -> T.Compose:
    if train:
        # Студент: расширенный пайплайн с RandomCrop, ColorJitter, RandomErasing
        return T.Compose([
            T.Resize(224),
            T.RandomCrop(224, padding=28),           # трансляционная инвариантность
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            T.ToTensor(),
            T.Normalize(mean=_CIFAR100_MEAN, std=_CIFAR100_STD),
            T.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
        ])
    else:
        # Валидационный пайплайн — не менять
        return T.Compose([
            T.Resize(224),
            T.ToTensor(),
            T.Normalize(mean=_CIFAR100_MEAN, std=_CIFAR100_STD),
        ])