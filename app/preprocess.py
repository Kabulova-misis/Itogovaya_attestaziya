"""Предобработка Fashion-MNIST: нормализация, split 70/15/15, DataLoader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from app.config import BASE_DIR, CLASS_NAMES

DATA_DIR = BASE_DIR / "data" / "fashion_mnist"


class ToFloat01:
    """Приведение тензора к диапазону [0, 1] (ToTensor уже даёт [0,1])."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.clamp(0.0, 1.0)


def cnn_transform(augment: bool = False) -> transforms.Compose:
    ops = []
    if augment:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),  # [0, 1]
            ToFloat01(),
        ]
    )
    return transforms.Compose(ops)


def resnet_transform(augment: bool = False, image_size: int = 64) -> transforms.Compose:
    ops = [transforms.Resize((image_size, image_size))]
    if augment:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            ToFloat01(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(ops)


class GrayToRGBDataset(Dataset):
    """Оборачивает grayscale PIL в RGB до transform для ResNet."""

    def __init__(self, base: Dataset, transform=None):
        self.base = base
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx]
        if hasattr(img, "convert"):
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _split_indices(n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    return train_idx, val_idx, test_idx


def load_raw_pil(download: bool = True) -> datasets.FashionMNIST:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Объединяем официальные train+test, затем режем 70/15/15 сами.
    train_part = datasets.FashionMNIST(str(DATA_DIR), train=True, download=download)
    test_part = datasets.FashionMNIST(str(DATA_DIR), train=False, download=download)
    return train_part, test_part


class ConcatFashion(Dataset):
    def __init__(self, parts: list[datasets.FashionMNIST]):
        self.parts = parts
        self.cum = []
        total = 0
        for p in parts:
            total += len(p)
            self.cum.append(total)

    def __len__(self) -> int:
        return self.cum[-1]

    def __getitem__(self, idx: int):
        for i, end in enumerate(self.cum):
            if idx < end:
                start = 0 if i == 0 else self.cum[i - 1]
                return self.parts[i][idx - start]
        raise IndexError(idx)


def build_loaders(
    architecture: str = "simple_cnn",
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
    download: bool = True,
) -> dict:
    train_part, test_part = load_raw_pil(download=download)
    combined = ConcatFashion([train_part, test_part])
    train_idx, val_idx, test_idx = _split_indices(len(combined), seed=seed)

    is_resnet = architecture.lower() in {"resnet18", "resnet18_tl", "resnet"}
    resnet_size = 64

    def make_subset(indices, train_mode: bool):
        # Базовый датасет без transform — PIL-изображения.
        base = ConcatFashion(
            [
                datasets.FashionMNIST(str(DATA_DIR), train=True, download=False),
                datasets.FashionMNIST(str(DATA_DIR), train=False, download=False),
            ]
        )
        if is_resnet:
            # 64×64 вместо 224×224: AdaptiveAvgPool ResNet допускает любой размер,
            # а на CPU 224×224 делает эпоху недопустимо долгой.
            tfm = resnet_transform(augment=train_mode, image_size=resnet_size)
            wrapped = GrayToRGBDataset(base, transform=tfm)
            return Subset(wrapped, indices)
        tfm = cnn_transform(augment=train_mode)
        base_tf = ConcatFashion(
            [
                datasets.FashionMNIST(str(DATA_DIR), train=True, download=False, transform=tfm),
                datasets.FashionMNIST(str(DATA_DIR), train=False, download=False, transform=tfm),
            ]
        )
        return Subset(base_tf, indices)

    train_ds = make_subset(train_idx.tolist(), train_mode=True)
    val_ds = make_subset(val_idx.tolist(), train_mode=False)
    test_ds = make_subset(test_idx.tolist(), train_mode=False)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "sizes": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
            "total": len(combined),
        },
        "indices": {
            "train": train_idx.tolist(),
            "val": val_idx.tolist(),
            "test": test_idx.tolist(),
        },
        "class_names": CLASS_NAMES,
    }
    return loaders


def array_to_tensor_cnn(image: np.ndarray, invert: bool | None = None) -> tuple[torch.Tensor, bool]:
    """image: HxW или HxWxC → [1,1,28,28] float в [0,1].

    invert=None — авто: Fashion-MNIST = светлый объект на тёмном фоне.
    Если медиана яркости > 0.5 (тёмный объект на белом), инвертируем.
    Возвращает (tensor, was_inverted).
    """
    arr = image.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if invert is None:
        invert = float(np.median(arr)) > 0.5
    if invert:
        arr = 1.0 - arr
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    if tensor.shape[-2:] != (28, 28):
        tensor = torch.nn.functional.interpolate(tensor, size=(28, 28), mode="bilinear", align_corners=False)
    return tensor, bool(invert)


def array_to_tensor_resnet(
    image: np.ndarray, image_size: int = 64, invert: bool | None = None
) -> tuple[torch.Tensor, bool]:
    from PIL import Image

    arr = image.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    if arr.ndim == 3:
        gray = arr.mean(axis=2)
    else:
        gray = arr
    if invert is None:
        invert = float(np.median(gray)) > 0.5
    if invert:
        gray = 1.0 - gray
    pil = Image.fromarray((gray * 255).astype(np.uint8)).convert("RGB")
    tfm = resnet_transform(augment=False, image_size=image_size)
    return tfm(pil).unsqueeze(0), bool(invert)
