"""Dataset & transforms for the Minet v2 mineral classification task.

All images are forced to RGB, resized to 224x224 and ImageNet-normalised.
Training uses RandomResizedCrop + horizontal flip + mild colour jitter.
"""
import sys
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    DATA_PROCESSED,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    PROJECT_ROOT,
)

CACHE_DIR = DATA_PROCESSED / "img256"


def build_transforms(train: bool, img_size: int = IMG_SIZE):
    if train:
        return A.Compose(
            [
                A.RandomResizedCrop(
                    size=(img_size, img_size), scale=(0.7, 1.0), ratio=(0.8, 1.25), p=1.0
                ),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5
                ),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class MineralDataset(Dataset):
    """Reads a split csv with columns filepath,label,class_id,group_id."""

    def __init__(self, csv_path, train: bool = False, img_size: int = IMG_SIZE):
        self.df = pd.read_csv(csv_path)
        self.tf = build_transforms(train, img_size)
        self.root = PROJECT_ROOT

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel = row["filepath"]
        cached = CACHE_DIR / (rel + ".jpg")
        path = cached if cached.exists() else (self.root / rel)
        with Image.open(path) as im:
            img = np.array(im.convert("RGB"))
        img = self.tf(image=img)["image"]
        return img, int(row["class_id"]), rel


def make_loader(csv_path, train: bool, batch_size: int = 32, workers: int = 4, img_size: int = IMG_SIZE):
    ds = MineralDataset(csv_path, train=train, img_size=img_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=False,
    )


if __name__ == "__main__":
    for split, tr in [("train", True), ("val", False)]:
        p = PROJECT_ROOT / "data" / f"{split}.csv"
        dl = make_loader(p, tr, batch_size=8, workers=0)
        x, y, paths = next(iter(dl))
        print(split, "batch:", tuple(x.shape), x.dtype, "y:", y.tolist(), "n=", len(dl.dataset))
