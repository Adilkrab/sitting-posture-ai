"""MobileNetV3 transfer learning: optional fine-tuning + embedding extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(image_size: int, train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),  # robustness to lighting
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    # no horizontal flip anywhere: it would swap lean_left / lean_right
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths, self.labels = df["path"].tolist(), df["label_id"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def build_backbone(variant: str = "small", num_classes: int | None = None) -> nn.Module:
    if variant == "small":
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    else:
        net = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    if num_classes is not None:
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
    return net


def finetune(train_df: pd.DataFrame, val_df: pd.DataFrame, num_classes: int, cfg: dict) -> nn.Module:
    """Fine-tune MobileNetV3 on the posture labels. Only the last N feature blocks and the
    classifier are unfrozen. Use ONLY training participants here to avoid leakage."""
    mcfg, ft = cfg["mobilenet"], cfg["mobilenet"]["finetune"]
    dev = device()
    net = build_backbone(mcfg["variant"], num_classes)
    for p in net.features.parameters():
        p.requires_grad = False
    for block in net.features[-ft["unfreeze_last_n_blocks"]:]:
        for p in block.parameters():
            p.requires_grad = True
    net.to(dev)

    tl = DataLoader(ImageDataset(train_df, build_transforms(mcfg["image_size"], True)),
                    batch_size=mcfg["batch_size"], shuffle=True)
    vl = DataLoader(ImageDataset(val_df, build_transforms(mcfg["image_size"], False)),
                    batch_size=mcfg["batch_size"])
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=ft["lr"])
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state = 0.0, None
    for epoch in range(ft["epochs"]):
        net.train()
        for x, y in tqdm(tl, desc=f"finetune epoch {epoch + 1}"):
            opt.zero_grad()
            loss = loss_fn(net(x.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
        net.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in vl:
                correct += (net(x.to(dev)).argmax(1).cpu() == y).sum().item()
                total += len(y)
        acc = correct / max(total, 1)
        print(f"epoch {epoch + 1}: val acc {acc:.3f}")
        if acc >= best_acc:
            best_acc, best_state = acc, {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


class Embedder:
    """Produces the pooled feature vector (before the classifier) for an image."""

    def __init__(self, net: nn.Module | None = None, variant: str = "small", image_size: int = 224):
        self.dev = device()
        net = net or build_backbone(variant)
        self.model = nn.Sequential(net.features, net.avgpool, nn.Flatten()).to(self.dev).eval()
        self.transform = build_transforms(image_size, train=False)

    @torch.no_grad()
    def embed_batch(self, images: torch.Tensor) -> np.ndarray:
        return self.model(images.to(self.dev)).cpu().numpy()

    def embed_bgr(self, bgr: np.ndarray) -> np.ndarray:
        img = Image.fromarray(bgr[:, :, ::-1].copy())
        return self.embed_batch(self.transform(img).unsqueeze(0))[0]


def extract_dataset(df: pd.DataFrame, embedder: Embedder, batch_size: int = 32) -> np.ndarray:
    loader = DataLoader(ImageDataset(df, embedder.transform), batch_size=batch_size)
    return np.concatenate([embedder.embed_batch(x) for x, _ in tqdm(loader, desc="MobileNetV3")])
