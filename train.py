"""Steel surface defect detection with Faster R-CNN and an EfficientNet-B3 backbone.

Trains on Pascal VOC-style annotations (NEU-DET layout) and writes a Kaggle-style
submission CSV for an unlabeled image folder.
"""

from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET
from typing import Any

import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.transforms import functional as F
from tqdm import tqdm

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
# torchvision detection models reserve index 0 for background, so classes start at 1.
LABEL_MAP = {name: i + 1 for i, name in enumerate(CLASSES)}
REV_LABEL_MAP = {i: name for name, i in LABEL_MAP.items()}
NUM_CLASSES = len(CLASSES) + 1


def _xml_text(node: ET.Element, path: str) -> str:
    found = node.find(path)
    if found is None or found.text is None:
        raise ValueError(f"missing <{path}> in annotation")
    return found.text


class NEUDETDataset(Dataset):
    """Images (.jpg) with optional Pascal VOC XML annotations of the same file stem."""

    def __init__(self, img_dir: str, ann_dir: str | None = None, transforms: Any = None) -> None:
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.transforms = transforms
        self.imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], str]:
        img_name = self.imgs[idx]
        image = Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")
        target: dict[str, torch.Tensor] = {}

        if self.ann_dir:
            stem = os.path.splitext(img_name)[0]
            tree = ET.parse(os.path.join(self.ann_dir, stem + ".xml"))
            boxes, labels = [], []
            for obj in tree.getroot().findall("object"):
                coords = [int(float(_xml_text(obj, f"bndbox/{k}"))) for k in ("xmin", "ymin", "xmax", "ymax")]
                boxes.append(coords)
                labels.append(LABEL_MAP[_xml_text(obj, "name")])
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "image_id": torch.tensor([idx]),
            }

        tensor = self.transforms(image) if self.transforms else F.to_tensor(image)
        return tensor, target, img_name


def get_transforms(train: bool) -> Any:
    # Photometric augmentation only: geometric transforms would also need the boxes moved.
    if train:
        return T.Compose([T.ColorJitter(0.2, 0.2, 0.2, 0.1), T.ToTensor()])
    return T.ToTensor()


def get_model(pretrained: bool = True) -> FasterRCNN:
    weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
    backbone = efficientnet_b3(weights=weights).features
    backbone.out_channels = 1536
    # One feature map, five anchor sizes x three aspect ratios per location.
    anchor_gen = AnchorGenerator(sizes=((32, 64, 128, 256, 512),), aspect_ratios=((0.5, 1.0, 2.0),))
    return FasterRCNN(backbone, num_classes=NUM_CLASSES, rpn_anchor_generator=anchor_gen)


def collate_fn(batch: list) -> tuple:
    images, targets, names = zip(*batch)
    return list(images), list(targets), list(names)


def train_model(model: FasterRCNN, loader: DataLoader, device: torch.device, epochs: int, save_path: str) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, targets, _ in tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        print(f"[Epoch {epoch + 1}] loss: {total_loss:.4f}")
        if total_loss < best_loss:
            best_loss = total_loss
            torch.save(model.state_dict(), save_path)
            print(f"Saved checkpoint (loss {best_loss:.4f}) to {save_path}")


@torch.no_grad()
def predict_and_export(model: FasterRCNN, loader: DataLoader, device: torch.device, conf: float, output_csv: str) -> None:
    model.eval()
    rows = []
    for images, _, names in tqdm(loader, desc="Predicting"):
        outputs = model([img.to(device) for img in images])
        for name, out in zip(names, outputs):
            keep = out["scores"] > conf
            boxes = out["boxes"][keep].cpu().numpy().astype(int)
            scores = out["scores"][keep].cpu().numpy()
            labels = out["labels"][keep].cpu().numpy()
            if len(labels) == 0:
                rows.append({"ID": name, "label": "none", "cf": "0", "xmin": "0", "ymin": "0", "xmax": "0", "ymax": "0"})
                continue
            rows.append({
                "ID": name,
                "label": REV_LABEL_MAP[int(labels[0])],
                "cf": " ".join(f"{s:.2f}" for s in scores),
                "xmin": " ".join(map(str, boxes[:, 0])),
                "ymin": " ".join(map(str, boxes[:, 1])),
                "xmax": " ".join(map(str, boxes[:, 2])),
                "ymax": " ".join(map(str, boxes[:, 3])),
            })
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Submission saved to {output_csv}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, help="folder containing train_images/, train_annotations/, validation_images/")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold for exported boxes")
    p.add_argument("--checkpoint", default="best_model.pth")
    p.add_argument("--output", default="submission.csv")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = args.data_root
    train_ds = NEUDETDataset(os.path.join(root, "train_images"), os.path.join(root, "train_annotations"), get_transforms(True))
    test_ds = NEUDETDataset(os.path.join(root, "validation_images"), transforms=get_transforms(False))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = get_model().to(device)
    train_model(model, train_loader, device, args.epochs, args.checkpoint)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    predict_and_export(model, test_loader, device, args.conf, args.output)


if __name__ == "__main__":
    main()
