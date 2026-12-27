#!/usr/bin/env python3
# scripts/train_classifier.py
#
# Fine-tunes an EfficientNet-B4 binary classifier (real vs. synthetic) and saves
# a checkpoint compatible with trueframe/pipeline/deep_learning.py.
#
# Expected data layout (torchvision ImageFolder):
#   <train-dir>/real/*.jpg
#   <train-dir>/synthetic/*.jpg
#   <val-dir>/real/*.jpg
#   <val-dir>/synthetic/*.jpg
#
# Requirements: pip install -e ".[dl]"  (torch, torchvision, timm)
# Note: default uses ImageNet pretrained weights, which requires network access
# on the first run. Pass --no-pretrained to train from scratch offline.
#
# This script does not download datasets. Point it at data you are allowed to use.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trueframe.evaluation import roc_auc_score  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune EfficientNet-B4 for TrueFrame.",
    )
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--output", required=True, help="Checkpoint .pt destination.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--input-size", type=int, default=380)
    parser.add_argument("--model-name", default="efficientnet_b4")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--no-pretrained", action="store_true",
        help="Do not download/use ImageNet pretrained weights.",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    try:
        import timm
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
    except Exception as exc:
        print(
            f"Error: deep learning dependencies missing ({exc}). "
            'Install with: pip install -e ".[dl]"',
            file=sys.stderr,
        )
        return 2

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_dir, val_dir = Path(args.train_dir), Path(args.val_dir)
    if not train_dir.is_dir() or not val_dir.is_dir():
        print("Error: --train-dir and --val-dir must exist.", file=sys.stderr)
        return 2

    train_tf = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=val_tf)

    if train_ds.class_to_idx != {"real": 0, "synthetic": 1}:
        print(
            f"Error: expected class folders 'real' and 'synthetic', got "
            f"{train_ds.class_to_idx}",
            file=sys.stderr,
        )
        return 2
    if len(val_ds) == 0 or len(train_ds) == 0:
        print("Error: dataset is empty.", file=sys.stderr)
        return 2

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device == "cuda"),
    )

    model = timm.create_model(
        args.model_name,
        pretrained=not args.no_pretrained,
        num_classes=1,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auc: float | None = None
    best_state = None
    best_epoch = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            targets = labels.float().to(device)
            optimizer.zero_grad()
            logits = model(images).squeeze(1)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)
        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))

        model.eval()
        val_labels: list[int] = []
        val_probs: list[float] = []
        with torch.no_grad():
            for images, labels in val_loader:
                logits = model(images.to(device)).squeeze(1)
                probs = torch.sigmoid(logits).cpu().numpy().tolist()
                val_probs.extend(float(p) for p in probs)
                val_labels.extend(int(label) for label in labels.tolist())

        auc = roc_auc_score(val_labels, val_probs)
        val_acc = (
            sum(int((p >= 0.5) == (y == 1)) for p, y in zip(val_probs, val_labels))
            / max(1, len(val_labels))
        )
        auc_text = f"{auc:.4f}" if auc is not None else "n/a"
        print(
            f"epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  "
            f"val_acc={val_acc:.4f}  val_auc={auc_text}"
        )
        if auc is not None and (best_auc is None or auc > best_auc):
            best_auc = auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        print("Error: validation set must contain both real and synthetic images.", file=sys.stderr)
        return 2

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": best_state,
        "model_name": args.model_name,
        "num_classes": 1,
        "input_size": args.input_size,
        "threshold": 0.5,
        "class_to_idx": train_ds.class_to_idx,
        "metrics": {
            "best_val_auc_roc": best_auc,
            "best_epoch": best_epoch,
            "epochs": args.epochs,
        },
    }
    torch.save(checkpoint, output_path)
    print(f"\nSaved checkpoint to {output_path}")
    print(json.dumps(checkpoint["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
