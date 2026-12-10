import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from model import create_model

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class XrayDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        return image, int(row["label"])


def make_metrics(y_true, probabilities):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y_true, probabilities))
    except ValueError:
        auc = None
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "sensitivity_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
        "threshold": 0.5,
        "classification_report": classification_report(
            y_true, predictions, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        ),
    }


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, all_labels, all_probs = 0.0, [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            probs = torch.softmax(logits.detach(), dim=1)[:, 1]
            total_loss += loss.item() * images.size(0)
            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    return total_loss / len(loader.dataset), all_labels, all_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="datasets/processed/manifest.csv")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    seed_everything()
    manifest = pd.read_csv(args.manifest)
    required = {"path", "label", "split"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest must contain columns: {required}")

    frames = {s: manifest[manifest.split == s].copy() for s in ["train", "val", "test"]}
    if any(frames[s].empty for s in frames):
        raise ValueError("Manifest must contain non-empty train, val, and test splits.")

    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA GPU is available.")
    print("Device:", device)
    if device.type == "cpu":
        print("NOTICE: CPU training may be very slow. Prefer a Colab GPU for full training.")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_ds = XrayDataset(frames["train"], train_tf)
    val_ds = XrayDataset(frames["val"], eval_tf)
    test_ds = XrayDataset(frames["test"], eval_tf)

    # Windows-friendly num_workers=0 avoids multiprocessing setup problems.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    counts = frames["train"]["label"].value_counts().reindex([0, 1], fill_value=0)
    class_weights = len(frames["train"]) / (2.0 * torch.tensor(counts.values, dtype=torch.float32))
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    model = create_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.3
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_path = out / "best_model.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val_loss, val_y, val_probs = run_epoch(model, val_loader, criterion, device)
        val_metrics = make_metrics(val_y, val_probs)
        scheduler.step(val_loss)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_sensitivity": val_metrics["sensitivity_recall"],
            "val_specificity": val_metrics["specificity"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
        }
        history.append(row)
        print(json.dumps(row, indent=2))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "mean": MEAN,
                "std": STD,
                "input_size": 224,
                "epoch": epoch,
                "val_loss": val_loss,
            }, best_path)

    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)

    # Final test evaluation: run only after selecting the checkpoint on validation.
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_y, test_probs = run_epoch(model, test_loader, criterion, device)
    test_metrics = make_metrics(test_y, test_probs)
    test_metrics["test_loss"] = test_loss
    with (out / "test_metrics.json").open("w") as f:
        json.dump(test_metrics, f, indent=2)
    print("\nFinal held-out test metrics:")
    print(json.dumps({k: v for k, v in test_metrics.items()
                       if k != "classification_report"}, indent=2))

    y_pred = (np.asarray(test_probs) >= 0.5).astype(int)
    cm = confusion_matrix(test_y, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("MedVision AI — Test Confusion Matrix")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    print(f"\nSaved best model and reports in: {out.resolve()}")


if __name__ == "__main__":
    main()
