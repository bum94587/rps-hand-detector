"""
Train the CNN on captured images.

Usage:
    uv run train.py

Requires data/ directories populated by capture.py.
Aim for at least 80 images per class; 200+ gives much better results.

Tune EPOCHS / BATCH_SIZE here, or tweak the architecture in model.py.
"""
import glob
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from model import LABELS, LR, IMG_SIZE, NUM_CLASSES, create_model, get_device

# --- Training hyperparameters ---
EPOCHS           = 30
BATCH_SIZE       = 32
VALIDATION_SPLIT = 0.2   # fraction held out for validation
PATIENCE         = 6     # early-stop after this many epochs without improvement

DATA_DIR   = "data"
MODEL_PATH = "models/gesture_model.pt"


# ── dataset ──────────────────────────────────────────────────────────────────

class GestureDataset(Dataset):
    def __init__(self, paths, label_indices, transform=None):
        self.paths         = paths
        self.label_indices = label_indices
        self.transform     = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            from PIL import Image
            img = self.transform(Image.fromarray(img))
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        return img, self.label_indices[idx]


train_tfm = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.ToTensor(),
])

val_tfm = transforms.Compose([
    transforms.ToTensor(),
])


def load_paths_and_labels():
    paths, label_indices = [], []
    for idx, label in enumerate(LABELS):
        label_dir = os.path.join(DATA_DIR, label)
        files = glob.glob(os.path.join(label_dir, "*.jpg"))
        print(f"  {label}: {len(files)} images  (class {idx})")
        for f in files:
            paths.append(f)
            label_indices.append(idx)
    return paths, label_indices


# ── training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train() if training else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, targets in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(imgs)
            correct    += (logits.argmax(1) == targets).sum().item()
            n          += len(imgs)
    return total_loss / n, correct / n


def main():
    os.makedirs("models", exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    print(f"\nLoading dataset from {DATA_DIR}/")
    paths, label_indices = load_paths_and_labels()

    if not paths:
        print("\nNo images found. Run capture.py first.")
        return

    print(f"\nTotal: {len(paths)} images")

    # Split
    n_val   = max(1, int(len(paths) * VALIDATION_SPLIT))
    n_train = len(paths) - n_val
    rng     = torch.Generator().manual_seed(42)
    full_ds = GestureDataset(paths, label_indices, transform=None)
    train_ds_raw, val_ds_raw = random_split(full_ds, [n_train, n_val], generator=rng)

    # Wrap with transforms
    class TransformSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __len__(self): return len(self.subset)
        def __getitem__(self, idx):
            img, label = self.subset[idx]
            if not isinstance(img, torch.Tensor):
                from PIL import Image
                img = Image.fromarray(
                    cv2.cvtColor(
                        cv2.resize(cv2.imread(self.subset.dataset.paths[self.subset.indices[idx]]),
                                   (IMG_SIZE, IMG_SIZE)),
                        cv2.COLOR_BGR2RGB
                    )
                )
                img = self.transform(img)
            return img, label

    train_loader = DataLoader(
        TransformSubset(train_ds_raw, train_tfm), batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        TransformSubset(val_ds_raw, val_tfm), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model     = create_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_acc  = 0.0
    epochs_no_imp = 0
    print(f"\nTraining for up to {EPOCHS} epochs…\n")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, optimizer, device, training=False)
        scheduler.step(va_loss)

        print(
            f"Epoch {epoch:3d}/{EPOCHS}  "
            f"train {tr_acc:.1%} ({tr_loss:.4f})  "
            f"val {va_acc:.1%} ({va_loss:.4f})  "
            f"[{time.time()-t0:.1f}s]"
        )

        if va_acc > best_val_acc:
            best_val_acc  = va_acc
            epochs_no_imp = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  [saved] val acc {va_acc:.1%}")
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= PATIENCE:
                print(f"\nEarly stop — no improvement for {PATIENCE} epochs.")
                break

    print(f"\nBest val accuracy : {best_val_acc:.1%}")
    print(f"Model saved       : {MODEL_PATH}")


if __name__ == "__main__":
    main()
