"""
CNN Model Architecture
======================
This is the main file to tweak when experimenting with the model.
After any change here, re-run train.py to retrain.

Things to try:
  IMG_SIZE  : 48 / 64 / 96 / 128 — bigger = more detail, slower
  DROPOUT   : 0.3–0.7 — higher fights overfitting (needs more data)
  Filter counts in conv blocks — double them for a larger model
  Add more Conv+BN+ReLU layers inside a block before the pool
  Replace the final Dense with a smaller/larger value (e.g., 128 or 512)
"""
import torch
import torch.nn as nn

# --- Tweakable config ---
IMG_SIZE    = 64     # pixel width/height fed into the CNN
DROPOUT     = 0.5    # dropout before the classifier head
LR          = 1e-3   # Adam learning rate used in train.py

# Must stay alphabetical (paper < rock < scissors) — matches how data/
# subdirectories are sorted when loading training images.
LABELS      = ["paper", "rock", "scissors"]
NUM_CLASSES = len(LABELS)


class RpsNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3,   32),   # IMG_SIZE → IMG_SIZE/2
            block(32,  64),   # → /4
            block(64, 128),   # → /8
        )

        # After 3 halving pools: IMG_SIZE/8 × IMG_SIZE/8 × 128 channels
        flat = 128 * (IMG_SIZE // 8) * (IMG_SIZE // 8)
        self.classifier = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(flat, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def create_model() -> RpsNet:
    return RpsNet()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
