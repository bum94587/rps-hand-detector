# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```
uv run capture.py   # capture training images from webcam (R/P/S keys to save, Q to quit)
uv run train.py     # train the CNN on captured images
uv run game.py      # play the game (SPACE to start a round, Q to quit)
```

Install dependencies (requires `--native-tls` on this machine):

```
uv sync --native-tls
```

## Workflow

The pipeline runs in three sequential steps:

1. **capture.py** — opens the webcam, uses MediaPipe to detect and crop the hand bounding box, saves JPGs to `data/{rock,paper,scissors}/` at `IMG_SIZE×IMG_SIZE`. Aim for 100–200 images per class.
2. **train.py** — loads images from `data/`, splits 80/20 train/val, applies augmentation (flip, rotation, color jitter, crop), trains `RpsNet`, saves the best checkpoint to `models/gesture_model.pt`. Early stops after `PATIENCE` epochs without validation improvement.
3. **game.py** — loads `models/gesture_model.pt`, runs a state machine (idle → countdown → result → idle), predicts the player's gesture at the end of the countdown using the trained CNN, compares it against a random CPU choice.

## Architecture

All tuneable constants live in **`model.py`** — change them there and retrain:

- `IMG_SIZE` — input resolution (default 64). Must be divisible by 8 due to three `MaxPool2d(2)` layers.
- `DROPOUT`, `LR` — regularisation and learning rate.
- `LABELS = ["paper", "rock", "scissors"]` — **must stay alphabetical**; this order is the ground truth for class indices and must match the sorted directory listing used during training.

**`RpsNet`** is a three-block CNN (Conv→BN→ReLU→MaxPool) followed by a two-layer classifier head. The flattened size after the feature blocks is `128 * (IMG_SIZE//8)**2`.

`crop_hand()` is intentionally duplicated in `capture.py` and `game.py` so each script is self-contained; keep both in sync if you change the bounding-box logic.
