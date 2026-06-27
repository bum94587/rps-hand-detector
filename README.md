# Rock Paper Scissors — Hand Gesture Detector

Play Rock Paper Scissors against your computer using your webcam. A custom CNN trained on your own hand images recognizes your gesture in real time.

## How it works

1. **Capture** — Record training images of your hand using your webcam.
2. **Train** — Fine-tune a small CNN (`RpsNet`) on the captured images.
3. **Play** — Run the game; the model predicts your gesture at the end of a countdown.

## Requirements

- Python 3.10
- [uv](https://github.com/astral-sh/uv) (package manager)
- A webcam

## Setup

```bash
uv sync --native-tls
```

## Usage

Run the three steps in order:

### 1. Capture training images

```bash
uv run capture.py
```

- Hold up your hand in front of the webcam.
- Press **R**, **P**, or **S** to save a Rock, Paper, or Scissors image.
- Press **Q** to quit.
- Aim for **100–200 images per class**, saved to `data/{rock,paper,scissors}/`.

### 2. Train the model

```bash
uv run train.py
```

- Splits data 80/20 train/val with augmentation (flip, rotation, color jitter, crop).
- Saves the best checkpoint to `models/gesture_model.pt`.
- Early-stops after `PATIENCE` epochs without validation improvement.

### 3. Play the game

```bash
uv run game.py
```

- Press **SPACE** to start a round.
- Hold your gesture during the countdown.
- Press **Q** to quit.

## Project structure

```
├── capture.py          # Webcam image capture tool
├── train.py            # Model training script
├── game.py             # Game logic and real-time inference
├── model.py            # RpsNet architecture and tuneable config
├── data/
│   ├── rock/
│   ├── paper/
│   └── scissors/
└── models/
    └── gesture_model.pt
```

## Tuning the model

All tuneable constants live in [model.py](model.py). Edit them and retrain:

| Constant   | Default | Description                               |
|------------|---------|-------------------------------------------|
| `IMG_SIZE` | `64`    | Input resolution (must be divisible by 8) |
| `DROPOUT`  | `0.5`   | Dropout before classifier head            |
| `LR`       | `1e-3`  | Adam learning rate                        |

## Dependencies

| Package        | Version     |
|----------------|-------------|
| opencv-python  | ≥ 4.8.0     |
| mediapipe      | 0.10.14     |
| torch          | ≥ 2.0.0     |
| torchvision    | ≥ 0.15.0    |
| numpy          | ≥ 1.24, < 2 |
| pillow         | ≥ 10.0.0    |
