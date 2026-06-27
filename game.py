"""
Rock Paper Scissors — main game.

Usage:
    uv run game.py

Requirements: run capture.py then train.py first to create models/gesture_model.pt

Controls:
    SPACE  — start a round (3-second countdown, then reads your gesture)
    Q      — quit
"""
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model import IMG_SIZE, LABELS, RpsNet, get_device

MODEL_PATH  = "models/gesture_model.pt"
MARGIN      = 0.25      # bounding-box padding fraction
CONF_THRESH = 0.65      # minimum confidence to accept a prediction
COUNTDOWN   = 3         # seconds before the gesture is captured

BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}

# BGR colours
WHITE  = (255, 255, 255)
GREEN  = (0, 220, 0)
RED    = (0, 0, 220)
YELLOW = (0, 220, 220)
CYAN   = (220, 220, 0)
GREY   = (160, 160, 160)


# ── helpers ──────────────────────────────────────────────────────────────────

def load_model(device):
    if not os.path.exists(MODEL_PATH):
        return None
    model = RpsNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model


def crop_hand(frame, landmarks):
    h, w = frame.shape[:2]
    xs = [lm.x for lm in landmarks.landmark]
    ys = [lm.y for lm in landmarks.landmark]
    x1 = max(0, int((min(xs) - MARGIN) * w))
    x2 = min(w, int((max(xs) + MARGIN) * w))
    y1 = max(0, int((min(ys) - MARGIN) * h))
    y2 = min(h, int((max(ys) + MARGIN) * h))
    crop = frame[y1:y2, x1:x2]
    return (crop, (x1, y1, x2, y2)) if crop.size else (None, None)


@torch.no_grad()
def predict(model, crop, device):
    """Return (label, confidence) for a BGR crop."""
    img = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    probs  = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
    idx    = int(np.argmax(probs))
    return LABELS[idx], float(probs[idx])


def winner(player, computer):
    if player == computer:
        return "Tie"
    return "You Win!" if BEATS[player] == computer else "CPU Wins!"


def draw_text(frame, text, pos, scale=0.8, color=WHITE, thickness=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    device = get_device()
    model  = load_model(device)

    if model is None:
        print(f"Model not found at {MODEL_PATH}.")
        print("Run capture.py then train.py first.")
        return

    print(f"Model loaded (device={device}). Press SPACE to play, Q to quit.")

    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils
    hands    = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    score = {"player": 0, "cpu": 0, "tie": 0}

    # state machine: idle → countdown → result → idle
    state           = "idle"
    countdown_start = 0.0
    result_until    = 0.0
    last_round      = None   # (player_gesture, cpu_gesture, outcome) | None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        clean = frame.copy()
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res   = hands.process(rgb)
        h, w  = frame.shape[:2]

        hand_crop, bbox = None, None
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            hand_crop, bbox = crop_hand(clean, lm)
            if bbox:
                cv2.rectangle(frame, bbox[:2], bbox[2:], CYAN, 2)

        # ── scoreboard ───────────────────────────────────────────────────────
        score_txt = f"You {score['player']}  |  CPU {score['cpu']}  |  Tie {score['tie']}"
        draw_text(frame, score_txt, (10, 30), scale=0.65)

        # ── state: idle ───────────────────────────────────────────────────────
        if state == "idle":
            if hand_crop is not None:
                label, conf = predict(model, hand_crop, device)
                color = GREEN if conf >= CONF_THRESH else YELLOW
                draw_text(frame, f"{label}  {conf:.0%}", (10, h - 40), color=color)

            draw_text(frame, "SPACE=Play  Q=Quit", (10, h - 12), scale=0.45, color=GREY)

        # ── state: countdown ─────────────────────────────────────────────────
        elif state == "countdown":
            elapsed   = time.time() - countdown_start
            remaining = COUNTDOWN - elapsed

            if remaining > 0:
                big = str(int(remaining) + 1)
                draw_text(frame, big, (w // 2 - 30, h // 2 + 20), scale=4.0, color=GREEN, thickness=5)
                draw_text(frame, "Show your gesture!", (w // 2 - 130, h // 2 + 80), scale=0.7)
            else:
                cpu_gesture = random.choice(LABELS)
                if hand_crop is not None:
                    label, conf = predict(model, hand_crop, device)
                    if conf >= CONF_THRESH:
                        outcome    = winner(label, cpu_gesture)
                        last_round = (label, cpu_gesture, outcome)
                        key_map    = {"You Win!": "player", "CPU Wins!": "cpu", "Tie": "tie"}
                        score[key_map[outcome]] += 1
                        print(f"You: {label}  CPU: {cpu_gesture}  -> {outcome}")
                    else:
                        last_round = None
                        print(f"Low confidence ({conf:.0%}) -- round skipped.")
                else:
                    last_round = None
                    print("No hand detected -- round skipped.")

                state        = "result"
                result_until = time.time() + 3.5

        # ── state: result ─────────────────────────────────────────────────────
        elif state == "result":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, h // 2 - 90), (w, h // 2 + 90), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

            if last_round:
                p_gest, c_gest, outcome = last_round
                result_color = GREEN if outcome == "You Win!" else (RED if outcome == "CPU Wins!" else YELLOW)
                draw_text(frame, f"You:  {p_gest.upper()}",  (30, h // 2 - 40), scale=1.0)
                draw_text(frame, f"CPU:  {c_gest.upper()}", (30, h // 2 + 10),  scale=1.0)
                draw_text(frame, outcome, (w // 2 + 20, h // 2 - 15),
                          scale=1.5, color=result_color, thickness=3)
            else:
                draw_text(frame, "No valid gesture!", (w // 4, h // 2), scale=1.0, color=RED)

            if time.time() > result_until:
                state = "idle"

        cv2.imshow("Rock Paper Scissors", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" ") and state == "idle":
            state           = "countdown"
            countdown_start = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
