"""
Capture training images for rock-paper-scissors.

Usage:
    uv run capture.py

Controls while the window is open:
    R  — save current hand crop as ROCK
    P  — save current hand crop as PAPER
    S  — save current hand crop as SCISSORS
    Q  — quit

Tips:
  - Vary lighting, hand angle, and distance between sessions.
  - Aim for 100–200 images per class for a solid first model.
  - The small preview in the top-right corner shows exactly what gets saved.
"""
import cv2
import mediapipe as mp
import os

from model import IMG_SIZE

DATA_DIR = "data"
LABELS   = ["rock", "paper", "scissors"]
KEY_MAP  = {ord("r"): "rock", ord("p"): "paper", ord("s"): "scissors"}
MARGIN   = 0.25  # fraction of frame to pad around the hand bounding box


def ensure_dirs():
    for label in LABELS:
        os.makedirs(os.path.join(DATA_DIR, label), exist_ok=True)


def count_images() -> dict[str, int]:
    return {
        label: len([f for f in os.listdir(os.path.join(DATA_DIR, label)) if f.endswith(".jpg")])
        for label in LABELS
        if os.path.exists(os.path.join(DATA_DIR, label))
    }


def crop_hand(frame, landmarks):
    """Return (cropped_bgr, bbox) from hand landmarks. bbox = (x1,y1,x2,y2)."""
    h, w = frame.shape[:2]
    xs = [lm.x for lm in landmarks.landmark]
    ys = [lm.y for lm in landmarks.landmark]
    x1 = max(0, int((min(xs) - MARGIN) * w))
    x2 = min(w, int((max(xs) + MARGIN) * w))
    y1 = max(0, int((min(ys) - MARGIN) * h))
    y2 = min(h, int((max(ys) + MARGIN) * h))
    crop = frame[y1:y2, x1:x2]
    return (crop, (x1, y1, x2, y2)) if crop.size else (None, None)


def main():
    ensure_dirs()

    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils
    hands    = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Capture mode ready. Show your hand and press R / P / S to save. Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        clean     = frame.copy()           # landmark-free copy for saving
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result    = hands.process(rgb)
        h, w      = frame.shape[:2]

        hand_crop = None
        bbox      = None

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            hand_crop, bbox = crop_hand(clean, lm)
            if bbox:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)

        # Counts overlay
        counts = count_images()
        y_off = 30
        for label in LABELS:
            cv2.putText(frame, f"{label}: {counts.get(label, 0)} imgs",
                        (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_off += 24

        # Preview thumbnail — shows exactly what will be saved
        if hand_crop is not None and hand_crop.size:
            thumb = cv2.resize(hand_crop, (128, 128))
            frame[0:128, w - 128:w] = thumb
            cv2.rectangle(frame, (w - 128, 0), (w, 128), (0, 220, 255), 2)
            cv2.putText(frame, "preview", (w - 125, 144),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

        status = "Hand detected — press R/P/S" if hand_crop is not None else "No hand detected"
        cv2.putText(frame, status, (10, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0) if hand_crop is not None else (0, 0, 255), 2)
        cv2.putText(frame, "R=Rock  P=Paper  S=Scissors  Q=Quit",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        cv2.imshow("Capture Training Images", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in KEY_MAP:
            if hand_crop is not None and hand_crop.size:
                label    = KEY_MAP[key]
                save_dir = os.path.join(DATA_DIR, label)
                idx      = counts.get(label, 0)
                path     = os.path.join(save_dir, f"{label}_{idx:05d}.jpg")
                save_img = cv2.resize(hand_crop, (IMG_SIZE, IMG_SIZE))
                cv2.imwrite(path, save_img)
                print(f"Saved {path}")
            else:
                print("No hand in frame — nothing saved.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
