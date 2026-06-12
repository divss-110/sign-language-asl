"""
inference.py
============
Real-time ASL sign language inference using a webcam and MediaPipe.

Usage:
    python inference.py --model_path models/cnn_final.keras \
                        --labels_path models/label_classes.npy \
                        --mode cnn

Press 'q' to quit the webcam window.
"""

import argparse
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ─────────────────────────────────────────────
# Prediction Helpers
# ─────────────────────────────────────────────

def predict_cnn(frame_bgr: np.ndarray, model, label_classes: np.ndarray):
    """
    Detect hand, crop bounding box, resize to 64×64, and classify with CNN.

    Returns (letter, confidence) or (None, 0.0) if no hand found.
    """
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = frame_bgr.shape[:2]

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        results = hands.process(img_rgb)
        if not results.multi_hand_landmarks:
            return None, 0.0

        lms      = results.multi_hand_landmarks[0].landmark
        x_coords = [lm.x for lm in lms]
        y_coords = [lm.y for lm in lms]
        pad      = 0.2

        x1 = max(0, int((min(x_coords) - pad) * w))
        x2 = min(w, int((max(x_coords) + pad) * w))
        y1 = max(0, int((min(y_coords) - pad) * h))
        y2 = min(h, int((max(y_coords) + pad) * h))

        hand_crop = frame_bgr[y1:y2, x1:x2]
        if hand_crop.size == 0:
            return None, 0.0

        img = cv2.resize(hand_crop, (64, 64))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        pred       = model.predict(img[np.newaxis], verbose=0)
        class_idx  = int(np.argmax(pred))
        confidence = float(pred[0][class_idx])
        letter     = label_classes[class_idx]

    return letter, confidence


def predict_mlp(frame_bgr: np.ndarray, model, label_classes: np.ndarray):
    """
    Extract 21 MediaPipe landmarks from frame and classify with MLP.

    Returns (letter, confidence) or (None, 0.0) if no hand found.
    """
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands:
        results = hands.process(img_rgb)
        if not results.multi_hand_landmarks:
            return None, 0.0

        coords = []
        for lm in results.multi_hand_landmarks[0].landmark:
            coords.extend([lm.x, lm.y])
        features = np.array(coords)[np.newaxis]  # (1, 42)

    pred       = model.predict(features, verbose=0)
    class_idx  = int(np.argmax(pred))
    confidence = float(pred[0][class_idx])
    letter     = label_classes[class_idx]

    return letter, confidence


# ─────────────────────────────────────────────
# Webcam Loop
# ─────────────────────────────────────────────

def run_webcam(model, label_classes: np.ndarray, mode: str = "cnn"):
    """Open the default webcam and run live inference. Press 'q' to quit."""
    predict_fn = predict_cnn if mode == "cnn" else predict_mlp

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam.")
        return

    print(f"✅ Running live inference ({mode.upper()}). Press 'q' to quit.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5
    ) as hands_live:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror
            letter, confidence = predict_fn(frame, model, label_classes)

            # Draw skeleton
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands_live.process(img_rgb)
            if results.multi_hand_landmarks:
                for hl in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            # Overlay prediction
            if letter:
                label_text = f"{str(letter).upper()}  ({confidence*100:.1f}%)"
                cv2.putText(frame, label_text, (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            else:
                cv2.putText(frame, "No hand detected", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("ASL Sign Language Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Real-time ASL inference")
    parser.add_argument("--model_path",  type=str, required=True,
                        help="Path to saved .keras model")
    parser.add_argument("--labels_path", type=str, required=True,
                        help="Path to label_classes.npy")
    parser.add_argument("--mode", type=str, choices=["cnn", "mlp"], default="cnn",
                        help="Which model type: cnn or mlp")
    args = parser.parse_args()

    print(f"Loading model from {args.model_path} …")
    model        = tf.keras.models.load_model(args.model_path)
    label_classes = np.load(args.labels_path, allow_pickle=True)
    print(f"Classes: {label_classes}")

    run_webcam(model, label_classes, mode=args.mode)


if __name__ == "__main__":
    main()
