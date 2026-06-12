"""
data_loader.py
==============
Dataset loading and MediaPipe landmark feature extraction
for ASL Sign Language Recognition.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ─────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────

def extract_landmarks(image_path: str) -> np.ndarray | None:
    """
    Extract 21 hand landmarks (42 features: x, y per landmark)
    from an image using MediaPipe.

    Returns None if no hand is detected.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.3
    ) as hands:
        results = hands.process(img_rgb)
        if results.multi_hand_landmarks:
            coords = []
            for lm in results.multi_hand_landmarks[0].landmark:
                coords.extend([lm.x, lm.y])
            return np.array(coords)   # shape: (42,)
    return None


def load_image_for_cnn(image_path: str, target_size: tuple = (64, 64)) -> np.ndarray | None:
    """
    Load and preprocess an image for CNN input.
    Returns float32 array normalised to [0, 1].
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, target_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


# ─────────────────────────────────────────────
# Dataset Loader
# ─────────────────────────────────────────────

def load_dataset(
    dataset_path: str,
    labels: list[str],
    source_name: str = "dataset",
    max_per_class: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load images from a folder-per-class dataset.

    Parameters
    ----------
    dataset_path   : Root directory (each sub-folder = one class label).
    labels         : List of class folder names to load.
    source_name    : Display name used in progress bar.
    max_per_class  : Cap on images per class (None = no cap).

    Returns
    -------
    X_landmarks : (N, 42)   – MediaPipe landmark features
    X_images    : (N, 64, 64, 3) – normalised RGB images
    y           : (N,)      – string labels (lowercased)
    """
    X_landmarks, X_images, y = [], [], []
    skipped = 0

    for label in tqdm(labels, desc=f"Loading {source_name}"):
        class_path = os.path.join(dataset_path, label)
        if not os.path.exists(class_path):
            print(f"  ⚠️  Missing: {class_path}")
            continue

        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if max_per_class:
            images = images[:max_per_class]

        for img_file in images:
            img_path  = os.path.join(class_path, img_file)
            landmarks = extract_landmarks(img_path)
            img_cnn   = load_image_for_cnn(img_path)

            if landmarks is not None and img_cnn is not None:
                X_landmarks.append(landmarks)
                X_images.append(img_cnn)
                y.append(label.lower())
            else:
                skipped += 1

    print(f"  ✅ {source_name}: {len(y)} loaded, {skipped} skipped")
    return np.array(X_landmarks), np.array(X_images), np.array(y)
