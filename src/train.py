"""
train.py
========
Training pipeline for ASL Sign Language Recognition.

Usage (local):
    python train.py --kaggle_path /data/asl_alphabet_train \
                    --epochs 50 --batch_size 32

On Google Colab, the notebook already handles data mounting;
use this script for local / server training.
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from data_loader import load_dataset
from models import build_landmark_mlp, build_cnn


# ─────────────────────────────────────────────
# Default Labels
# ─────────────────────────────────────────────

DEFAULT_LABELS = [
    "a","b","c","d","e","f","g","h","i","k",
    "l","m","n","o","p","q","r","s","t","u",
    "v","w","x","y",
]


# ─────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────

def get_callbacks(model_name: str, save_dir: str = "models") -> list:
    os.makedirs(save_dir, exist_ok=True)
    return [
        EarlyStopping(
            monitor="val_loss", patience=10,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=5, min_lr=1e-6, verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(save_dir, f"{model_name}_best.keras"),
            save_best_only=True, monitor="val_accuracy", verbose=0
        ),
    ]


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main(args):
    np.random.seed(42)
    tf.random.set_seed(42)

    # ── Load data ───────────────────────────────
    print("Loading dataset …")
    X_landmarks, X_images, y_raw = load_dataset(
        dataset_path=args.kaggle_path,
        labels=DEFAULT_LABELS,
        source_name="Kaggle",
        max_per_class=args.max_per_class,
    )

    # ── Encode labels ───────────────────────────
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    num_classes = len(le.classes_)
    print(f"Classes ({num_classes}): {le.classes_}")

    y_onehot = tf.keras.utils.to_categorical(y_encoded, num_classes=num_classes)
    np.save(os.path.join(args.save_dir, "label_classes.npy"), le.classes_)

    # ── Split: 70 / 15 / 15 ─────────────────────
    X_lm_train, X_lm_tmp, X_img_train, X_img_tmp, y_train, y_tmp = train_test_split(
        X_landmarks, X_images, y_onehot,
        test_size=0.30, random_state=42, stratify=y_encoded
    )
    y_tmp_enc = np.argmax(y_tmp, axis=1)
    X_lm_val, X_lm_test, X_img_val, X_img_test, y_val, y_test = train_test_split(
        X_lm_tmp, X_img_tmp, y_tmp,
        test_size=0.50, random_state=42, stratify=y_tmp_enc
    )
    print(f"Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")

    # ── Build models ────────────────────────────
    model_mlp = build_landmark_mlp(input_dim=42, num_classes=num_classes)
    model_cnn = build_cnn(input_shape=(64, 64, 3), num_classes=num_classes)

    # ── Train MLP ───────────────────────────────
    print("\nTraining Landmark MLP …")
    history_mlp = model_mlp.fit(
        X_lm_train, y_train,
        validation_data=(X_lm_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=get_callbacks("landmark_mlp", args.save_dir),
        verbose=1,
    )

    # ── Train CNN ───────────────────────────────
    print("\nTraining CNN …")
    history_cnn = model_cnn.fit(
        X_img_train, y_train,
        validation_data=(X_img_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=get_callbacks("cnn", args.save_dir),
        verbose=1,
    )

    # ── Evaluate ────────────────────────────────
    loss_mlp, acc_mlp = model_mlp.evaluate(X_lm_test,  y_test, verbose=0)
    loss_cnn, acc_cnn = model_cnn.evaluate(X_img_test, y_test, verbose=0)

    print("\n" + "=" * 50)
    print("📊 TEST SET RESULTS")
    print("=" * 50)
    print(f"  Landmark MLP  → Loss: {loss_mlp:.4f} | Accuracy: {acc_mlp*100:.2f}%")
    print(f"  CNN (Images)  → Loss: {loss_cnn:.4f} | Accuracy: {acc_cnn*100:.2f}%")
    print("=" * 50)

    best_name = "Landmark MLP" if acc_mlp >= acc_cnn else "CNN"
    print(f"\n🏆 Best Model: {best_name}")

    # ── Save final models ───────────────────────
    os.makedirs(args.save_dir, exist_ok=True)
    model_mlp.save(os.path.join(args.save_dir, "landmark_mlp_final.keras"))
    model_cnn.save(os.path.join(args.save_dir, "cnn_final.keras"))
    print("✅ Models saved to", args.save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ASL sign language models")
    parser.add_argument("--kaggle_path", type=str, required=True,
                        help="Path to Kaggle asl_alphabet_train folder")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_per_class", type=int, default=200)
    parser.add_argument("--save_dir", type=str, default="models")
    args = parser.parse_args()
    main(args)
