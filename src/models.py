"""
models.py
=========
Model architecture definitions for ASL Sign Language Recognition.

Two models:
  1. Landmark MLP  – takes 42 MediaPipe landmark coordinates as input.
  2. CNN           – takes raw 64×64 RGB images as input.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


def build_landmark_mlp(input_dim: int = 42, num_classes: int = 24) -> keras.Model:
    """
    Landmark-based Multi-Layer Perceptron.

    Architecture: Dense(256) → BN → ReLU → Dropout(0.3)  ×2
                  Dense(128) → BN → ReLU → Dropout(0.2)
                  Dense(num_classes, softmax)

    Parameters
    ----------
    input_dim   : Number of landmark features (default 42 = 21 landmarks × x,y).
    num_classes : Number of output classes.
    """
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.3),

        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.3),

        layers.Dense(128),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation="softmax"),
    ], name="Landmark_MLP")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn(input_shape: tuple = (64, 64, 3), num_classes: int = 24) -> keras.Model:
    """
    Convolutional Neural Network on raw images.

    Architecture:
      Block 1 : Conv(32) → BN → Conv(32) → MaxPool → Dropout(0.25)
      Block 2 : Conv(64) → BN → Conv(64) → MaxPool → Dropout(0.25)
      Block 3 : Conv(128)→ BN → Conv(128)→ GlobalAvgPool → Dropout(0.4)
      Head    : Dense(256) → Dropout(0.3) → Dense(num_classes, softmax)

    Parameters
    ----------
    input_shape : (H, W, C) of input images.
    num_classes : Number of output classes.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),

        # Classifier head
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="CNN_Image")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
