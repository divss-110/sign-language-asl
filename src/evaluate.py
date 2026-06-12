"""
evaluate.py
===========
Evaluation utilities: confusion matrix, per-class F1,
model comparison plots, and training history curves.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score


# ─────────────────────────────────────────────
# Training History
# ─────────────────────────────────────────────

def plot_training_history(history, model_name: str, save_path: str | None = None):
    """Plot and optionally save loss + accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Training History", fontsize=14, fontweight="bold")

    color_train, color_val = "royalblue", "coral"

    axes[0].plot(history.history["loss"],     color=color_train, lw=2, label="Train Loss")
    axes[0].plot(history.history["val_loss"], color=color_val,   lw=2, ls="--", label="Val Loss")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["accuracy"],     color=color_train, lw=2, label="Train Accuracy")
    axes[1].plot(history.history["val_accuracy"], color=color_val,   lw=2, ls="--", label="Val Accuracy")
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim([0, 1])
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Confusion Matrix
# ─────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str,
    save_path: str | None = None,
):
    """Plot raw-count and normalised confusion matrices side by side."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, ax=axes[0])
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, ax=axes[1])
    axes[1].set_title("Normalised (per-class recall)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Per-Class F1 Bar Chart
# ─────────────────────────────────────────────

def plot_per_class_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str,
    save_path: str | None = None,
):
    """Bar chart of per-class F1 scores with colour-coded thresholds."""
    print(f"\n📋 CLASSIFICATION REPORT — {model_name}")
    print("=" * 70)
    print(classification_report(y_true, y_pred, target_names=class_names))

    f1_scores = f1_score(y_true, y_pred, average=None)
    colors = ["green" if f > 0.9 else "orange" if f > 0.8 else "red" for f in f1_scores]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(class_names, f1_scores, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(y=0.9,              color="green", ls="--", alpha=0.5,  label="0.90 threshold")
    ax.axhline(y=np.mean(f1_scores), color="blue", ls="--", alpha=0.7,
               label=f"Mean F1: {np.mean(f1_scores):.3f}")
    ax.set_title(f"Per-Class F1 Score — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("ASL Letter")
    ax.set_ylabel("F1 Score")
    ax.set_ylim([0, 1.05])

    patches = [
        mpatches.Patch(color="green",  label="F1 > 0.90"),
        mpatches.Patch(color="orange", label="0.80 < F1 ≤ 0.90"),
        mpatches.Patch(color="red",    label="F1 ≤ 0.80"),
    ]
    ax.legend(handles=patches, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Model Comparison
# ─────────────────────────────────────────────

def plot_model_comparison(
    acc_mlp: float,
    acc_cnn: float,
    loss_mlp: float,
    loss_cnn: float,
    save_path: str | None = None,
):
    """Bar charts comparing accuracy and loss of both models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Model Comparison: Landmark MLP vs CNN", fontsize=14, fontweight="bold")

    axes[0].bar(["Landmark MLP", "CNN"], [acc_mlp, acc_cnn],
                color=["royalblue", "seagreen"], edgecolor="black")
    axes[0].set_title("Test Accuracy")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim([0, 1])
    for i, v in enumerate([acc_mlp, acc_cnn]):
        axes[0].text(i, v + 0.01, f"{v*100:.2f}%", ha="center", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(["Landmark MLP", "CNN"], [loss_mlp, loss_cnn],
                color=["royalblue", "seagreen"], edgecolor="black")
    axes[1].set_title("Test Loss")
    axes[1].set_ylabel("Categorical Cross-Entropy")
    for i, v in enumerate([loss_mlp, loss_cnn]):
        axes[1].text(i, v + 0.005, f"{v:.4f}", ha="center", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()
