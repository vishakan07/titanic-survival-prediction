"""Evaluation metrics, confusion matrix breakdown, and reusable visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CLASS_LABELS = [0, 1]


def _ensure_parent_dir(save_path: str | Path) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def evaluate_model(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    model_name: str = "Decision Tree",
    average: str = "binary",
) -> Dict[str, object]:
    """Compute accuracy, confusion matrix, precision, recall, F1 and report.

    Confusion matrix layout with ``labels=[0, 1]``::

                    Predicted 0   Predicted 1
        Actual 0         TN            FP
        Actual 1         FN            TP

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground truth and predicted labels.
    model_name : str
        Label used in the printed summary.
    average : str
        Averaging mode for precision/recall/F1 (default ``"binary"``).

    Returns
    -------
    dict
        All metrics, the 2x2 confusion matrix, its four components, and the
        classification report as text and as a dictionary.
    """
    actual = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(actual, predicted, labels=CLASS_LABELS)
    tn, fp, fn, tp = cm.ravel()

    results: Dict[str, object] = {
        "model_name": model_name,
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, average=average, zero_division=0)),
        "recall": float(recall_score(actual, predicted, average=average, zero_division=0)),
        "f1_score": float(f1_score(actual, predicted, average=average, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "classification_report_text": classification_report(
            actual, predicted, labels=CLASS_LABELS, zero_division=0
        ),
        "classification_report_dict": classification_report(
            actual, predicted, labels=CLASS_LABELS, output_dict=True, zero_division=0
        ),
        "support": {"class_0_did_not_survive": int(tn + fn), "class_1_survived": int(fp + tp)},
    }
    return results


def print_evaluation_summary(results: Dict[str, object]) -> None:
    """Print metrics, confusion matrix interpretation, and classification report."""
    print("=" * 70)
    print(f"EVALUATION SUMMARY: {results['model_name']}")
    print("=" * 70)
    print(f"Accuracy : {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)")
    print(f"Precision: {results['precision']:.4f} ({results['precision'] * 100:.2f}%)")
    print(f"Recall   : {results['recall']:.4f} ({results['recall'] * 100:.2f}%)")
    print(f"F1-score : {results['f1_score']:.4f} ({results['f1_score'] * 100:.2f}%)")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(np.asarray(results["confusion_matrix"]))
    print(
        f"  True Positive (TP) = {results['true_positive']}: "
        "survived passengers correctly predicted as survived"
    )
    print(
        f"  True Negative (TN) = {results['true_negative']}: "
        "non-survivors correctly predicted as did not survive"
    )
    print(
        f"  False Positive (FP) = {results['false_positive']}: "
        "non-survivors incorrectly predicted as survived (Type I error)"
    )
    print(
        f"  False Negative (FN) = {results['false_negative']}: "
        "survivors incorrectly predicted as did not survive (Type II error)"
    )
    print("\nClassification report:")
    print(results["classification_report_text"])


def plot_confusion_matrix(
    confusion: Sequence[Sequence[int]],
    save_path: Optional[str | Path] = None,
    title: str = "Confusion Matrix - Decision Tree (max_depth=4)",
) -> plt.Figure:
    """Plot a labeled 2x2 confusion matrix heatmap."""
    cm = np.asarray(confusion, dtype=int)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Did not survive (0)", "Survived (1)"],
        yticklabels=["Did not survive (0)", "Survived (1)"],
        annot_kws={"size": 14},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.set_ylabel("Actual Label", fontsize=12, labelpad=10)
    plt.tight_layout()
    if save_path is not None:
        path = _ensure_parent_dir(save_path)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_overfitting(
    overfitting_results: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    title: str = "Overfitting Analysis: Training vs Testing Accuracy by Tree Depth",
) -> plt.Figure:
    """Plot training and testing accuracy across max_depth values."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        overfitting_results["max_depth"],
        overfitting_results["train_accuracy"],
        marker="o",
        linewidth=2,
        label="Training accuracy",
    )
    ax.plot(
        overfitting_results["max_depth"],
        overfitting_results["test_accuracy"],
        marker="s",
        linewidth=2,
        label="Testing accuracy",
    )
    ax.axvline(4, color="gray", linestyle="--", linewidth=1.2, alpha=0.7, label="Chosen depth = 4")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Maximum Tree Depth (max_depth)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_xticks(overfitting_results["max_depth"])
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path is not None:
        path = _ensure_parent_dir(save_path)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    title: str = "Decision Tree Feature Importance",
) -> plt.Figure:
    """Plot horizontal bars showing the importance of each feature."""
    ordered = importance_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(ordered["feature"], ordered["importance_percent"], color="#2b7bba")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Importance (%)", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    ax.set_xlim(0, max(ordered["importance_percent"].max() * 1.18, 10))
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}%",
            va="center",
            fontsize=10,
        )
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    if save_path is not None:
        path = _ensure_parent_dir(save_path)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
