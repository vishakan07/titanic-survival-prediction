"""Baseline, Decision Tree training, overfitting sweep, and feature importance."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

DEFAULT_MAX_DEPTH = 4
DEFAULT_RANDOM_STATE = 42
DEFAULT_DEPTH_RANGE = range(1, 13)


def calculate_baseline_accuracy(
    y_train: pd.Series | np.ndarray, y_test: pd.Series | np.ndarray
) -> Tuple[np.ndarray, float, int]:
    """Predict the majority class seen in the training set for every test row.

    Parameters
    ----------
    y_train : array-like
        Training target labels.
    y_test : array-like
        Testing target labels.

    Returns
    -------
    tuple
        ``(baseline_predictions, baseline_accuracy, majority_class)``.
    """
    train_labels = np.asarray(y_train)
    test_labels = np.asarray(y_test)
    values, counts = np.unique(train_labels, return_counts=True)
    majority_class = int(values[np.argmax(counts)])
    baseline_predictions = np.full(shape=test_labels.shape, fill_value=majority_class, dtype=int)
    baseline_accuracy = float(np.mean(baseline_predictions == test_labels))
    return baseline_predictions, baseline_accuracy, majority_class


def train_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_depth: int = DEFAULT_MAX_DEPTH,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DecisionTreeClassifier:
    """Train a Decision Tree classifier using only the training split.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    max_depth : int
        Maximum depth of the tree (default 4).
    random_state : int
        Seed for reproducibility (default 42).

    Returns
    -------
    DecisionTreeClassifier
        Fitted classifier.
    """
    if max_depth < 1:
        raise ValueError("max_depth must be a positive integer.")

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def analyze_overfitting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    max_depths: Sequence[int] = DEFAULT_DEPTH_RANGE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Train trees of increasing depth and compare training vs testing accuracy.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
        Training and testing features.
    y_train, y_test : pd.Series
        Training and testing targets.
    max_depths : sequence of int
        Tree depths to evaluate (default 1 through 12).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: ``max_depth``, ``train_accuracy``, ``test_accuracy``,
        ``accuracy_gap`` (train minus test).
    """
    rows: List[Dict[str, float]] = []
    for depth in max_depths:
        tree = train_decision_tree(X_train, y_train, max_depth=depth, random_state=random_state)
        train_acc = float(tree.score(X_train, y_train))
        test_acc = float(tree.score(X_test, y_test))
        rows.append(
            {
                "max_depth": int(depth),
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "accuracy_gap": train_acc - test_acc,
            }
        )
    return pd.DataFrame(rows)


def identify_best_depth(overfitting_results: pd.DataFrame) -> Dict[str, object]:
    """Return the depth with the highest test accuracy (smallest depth breaks ties).

    Parameters
    ----------
    overfitting_results : pd.DataFrame
        Output of :func:`analyze_overfitting`.

    Returns
    -------
    dict
        Best depth, its test/train accuracy, and the gap.
    """
    if overfitting_results.empty:
        raise ValueError("overfitting_results is empty.")

    best = overfitting_results.sort_values(
        by=["test_accuracy", "max_depth"], ascending=[False, True]
    ).iloc[0]
    return {
        "max_depth": int(best["max_depth"]),
        "test_accuracy": float(best["test_accuracy"]),
        "train_accuracy": float(best["train_accuracy"]),
        "accuracy_gap": float(best["accuracy_gap"]),
    }


def get_feature_importance(
    model: DecisionTreeClassifier, feature_names: Sequence[str]
) -> pd.DataFrame:
    """Return feature importances sorted from highest to lowest.

    Parameters
    ----------
    model : DecisionTreeClassifier
        A fitted Decision Tree classifier exposing ``feature_importances_``.
    feature_names : sequence of str
        Names aligned with the model's input columns.

    Returns
    -------
    pd.DataFrame
        Columns: ``feature``, ``importance``, ``importance_percent``.
    """
    importances = np.asarray(model.feature_importances_, dtype=float)
    if len(importances) != len(feature_names):
        raise ValueError("Number of feature names does not match model.feature_importances_.")

    importance_df = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance": importances,
            "importance_percent": importances * 100,
        }
    )
    return importance_df.sort_values("importance", ascending=False).reset_index(drop=True)
