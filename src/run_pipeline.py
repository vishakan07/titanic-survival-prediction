"""End-to-end Titanic Survival Prediction pipeline (CLI entry point).

Run from the project root::

    python src/run_pipeline.py

This reproduces every metric, CSV, text report, and visualization in ``outputs/``
using the exact same logic as the Jupyter Notebook.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import plot_tree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    inspect_dataset,
    load_titanic_data,
    prepare_train_test,
    preprocess_data,
)
from src.eda_visualizations import generate_all_eda_plots  # noqa: E402
from src.model_evaluation import (  # noqa: E402
    evaluate_model,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_overfitting,
    print_evaluation_summary,
)
from src.model_training import (  # noqa: E402
    analyze_overfitting,
    calculate_baseline_accuracy,
    get_feature_importance,
    identify_best_depth,
    train_decision_tree,
)

VISUALIZATIONS_DIR = PROJECT_ROOT / "outputs" / "visualizations"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"


def main() -> dict:
    """Execute the complete pipeline and persist all actual results."""
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Module 2: Data collection and inspection
    raw_df = load_titanic_data()
    inspection = inspect_dataset(raw_df)

    # Module 3: Preprocessing overview (display only; split-aware version below)
    X_display, y_display, display_meta = preprocess_data(raw_df)
    encoded_df = pd.concat([X_display, y_display], axis=1)

    # Module 4: EDA visualizations
    eda_paths = generate_all_eda_plots(raw_df, encoded_df, VISUALIZATIONS_DIR)

    # Module 5: Stratified train-test split; median age learned on training set only
    X_train, X_test, y_train, y_test, split_meta = prepare_train_test(raw_df)
    print("\n" + "=" * 70)
    print("TRAIN-TEST SPLIT")
    print("=" * 70)
    print(f"Training features: {X_train.shape} | Testing features: {X_test.shape}")
    print(f"Training survival rate: {split_meta['train_positive_rate']:.4f}")
    print(f"Testing survival rate : {split_meta['test_positive_rate']:.4f}")
    print(f"Age median from training data: {split_meta['age_median']:.2f}")

    # Module 6: Baseline (majority class from y_train)
    baseline_pred, baseline_accuracy, majority_class = calculate_baseline_accuracy(y_train, y_test)
    baseline_eval = evaluate_model(y_test, baseline_pred, model_name="Majority-Class Baseline")

    # Module 7: Decision Tree (max_depth=4, random_state=42)
    model = train_decision_tree(X_train, y_train, max_depth=4, random_state=42)
    predictions = model.predict(X_test)

    # Module 8: Model evaluation
    model_eval = evaluate_model(y_test, predictions, model_name="Decision Tree (max_depth=4)")
    print_evaluation_summary(model_eval)
    print(f"\nBaseline accuracy: {baseline_accuracy:.4f} ({baseline_accuracy * 100:.2f}%)")
    print(f"Model accuracy   : {model_eval['accuracy']:.4f} ({model_eval['accuracy'] * 100:.2f}%)")
    print(f"Improvement      : {(model_eval['accuracy'] - baseline_accuracy) * 100:+.2f} percentage points")

    cm_path = VISUALIZATIONS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(model_eval["confusion_matrix"], save_path=cm_path)
    plt.close("all")

    # Module 9: Overfitting analysis
    overfitting_df = analyze_overfitting(X_train, y_train, X_test, y_test)
    best_depth_info = identify_best_depth(overfitting_df)
    overfitting_path = VISUALIZATIONS_DIR / "overfitting_analysis.png"
    plot_overfitting(overfitting_df, save_path=overfitting_path)
    plt.close("all")
    overfitting_df.to_csv(RESULTS_DIR / "overfitting_analysis.csv", index=False)

    # Module 10: Feature importance
    importance_df = get_feature_importance(model, FEATURE_COLUMNS)
    importance_path = VISUALIZATIONS_DIR / "feature_importance.png"
    plot_feature_importance(importance_df, save_path=importance_path)
    plt.close("all")
    importance_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # Decision tree diagram (extra interpretability artifact)
    tree_path = VISUALIZATIONS_DIR / "decision_tree.png"
    fig, ax = plt.subplots(figsize=(16, 9))
    plot_tree(
        model,
        feature_names=FEATURE_COLUMNS,
        class_names=["Did not survive", "Survived"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Trained Decision Tree (max_depth=4)", fontsize=14, fontweight="bold")
    fig.savefig(tree_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    # Save result tables and reports
    pd.DataFrame(
        model_eval["confusion_matrix"],
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    ).to_csv(RESULTS_DIR / "confusion_matrix.csv")
    pd.DataFrame(model_eval["classification_report_dict"]).T.to_csv(
        RESULTS_DIR / "classification_report.csv"
    )
    (RESULTS_DIR / "classification_report.txt").write_text(
        model_eval["classification_report_text"], encoding="utf-8"
    )

    summary_lines = [
        "TITANIC SURVIVAL PREDICTION - ACTUAL EVALUATION RESULTS",
        "=" * 70,
        f"Dataset shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns",
        f"Missing age values filled (full dataset overview): {display_meta['missing_age_filled']}",
        f"Missing age values in training split filled: {split_meta['train_missing_age_filled']}",
        f"Missing age values in testing split filled: {split_meta['test_missing_age_filled']}",
        f"Training rows: {split_meta['train_rows']} | Testing rows: {split_meta['test_rows']}",
        f"Majority class in training set: {majority_class}",
        f"Baseline accuracy: {baseline_accuracy:.4f}",
        f"Decision Tree accuracy (max_depth=4): {model_eval['accuracy']:.4f}",
        f"Precision: {model_eval['precision']:.4f}",
        f"Recall: {model_eval['recall']:.4f}",
        f"F1-score: {model_eval['f1_score']:.4f}",
        f"Confusion matrix [[TN, FP], [FN, TP]]: {model_eval['confusion_matrix']}",
        f"Best test-depth (1..12): {best_depth_info['max_depth']} "
        f"(test accuracy {best_depth_info['test_accuracy']:.4f})",
        "",
        "Classification report:",
        model_eval["classification_report_text"],
        "",
        "Feature importance:",
        importance_df.to_string(index=False),
    ]
    (RESULTS_DIR / "evaluation_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    results = {
        "dataset": {
            "source": "seaborn.load_dataset('titanic')",
            "selected_columns": list(raw_df.columns),
            "shape": {"rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1])},
            "missing_values": inspection["missing_values"].to_dict(),
            "survival_counts": {str(k): int(v) for k, v in raw_df["survived"].value_counts().items()},
        },
        "preprocessing": {
            "sex_mapping": {"female": 1, "male": 0},
            "age_imputation": "median of training split",
            **{k: v for k, v in split_meta.items() if isinstance(v, (int, float, bool, str))},
            "full_dataset_age_median_display": display_meta["age_median"],
            "full_dataset_missing_ages": display_meta["missing_age_filled"],
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
        },
        "baseline": {
            "strategy": "majority class from y_train",
            "majority_class": majority_class,
            "accuracy": baseline_accuracy,
            "precision": baseline_eval["precision"],
            "recall": baseline_eval["recall"],
            "f1_score": baseline_eval["f1_score"],
            "confusion_matrix": baseline_eval["confusion_matrix"],
        },
        "model": {
            "algorithm": "DecisionTreeClassifier",
            "parameters": {"max_depth": 4, "random_state": 42},
            "train_accuracy": float(model.score(X_train, y_train)),
        },
        "evaluation": {
            "accuracy": model_eval["accuracy"],
            "precision": model_eval["precision"],
            "recall": model_eval["recall"],
            "f1_score": model_eval["f1_score"],
            "improvement_over_baseline": model_eval["accuracy"] - baseline_accuracy,
            "confusion_matrix": model_eval["confusion_matrix"],
            "true_positive": model_eval["true_positive"],
            "true_negative": model_eval["true_negative"],
            "false_positive": model_eval["false_positive"],
            "false_negative": model_eval["false_negative"],
            "classification_report": model_eval["classification_report_dict"],
        },
        "overfitting": {
            "depths": overfitting_df.to_dict(orient="records"),
            "best_depth": best_depth_info,
        },
        "feature_importance": importance_df.to_dict(orient="records"),
        "artifacts": {
            "visualizations": {k: str(v.relative_to(PROJECT_ROOT)) for k, v in eda_paths.items()},
            "confusion_matrix": str(cm_path.relative_to(PROJECT_ROOT)),
            "overfitting_analysis": str(overfitting_path.relative_to(PROJECT_ROOT)),
            "feature_importance": str(importance_path.relative_to(PROJECT_ROOT)),
            "decision_tree": str(tree_path.relative_to(PROJECT_ROOT)),
        },
    }
    (RESULTS_DIR / "evaluation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"\nSaved visualizations to: {VISUALIZATIONS_DIR}")
    print(f"Saved results to: {RESULTS_DIR}")
    return results


if __name__ == "__main__":
    main()
