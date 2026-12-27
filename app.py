"""Interactive Streamlit deployment app for Titanic Survival Prediction.

Run locally with::

    streamlit run app.py

The app reuses the exact preprocessing and Decision Tree logic from ``src/`` so
live predictions match the executed notebook and saved evaluation results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (  # noqa: E402
    FEATURE_COLUMNS,
    load_titanic_data,
    prepare_train_test,
    preprocess_data,
)
from src.eda_visualizations import (  # noqa: E402
    plot_age_distribution,
    plot_correlation_heatmap,
    plot_fare_distribution,
    plot_survival_by_class,
    plot_survival_by_gender,
    plot_survival_distribution,
)
from src.model_evaluation import (  # noqa: E402
    evaluate_model,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_overfitting,
)
from src.model_training import (  # noqa: E402
    analyze_overfitting,
    calculate_baseline_accuracy,
    get_feature_importance,
    identify_best_depth,
    train_decision_tree,
)

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Load the five required Titanic columns."""
    return load_titanic_data()


@st.cache_resource(show_spinner=False)
def build_artifacts(df: pd.DataFrame) -> dict:
    """Reproduce the trained model, baseline, and all evaluation tables."""
    X_train, X_test, y_train, y_test, split_meta = prepare_train_test(df)
    baseline_pred, baseline_accuracy, majority_class = calculate_baseline_accuracy(y_train, y_test)
    baseline_eval = evaluate_model(y_test, baseline_pred, model_name="Majority-Class Baseline")
    model = train_decision_tree(X_train, y_train, max_depth=4, random_state=42)
    predictions = model.predict(X_test)
    model_eval = evaluate_model(y_test, predictions, model_name="Decision Tree (max_depth=4)")
    overfitting_df = analyze_overfitting(X_train, y_train, X_test, y_test)
    importance_df = get_feature_importance(model, FEATURE_COLUMNS)
    return {
        "split_meta": split_meta,
        "baseline_accuracy": baseline_accuracy,
        "baseline_eval": baseline_eval,
        "majority_class": majority_class,
        "model": model,
        "model_eval": model_eval,
        "overfitting_df": overfitting_df,
        "best_depth": identify_best_depth(overfitting_df),
        "importance_df": importance_df,
        "encoded_df": pd.concat([*preprocess_data(df)[:2]], axis=1),
    }


def render_prediction(artifacts: dict) -> None:
    """Show the interactive passenger form and live model prediction."""
    st.sidebar.header("Passenger Details")
    pclass = st.sidebar.selectbox(
        "Passenger class",
        options=[1, 2, 3],
        format_func=lambda c: {1: "1st Class (1)", 2: "2nd Class (2)", 3: "3rd Class (3)"}[c],
        index=2,
    )
    sex_label = st.sidebar.selectbox("Gender", options=["female", "male"], index=0)
    age = st.sidebar.slider("Age (years)", min_value=0.42, max_value=80.0, value=28.5, step=0.5)
    fare = st.sidebar.slider("Ticket fare", min_value=0.0, max_value=512.33, value=7.25, step=0.25)

    passenger_input = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "sex": 1 if sex_label == "female" else 0,
                "age": age,
                "fare": fare,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    model = artifacts["model"]
    prediction = int(model.predict(passenger_input)[0])
    probability = float(model.predict_proba(passenger_input)[0][1])

    st.subheader("Live Prediction")
    col1, col2, col3 = st.columns(3)
    with col1:
        if prediction == 1:
            st.success("**Predicted: SURVIVED (1)**")
        else:
            st.error("**Predicted: DID NOT SURVIVE (0)**")
    with col2:
        st.metric("Estimated survival probability", f"{probability:.1%}")
    with col3:
        st.metric("Model test accuracy", f"{artifacts['model_eval']['accuracy']:.2%}")

    st.progress(probability, text=f"Survival probability: {probability:.1%}")
    with st.expander("View encoded input passed to the Decision Tree"):
        st.dataframe(passenger_input, width="stretch")
        st.caption("Encoding: Female = 1, Male = 0. Features: pclass, sex, age, fare.")


def render_performance(artifacts: dict) -> None:
    """Render baseline comparison, metrics, and confusion matrix."""
    evaluation = artifacts["model_eval"]
    baseline_accuracy = artifacts["baseline_accuracy"]

    st.subheader("Baseline vs. Decision Tree")
    comparison = pd.DataFrame(
        {
            "Model": ["Majority-Class Baseline", "Decision Tree (max_depth=4)"],
            "Accuracy": [baseline_accuracy, evaluation["accuracy"]],
            "Precision (survived)": [artifacts["baseline_eval"]["precision"], evaluation["precision"]],
            "Recall (survived)": [artifacts["baseline_eval"]["recall"], evaluation["recall"]],
            "F1-score (survived)": [artifacts["baseline_eval"]["f1_score"], evaluation["f1_score"]],
        }
    )
    st.dataframe(comparison.round(4), width="stretch", hide_index=True)
    st.info(
        f"The Decision Tree improves accuracy by "
        f"**{(evaluation['accuracy'] - baseline_accuracy) * 100:+.2f} percentage points** "
        f"over the majority-class baseline ({baseline_accuracy:.2%})."
    )

    metric_cols = st.columns(4)
    for col, label, value in zip(
        metric_cols,
        ["Accuracy", "Precision", "Recall", "F1-score"],
        [evaluation["accuracy"], evaluation["precision"], evaluation["recall"], evaluation["f1_score"]],
    ):
        col.metric(label, f"{value:.4f}")

    cm_col, report_col = st.columns([1, 1.4])
    with cm_col:
        st.markdown("**Confusion Matrix (test set)**")
        st.pyplot(plot_confusion_matrix(evaluation["confusion_matrix"]), clear_figure=True)
        st.caption(
            f"TN={evaluation['true_negative']}, FP={evaluation['false_positive']}, "
            f"FN={evaluation['false_negative']}, TP={evaluation['true_positive']}"
        )
    with report_col:
        st.markdown("**Classification Report**")
        st.code(evaluation["classification_report_text"], language="text")


def render_overfitting(artifacts: dict) -> None:
    """Render the max_depth 1-12 training vs. testing comparison."""
    results = artifacts["overfitting_df"]
    best = artifacts["best_depth"]
    st.subheader("Overfitting Analysis (max_depth = 1 to 12)")
    st.pyplot(plot_overfitting(results), clear_figure=True)
    st.dataframe(results.round(4), width="stretch", hide_index=True)
    st.info(
        f"Highest test accuracy: **depth {best['max_depth']}** "
        f"({best['test_accuracy']:.2%}, train {best['train_accuracy']:.2%}, "
        f"gap {best['accuracy_gap']:.4f}). Deeper trees keep improving training accuracy "
        f"while test accuracy plateaus — a classic overfitting signal."
    )


def render_importance(artifacts: dict) -> None:
    """Render feature importances from the trained model."""
    st.subheader("Feature Importance (`model.feature_importances_`)")
    st.pyplot(plot_feature_importance(artifacts["importance_df"]), clear_figure=True)
    st.dataframe(artifacts["importance_df"].round(4), width="stretch", hide_index=True)
    st.caption("Gender and passenger class dominate the tree's decisions.")


def render_eda(raw_df: pd.DataFrame, encoded_df: pd.DataFrame) -> None:
    """Render the six EDA visualizations."""
    st.subheader("Exploratory Data Analysis")
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_survival_distribution(raw_df), clear_figure=True)
        st.pyplot(plot_survival_by_class(raw_df), clear_figure=True)
        st.pyplot(plot_age_distribution(raw_df), clear_figure=True)
    with col2:
        st.pyplot(plot_survival_by_gender(raw_df), clear_figure=True)
        st.pyplot(plot_fare_distribution(raw_df), clear_figure=True)
        st.pyplot(plot_correlation_heatmap(encoded_df), clear_figure=True)
    plt.close("all")


def render_about(raw_df: pd.DataFrame, artifacts: dict) -> None:
    """Document dataset, preprocessing, and reproducibility details."""
    meta = artifacts["split_meta"]
    st.subheader("About This Deployment")
    st.markdown(
        f"""
        - **Dataset:** `sns.load_dataset("titanic")` — {raw_df.shape[0]} rows × {raw_df.shape[1]} columns,
          with {int(raw_df['age'].isna().sum())} missing `age` values.
        - **Features:** `pclass`, `sex`, `age`, `fare` → target `survived`.
        - **Preprocessing:** median age imputation learned on the training split only
          ({meta['age_median']:.2f} years; {meta['train_missing_age_filled']} train rows and
          {meta['test_missing_age_filled']} test rows imputed); `Female = 1`, `Male = 0`.
        - **Split:** stratified 80/20 (`random_state=42`) — {meta['train_rows']} train /
          {meta['test_rows']} test rows; training survival rate {meta['train_positive_rate']:.2%},
          test survival rate {meta['test_positive_rate']:.2%}.
        - **Model:** `DecisionTreeClassifier(max_depth=4, random_state=42)` trained on training data only.
        - **Reproducibility:** `python src/run_pipeline.py` or
          `notebooks/titanic_survival_prediction.ipynb` reproduces every saved chart and metric.
        - **Limitation:** predictions are descriptive of 1912 evacuations (gender/class disparities),
          not causal, and use only four of the available passenger attributes.
        """
    )


def main() -> None:
    """Assemble the Streamlit dashboard."""
    st.title("🚢 Titanic Survival Prediction")
    st.caption(
        "Decision Tree Classification (`max_depth=4`, `random_state=42`) · "
        "InternCircle Project 04"
    )

    try:
        raw_df = load_data()
        artifacts = build_artifacts(raw_df)
    except Exception as exc:
        st.error(f"Could not initialize the application: {exc}")
        st.stop()

    render_prediction(artifacts)

    tab_perf, tab_overfit, tab_importance, tab_eda, tab_about = st.tabs(
        [
            "Model Performance",
            "Overfitting Analysis",
            "Feature Importance",
            "EDA",
            "About",
        ]
    )
    with tab_perf:
        render_performance(artifacts)
    with tab_overfit:
        render_overfitting(artifacts)
    with tab_importance:
        render_importance(artifacts)
    with tab_eda:
        render_eda(raw_df, artifacts["encoded_df"])
    with tab_about:
        render_about(raw_df, artifacts)


main()
