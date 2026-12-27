"""Exploratory Data Analysis (EDA) visualizations for the Titanic dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
SURVIVAL_LABELS = ["Did not survive (0)", "Survived (1)"]


def _save(fig: plt.Figure, save_path: Optional[str | Path]) -> plt.Figure:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_survival_distribution(
    df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Show the overall survival count and percentage."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df["survived"].value_counts().sort_index()
    bar = sns.barplot(
        x=counts.index.astype(str),
        y=counts.values,
        hue=counts.index.astype(str),
        palette=["#d9534f", "#5cb85c"],
        legend=False,
        ax=ax,
    )
    total = counts.sum()
    for patch, value in zip(bar.patches, counts.values):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            value + 6,
            f"{value} ({value / total:.1%})",
            ha="center",
            fontsize=10,
        )
    ax.set_title("Overall Survival Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Survival Status", fontsize=12)
    ax.set_ylabel("Number of Passengers", fontsize=12)
    ax.set_xticks([0, 1], SURVIVAL_LABELS)
    ax.set_ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    return _save(fig, save_path)


def plot_survival_by_gender(
    df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Compare survival counts for female and male passengers."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.countplot(
        data=df,
        x="sex",
        hue="survived",
        palette=["#d9534f", "#5cb85c"],
        ax=ax,
    )
    ax.set_title("Survival by Gender", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Gender", fontsize=12)
    ax.set_ylabel("Number of Passengers", fontsize=12)
    ax.set_xticks([0, 1], ["Female (1)", "Male (0)"])
    ax.legend(title="Survived", labels=SURVIVAL_LABELS)
    plt.tight_layout()
    return _save(fig, save_path)


def plot_survival_by_class(
    df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Compare survival counts across passenger classes (1st, 2nd, 3rd)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(
        data=df,
        x="pclass",
        hue="survived",
        palette=["#d9534f", "#5cb85c"],
        ax=ax,
    )
    ax.set_title("Survival by Passenger Class", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Passenger Class (1 = First, 2 = Second, 3 = Third)", fontsize=12)
    ax.set_ylabel("Number of Passengers", fontsize=12)
    ax.legend(title="Survived", labels=SURVIVAL_LABELS)
    plt.tight_layout()
    return _save(fig, save_path)


def plot_age_distribution(df: pd.DataFrame, save_path: Optional[str | Path] = None) -> plt.Figure:
    """Show the age distribution split by survival outcome (missing ages excluded)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(
        data=df.dropna(subset=["age"]),
        x="age",
        hue="survived",
        bins=25,
        kde=True,
        palette=["#d9534f", "#5cb85c"],
        multiple="stack",
        ax=ax,
    )
    ax.set_title("Age Distribution by Survival Status", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Age (Years)", fontsize=12)
    ax.set_ylabel("Number of Passengers", fontsize=12)
    ax.legend(title="Survived", labels=SURVIVAL_LABELS)
    plt.tight_layout()
    return _save(fig, save_path)


def plot_fare_distribution(df: pd.DataFrame, save_path: Optional[str | Path] = None) -> plt.Figure:
    """Show the right-skewed fare distribution split by survival outcome."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(
        data=df,
        x="fare",
        hue="survived",
        bins=30,
        kde=True,
        palette=["#d9534f", "#5cb85c"],
        multiple="stack",
        ax=ax,
    )
    ax.set_title("Fare Distribution by Survival Status", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Ticket Fare", fontsize=12)
    ax.set_ylabel("Number of Passengers", fontsize=12)
    ax.legend(title="Survived", labels=SURVIVAL_LABELS)
    plt.tight_layout()
    return _save(fig, save_path)


def plot_correlation_heatmap(
    numeric_df: pd.DataFrame, save_path: Optional[str | Path] = None
) -> plt.Figure:
    """Show Pearson correlations between all numeric features and the target."""
    correlation = numeric_df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numeric Features + Target)", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    return _save(fig, save_path)


def generate_all_eda_plots(
    raw_df: pd.DataFrame,
    encoded_df: pd.DataFrame,
    output_dir: str | Path,
) -> Dict[str, Path]:
    """Generate and save every required EDA visualization.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Selected columns with original ``sex`` labels and missing ages.
    encoded_df : pd.DataFrame
        Preprocessed numeric features plus ``survived`` target.
    output_dir : str or Path
        Directory where PNG files are saved.

    Returns
    -------
    dict
        Mapping from plot name to saved file path.
    """
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "survival_distribution": folder / "survival_distribution.png",
        "survival_by_gender": folder / "survival_by_gender.png",
        "survival_by_class": folder / "survival_by_class.png",
        "age_distribution": folder / "age_distribution.png",
        "fare_distribution": folder / "fare_distribution.png",
        "correlation_heatmap": folder / "correlation_heatmap.png",
    }
    plot_survival_distribution(raw_df, paths["survival_distribution"])
    plot_survival_by_gender(raw_df, paths["survival_by_gender"])
    plot_survival_by_class(raw_df, paths["survival_by_class"])
    plot_age_distribution(raw_df, paths["age_distribution"])
    plot_fare_distribution(raw_df, paths["fare_distribution"])
    plot_correlation_heatmap(encoded_df, paths["correlation_heatmap"])
    plt.close("all")
    return paths
