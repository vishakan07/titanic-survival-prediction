"""Data loading, inspection, and preprocessing for Titanic survival prediction.

The pipeline intentionally keeps the five columns required by the project guide:
``survived``, ``pclass``, ``sex``, ``age``, and ``fare``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

SELECTED_COLUMNS = ["survived", "pclass", "sex", "age", "fare"]
TARGET_COLUMN = "survived"
FEATURE_COLUMNS = ["pclass", "sex", "age", "fare"]
SEX_MAPPING = {"female": 1, "male": 0}
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42


def load_titanic_data() -> pd.DataFrame:
    """Load the Titanic dataset from Seaborn and keep only the required columns.

    Returns
    -------
    pd.DataFrame
        Dataset containing ``survived``, ``pclass``, ``sex``, ``age`` and ``fare``.

    Raises
    ------
    RuntimeError
        If the dataset cannot be loaded or required columns are missing.
    """
    try:
        raw_data = sns.load_dataset("titanic")
    except Exception as exc:  # pragma: no cover - depends on local Seaborn cache/network
        raise RuntimeError(
            "Could not load the Titanic dataset with sns.load_dataset('titanic'). "
            "Check your internet connection or Seaborn's dataset cache."
        ) from exc

    missing_columns = [col for col in SELECTED_COLUMNS if col not in raw_data.columns]
    if missing_columns:
        raise RuntimeError(f"Titanic dataset is missing required columns: {missing_columns}")

    return raw_data[SELECTED_COLUMNS].copy()


def inspect_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Print dataset information, first five rows, missing values, shape and statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect.

    Returns
    -------
    dict
        Structured summary (shape, missing value counts, numeric describe frame).
    """
    print("=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)
    df.info()

    print("\n" + "=" * 70)
    print("FIRST FIVE RECORDS")
    print("=" * 70)
    print(df.head())

    print("\n" + "=" * 70)
    print("MISSING VALUES")
    print("=" * 70)
    missing = df.isna().sum()
    print(missing.to_string())

    print("\n" + "=" * 70)
    print(f"DATASET SHAPE: {df.shape[0]} rows x {df.shape[1]} columns")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("STATISTICAL SUMMARY")
    print("=" * 70)
    numeric_summary = df.describe(include="all")
    print(numeric_summary.to_string())

    return {
        "shape": df.shape,
        "missing_values": missing,
        "summary": numeric_summary,
    }


def encode_sex(series: pd.Series) -> pd.Series:
    """Convert gender labels to numeric values (Female = 1, Male = 0).

    Parameters
    ----------
    series : pd.Series
        Series containing ``female`` / ``male`` values (case-insensitive).

    Returns
    -------
    pd.Series
        Integer-encoded series.

    Raises
    ------
    ValueError
        If unexpected gender labels are present.
    """
    normalized = series.astype("string").str.strip().str.lower()
    unexpected = set(normalized.dropna().unique()) - set(SEX_MAPPING)
    if unexpected:
        raise ValueError(f"Unexpected values in 'sex' column: {sorted(unexpected)}")
    if normalized.isna().any():
        raise ValueError("Missing values found in 'sex' column.")
    return normalized.map(SEX_MAPPING).astype(int)


def preprocess_data(
    df: pd.DataFrame, age_median: float | None = None
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, object]]:
    """Prepare features (X) and target (y) for machine learning.

    Missing ages are filled with the median age. Pass ``age_median`` computed on
    the training set when preprocessing train/test splits to avoid data leakage.

    Parameters
    ----------
    df : pd.DataFrame
        Raw selected DataFrame.
    age_median : float, optional
        Median age to use for imputation. If ``None``, it is calculated from ``df``.

    Returns
    -------
    tuple
        ``(X, y, metadata)`` where ``X`` has numeric features in ``FEATURE_COLUMNS``
        order and ``y`` is the ``survived`` target series.
    """
    required = set(SELECTED_COLUMNS)
    if not required.issubset(df.columns):
        raise ValueError(f"Input DataFrame is missing columns: {sorted(required - set(df.columns))}")

    processed = df[SELECTED_COLUMNS].copy()
    missing_age_count = int(processed["age"].isna().sum())

    computed_median = float(processed["age"].median()) if age_median is None else float(age_median)
    processed["age"] = processed["age"].fillna(computed_median)
    processed["sex"] = encode_sex(processed["sex"])

    X = processed[FEATURE_COLUMNS].astype(
        {"pclass": "int64", "sex": "int64", "age": "float64", "fare": "float64"}
    )
    y = processed[TARGET_COLUMN].astype("int64")

    metadata = {
        "age_median": computed_median,
        "missing_age_filled": missing_age_count,
        "feature_names": FEATURE_COLUMNS,
        "target_name": TARGET_COLUMN,
        "sex_mapping": SEX_MAPPING,
    }
    return X, y, metadata


def prepare_train_test(
    df: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, object]]:
    """Split the raw dataset, then fit age imputation on training data only.

    Splitting before imputation guarantees that no information from the test set
    (not even its median age) influences the training process.

    Parameters
    ----------
    df : pd.DataFrame
        Raw selected DataFrame.
    test_size : float
        Fraction of rows reserved for testing (default 0.2).
    random_state : int
        Seed for reproducibility (default 42).
    stratify : bool
        Whether to preserve the survival ratio in both splits (default True).

    Returns
    -------
    tuple
        ``(X_train, X_test, y_train, y_test, metadata)``.
    """
    train_raw, test_raw = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN] if stratify else None,
    )

    X_train, y_train, meta_train = preprocess_data(train_raw)
    X_test, y_test, _ = preprocess_data(test_raw, age_median=meta_train["age_median"])

    metadata = {
        **meta_train,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_missing_age_filled": meta_train["missing_age_filled"],
        "test_missing_age_filled": int(test_raw["age"].isna().sum()),
        "test_size": test_size,
        "random_state": random_state,
        "stratified": stratify,
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
    }
    return X_train, X_test, y_train, y_test, metadata
