"""
Data ingestion, schema validation, target/ID isolation, and leak-free
deterministic 70:15:15 train/validation/holdout-test splitting.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ALL_RAW_FEATURES,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_RAW_ROWS,
    EXPECTED_TEST_ROWS,
    EXPECTED_TRAIN_ROWS,
    EXPECTED_VAL_ROWS,
    ID_COL,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_TEST_PATH,
    RAW_TRAIN_PATH,
    TARGET_COL,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


@dataclass
class DatasetSplits:
    """Container for deterministic 70:15:15 splits and isolated identifiers."""

    X_train: pd.DataFrame
    y_train: pd.Series
    train_ids: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    val_ids: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    test_ids: pd.Series


def validate_feature_schema(
    df: pd.DataFrame,
    require_target: bool = True,
) -> None:
    """Validate required ID, 79 predictive features, and optional target column."""
    missing_features = [col for col in ALL_RAW_FEATURES if col not in df.columns]
    if missing_features:
        raise ValueError(
            f"Input schema mismatch: missing {len(missing_features)} features: "
            f"{missing_features}"
        )

    if ID_COL not in df.columns:
        raise ValueError(f"Missing required identifier column: '{ID_COL}'")

    if require_target:
        if TARGET_COL not in df.columns:
            raise ValueError(f"Missing required target column: '{TARGET_COL}'")
        if df[TARGET_COL].isna().any():
            raise ValueError(f"Target column '{TARGET_COL}' contains null values.")
        if (df[TARGET_COL] <= 0).any():
            raise ValueError(f"Target column '{TARGET_COL}' must be strictly positive.")


def load_raw_train_data(path: Path = RAW_TRAIN_PATH) -> pd.DataFrame:
    """Load labeled training dataset and verify row and feature contracts."""
    if not path.exists():
        raise FileNotFoundError(f"Raw training file not found at: {path}")

    df = pd.read_csv(path)
    validate_feature_schema(df, require_target=True)

    if len(df) != EXPECTED_RAW_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_RAW_ROWS} rows in raw train.csv, got {len(df)}"
        )
    return df


def load_raw_test_data(path: Path = RAW_TEST_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    """Load unlabeled Kaggle test.csv strictly for inference smoke verification."""
    if not path.exists():
        raise FileNotFoundError(f"Raw inference test file not found at: {path}")

    df = pd.read_csv(path)
    validate_feature_schema(df, require_target=False)

    test_ids = df[ID_COL].copy()
    X_infer = df[ALL_RAW_FEATURES].copy()
    assert X_infer.shape[1] == EXPECTED_FEATURE_COUNT
    return X_infer, test_ids


def make_deterministic_splits(
    df: pd.DataFrame,
    random_state: int = RANDOM_SEED,
    save_processed: bool = True,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> DatasetSplits:
    """
    Execute two-stage deterministic 70:15:15 train/val/test split with Id & SalePrice
    isolation. Guarantees zero overlap across subsets.
    """
    validate_feature_schema(df, require_target=True)

    X = df[ALL_RAW_FEATURES].copy()
    y = df[TARGET_COL].astype(float).copy()
    ids = df[ID_COL].copy()

    # Stage 1: 70% train vs 30% temp (val + test)
    temp_ratio = round(VAL_RATIO + TEST_RATIO, 6)
    X_train, X_temp, y_train, y_temp, train_ids, temp_ids = train_test_split(
        X,
        y,
        ids,
        test_size=temp_ratio,
        random_state=random_state,
    )

    # Stage 2: Split 30% temp equally into 15% validation and 15% holdout test
    relative_test_ratio = TEST_RATIO / temp_ratio
    X_val, X_test, y_val, y_test, val_ids, test_ids = train_test_split(
        X_temp,
        y_temp,
        temp_ids,
        test_size=relative_test_ratio,
        random_state=random_state,
    )

    # Integrity assertions
    assert len(X_train) == EXPECTED_TRAIN_ROWS, f"Train rows != {EXPECTED_TRAIN_ROWS}"
    assert len(X_val) == EXPECTED_VAL_ROWS, f"Val rows != {EXPECTED_VAL_ROWS}"
    assert len(X_test) == EXPECTED_TEST_ROWS, f"Test rows != {EXPECTED_TEST_ROWS}"
    assert set(train_ids).isdisjoint(set(val_ids))
    assert set(train_ids).isdisjoint(set(test_ids))
    assert set(val_ids).isdisjoint(set(test_ids))

    if save_processed:
        processed_dir.mkdir(parents=True, exist_ok=True)
        for split_name, X_split, y_split, id_split in [
            ("train", X_train, y_train, train_ids),
            ("val", X_val, y_val, val_ids),
            ("test", X_test, y_test, test_ids),
        ]:
            out_df = pd.concat(
                [id_split.reset_index(drop=True), X_split.reset_index(drop=True), y_split.reset_index(drop=True)],
                axis=1,
            )
            out_df.to_csv(processed_dir / f"{split_name}.csv", index=False)

    return DatasetSplits(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        train_ids=train_ids.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        val_ids=val_ids.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        test_ids=test_ids.reset_index(drop=True),
    )
