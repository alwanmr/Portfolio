"""
Scikit-learn compatible domain semantic imputation, domain feature engineering,
cyclical month encoding, and ColumnTransformer preprocessing pipeline.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    CONTINUOUS_LOG_COLS,
    CYCLICAL_MONTH_COL,
    DISCRETE_YEAR_BINARY_COLS,
    DOMAIN_FEATURE_GROUPS,
    NOMINAL_COLS,
    ORDINAL_COLS,
    ORDINAL_FEATURE_ORDERS,
    STRUCTURAL_NA_CATEGORICAL_COLS,
    STRUCTURAL_ZERO_NUM_COLS,
)


class DomainSemanticImputer(BaseEstimator, TransformerMixin):
    """
    Leak-free domain-aware missing value imputer:
    1. Casts MSSubClass to string so coded dwelling types are treated as nominal.
    2. Fills structural categorical NAs with 'None' and structural numeric NAs with 0.0.
    3. Imputes LotFrontage using Neighborhood median fitted strictly on training data.
    4. Repairs GarageYrBlt > YrSold anomalies and handles missing GarageYrBlt cleanly.
    5. Imputes any residual numeric/categorical NAs using training medians/modes.
    """

    def __init__(self) -> None:
        self.lot_frontage_by_neighborhood_: Dict[str, float] = {}
        self.global_lot_frontage_median_: float = 0.0
        self.numeric_medians_: Dict[str, float] = {}
        self.categorical_modes_: Dict[str, str] = {}

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DomainSemanticImputer":
        df = X.copy()
        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        # Learn LotFrontage median per Neighborhood from training set only
        if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
            self.lot_frontage_by_neighborhood_ = (
                df.groupby("Neighborhood")["LotFrontage"].median().dropna().to_dict()
            )
            self.global_lot_frontage_median_ = float(df["LotFrontage"].median())

        # Learn fallback medians for numeric columns
        for col in df.select_dtypes(include=[np.number]).columns:
            if col != "GarageYrBlt":
                self.numeric_medians_[col] = float(df[col].median())

        # Learn fallback modes for categorical columns (after structural NA fill)
        for col in NOMINAL_COLS + ORDINAL_COLS:
            if col in df.columns:
                series = df[col].copy()
                if col in STRUCTURAL_NA_CATEGORICAL_COLS:
                    series = series.fillna("None")
                mode_vals = series.mode(dropna=True)
                self.categorical_modes_[col] = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "None"

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Cast coded nominal column
        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        # 2. Structural categorical NAs -> "None"
        for col in STRUCTURAL_NA_CATEGORICAL_COLS:
            if col in df.columns:
                df[col] = df[col].fillna("None").astype(str)

        # 3. Structural numeric NAs -> 0.0
        for col in STRUCTURAL_ZERO_NUM_COLS:
            if col in df.columns:
                df[col] = df[col].fillna(0.0)

        # 4. LotFrontage group-median imputation by Neighborhood
        if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
            mapped_medians = df["Neighborhood"].map(self.lot_frontage_by_neighborhood_)
            df["LotFrontage"] = (
                df["LotFrontage"]
                .fillna(mapped_medians)
                .fillna(self.global_lot_frontage_median_)
            )

        # 5. Repair GarageYrBlt > YrSold anomaly & impute missing GarageYrBlt with YearBuilt
        if "GarageYrBlt" in df.columns:
            df["HasGarageYrBlt"] = df["GarageYrBlt"].notna().astype(int)
            if "YrSold" in df.columns:
                invalid_garage_yr = df["GarageYrBlt"] > df["YrSold"]
                df.loc[invalid_garage_yr, "GarageYrBlt"] = df.loc[invalid_garage_yr, "YrSold"]
            if "YearBuilt" in df.columns:
                df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])

        # 6. Residual fallback imputation (for unseen NAs in validation/test/inference)
        for col, median_val in self.numeric_medians_.items():
            if col in df.columns and df[col].isna().any():
                df[col] = df[col].fillna(median_val)

        for col, mode_val in self.categorical_modes_.items():
            if col in df.columns:
                df[col] = df[col].fillna(mode_val).astype(str)

        return df


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Deterministic domain feature engineering producing 15 domain features across
    four groups: ['area', 'rooms', 'amenities', 'interactions'].
    """

    def __init__(self, groups: Optional[List[str]] = None) -> None:
        self.groups = groups if groups is not None else list(DOMAIN_FEATURE_GROUPS)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DomainFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Group 1: Area aggregations & ratios (4 features)
        if "area" in self.groups:
            df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
            df["TotalPorchSF"] = (
                df["OpenPorchSF"]
                + df["EnclosedPorch"]
                + df["3SsnPorch"]
                + df["ScreenPorch"]
                + df["WoodDeckSF"]
            )
            df["LivingAreaRatio"] = np.where(
                df["LotArea"] > 0, df["GrLivArea"] / df["LotArea"], 0.0
            )
            df["SecondFlrRatio"] = np.where(
                df["GrLivArea"] > 0, df["2ndFlrSF"] / df["GrLivArea"], 0.0
            )

        # Group 2: Room & bathroom ratios (3 features)
        if "rooms" in self.groups:
            df["TotalBathrooms"] = (
                df["FullBath"]
                + 0.5 * df["HalfBath"]
                + df["BsmtFullBath"]
                + 0.5 * df["BsmtHalfBath"]
            )
            df["AvgRoomSize"] = np.where(
                df["TotRmsAbvGrd"] > 0, df["GrLivArea"] / df["TotRmsAbvGrd"], 0.0
            )
            df["BedroomRatio"] = np.where(
                df["TotRmsAbvGrd"] > 0, df["BedroomAbvGr"] / df["TotRmsAbvGrd"], 0.0
            )

        # Group 3: Binary amenity presence indicators (5 features)
        if "amenities" in self.groups:
            df["HasPool"] = (df["PoolArea"] > 0).astype(int)
            df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
            df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
            df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
            df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)

        # Group 4: Quality x size/condition interactions (3 features)
        if "interactions" in self.groups:
            total_sf = (
                df["TotalSF"]
                if "TotalSF" in df.columns
                else (df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"])
            )
            df["OverallQual_x_TotalSF"] = df["OverallQual"] * total_sf
            df["OverallQual_x_GrLivArea"] = df["OverallQual"] * df["GrLivArea"]
            df["OverallGrade"] = df["OverallQual"] * df["OverallCond"]

        return df


class CyclicalMonthEncoder(BaseEstimator, TransformerMixin):
    """Encode calendar month (1..12) into cyclical sine and cosine components."""

    def __init__(self, col: str = CYCLICAL_MONTH_COL, period: int = 12) -> None:
        self.col = col
        self.period = period

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CyclicalMonthEncoder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        angle = 2.0 * np.pi * (df[self.col].astype(float) / float(self.period))
        df[f"{self.col}_sin"] = np.sin(angle)
        df[f"{self.col}_cos"] = np.cos(angle)
        return df


def _safe_log1p(X: np.ndarray) -> np.ndarray:
    """Clip negative values at 0 before applying np.log1p."""
    return np.log1p(np.clip(X, a_min=0.0, a_max=None))


def build_preprocessor() -> Pipeline:
    """
    Construct the complete leak-free preprocessing and feature engineering pipeline:
      1. DomainSemanticImputer
      2. DomainFeatureEngineer(groups=['area', 'rooms', 'amenities', 'interactions'])
      3. CyclicalMonthEncoder
      4. ColumnTransformer:
         - continuous_log (27 cols): log1p + StandardScaler
         - discrete_year_binary (25 cols): StandardScaler
         - ordinal (20 cols): OrdinalEncoder + StandardScaler
         - nominal (24 cols): OneHotEncoder(handle_unknown='ignore')
    """
    continuous_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )

    discrete_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    ordinal_categories = [ORDINAL_FEATURE_ORDERS[col] for col in ORDINAL_COLS]
    ordinal_pipe = Pipeline(
        steps=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=ordinal_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    nominal_pipe = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("continuous_log", continuous_pipe, CONTINUOUS_LOG_COLS),
            ("discrete_year_binary", discrete_pipe, DISCRETE_YEAR_BINARY_COLS),
            ("ordinal", ordinal_pipe, ORDINAL_COLS),
            ("nominal", nominal_pipe, NOMINAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("semantic_imputer", DomainSemanticImputer()),
            ("domain_features", DomainFeatureEngineer(groups=DOMAIN_FEATURE_GROUPS)),
            ("cyclical_month", CyclicalMonthEncoder(col=CYCLICAL_MONTH_COL)),
            ("column_transformer", column_transformer),
        ]
    )
