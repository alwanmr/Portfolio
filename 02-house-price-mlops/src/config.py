"""
Centralized configuration, paths, semantic feature schema, model parameters,
calibrated quality-gate thresholds (QG-01..QG-05), and MLflow settings.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
import yaml

# ---------------------------------------------------------------------------
# 1. Project Paths & Environment Loading
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CONFIG_YAML_PATH: Path = PROJECT_ROOT / "config.yaml"

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

RAW_TRAIN_PATH: Path = RAW_DATA_DIR / "train.csv"
RAW_TEST_PATH: Path = RAW_DATA_DIR / "test.csv"

ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MODEL_ARTIFACT_PATH: Path = ARTIFACTS_DIR / "model_pipeline.joblib"
METRICS_ARTIFACT_PATH: Path = ARTIFACTS_DIR / "evaluation_report.json"
TRAINING_REPORT_ARTIFACT_PATH: Path = ARTIFACTS_DIR / "training_report.json"

# ---------------------------------------------------------------------------
# 2. Reproducibility & Dataset Contract
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

ID_COL: str = "Id"
TARGET_COL: str = "SalePrice"

EXPECTED_RAW_ROWS: int = 1460
EXPECTED_FEATURE_COUNT: int = 79
EXPECTED_TRAIN_ROWS: int = 1022
EXPECTED_VAL_ROWS: int = 219
EXPECTED_TEST_ROWS: int = 219

TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# ---------------------------------------------------------------------------
# 3. Semantic Feature Schema (79 Raw Predictive Features)
# ---------------------------------------------------------------------------
CODED_NOMINAL_COLS: List[str] = ["MSSubClass"]

ORDINAL_FEATURE_ORDERS: Dict[str, List[str]] = {
    "ExterQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "ExterCond": ["Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtQual": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtCond": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "HeatingQC": ["Po", "Fa", "TA", "Gd", "Ex"],
    "KitchenQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "FireplaceQu": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageQual": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageCond": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "PoolQC": ["None", "Fa", "TA", "Gd", "Ex"],
    "LotShape": ["IR3", "IR2", "IR1", "Reg"],
    "LandSlope": ["Sev", "Mod", "Gtl"],
    "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
    "PavedDrive": ["N", "P", "Y"],
    "Fence": ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
    "Utilities": ["ELO", "NoSeWa", "NoSewr", "AllPub"],
}

ORDINAL_COLS: List[str] = list(ORDINAL_FEATURE_ORDERS.keys())  # 20 columns

NOMINAL_COLS: List[str] = [
    "Alley",
    "BldgType",
    "CentralAir",
    "Condition1",
    "Condition2",
    "Electrical",
    "Exterior1st",
    "Exterior2nd",
    "Foundation",
    "GarageType",
    "Heating",
    "HouseStyle",
    "LandContour",
    "LotConfig",
    "MSSubClass",
    "MSZoning",
    "MasVnrType",
    "MiscFeature",
    "Neighborhood",
    "RoofMatl",
    "RoofStyle",
    "SaleCondition",
    "SaleType",
    "Street",
]  # 24 columns

CYCLICAL_MONTH_COL: str = "MoSold"  # 1 column -> MoSold_sin, MoSold_cos

STRUCTURAL_NA_CATEGORICAL_COLS: List[str] = [
    "Alley",
    "MasVnrType",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
]

STRUCTURAL_ZERO_NUM_COLS: List[str] = [
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "GarageArea",
]

# Continuous columns receiving np.log1p + StandardScaler (27 columns)
CONTINUOUS_LOG_COLS: List[str] = [
    "LotFrontage",
    "LotArea",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    # Engineered continuous features (8)
    "TotalSF",
    "TotalPorchSF",
    "LivingAreaRatio",
    "SecondFlrRatio",
    "AvgRoomSize",
    "BedroomRatio",
    "OverallQual_x_TotalSF",
    "OverallQual_x_GrLivArea",
]

# Discrete, temporal, cyclical, and binary indicator columns receiving StandardScaler (25 columns)
DISCRETE_YEAR_BINARY_COLS: List[str] = [
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "YrSold",
    # Cyclical features (2)
    "MoSold_sin",
    "MoSold_cos",
    # Engineered discrete/binary features (7)
    "TotalBathrooms",
    "HasPool",
    "Has2ndFloor",
    "HasGarage",
    "HasBsmt",
    "HasFireplace",
    "OverallGrade",
    # Garage missingness indicator added by DomainSemanticImputer (1)
    "HasGarageYrBlt",
]

RAW_NUMERIC_TEMPORAL_COLS: List[str] = [
    "LotFrontage",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "YrSold",
]  # 34 columns

ALL_RAW_FEATURES: List[str] = (
    RAW_NUMERIC_TEMPORAL_COLS
    + [CYCLICAL_MONTH_COL]
    + ORDINAL_COLS
    + NOMINAL_COLS
)  # 34 + 1 + 20 + 24 = 79 features

assert len(ALL_RAW_FEATURES) == EXPECTED_FEATURE_COUNT
assert len(CONTINUOUS_LOG_COLS) == 27
assert len(DISCRETE_YEAR_BINARY_COLS) == 25

# ---------------------------------------------------------------------------
# 4. Feature Engineering & Model Hyperparameters
# ---------------------------------------------------------------------------
DOMAIN_FEATURE_GROUPS: List[str] = ["area", "rooms", "amenities", "interactions"]

MODEL_NAME: str = "Lasso"
LASSO_PARAMS: Dict[str, Any] = {
    "alpha": 0.00035,
    "max_iter": 30000,
    "random_state": RANDOM_SEED,
}

# ---------------------------------------------------------------------------
# 5. Benchmark Parity Targets & Calibrated Quality Gates (QG-01..QG-05)
# ---------------------------------------------------------------------------
BASELINE_BENCHMARKS: Dict[str, float] = {
    "train_mae": 12465.12,
    "val_mae": 13322.57,
    "val_rmse": 18644.60,
    "val_r2": 0.9447,
    "val_overfit_gap_mae": 857.46,
    "test_mae": 14591.27,
    "test_rmse": 26441.73,
    "test_r2": 0.9081,
    "test_mape": 0.0796,
}

QUALITY_GATES: Dict[str, Dict[str, Any]] = {
    "QG-01": {
        "metric": "test_mae",
        "operator": "<=",
        "threshold": 16500.00,
        "description": "Holdout Test MAE <= $16,500.00",
    },
    "QG-02": {
        "metric": "test_rmse",
        "operator": "<=",
        "threshold": 28000.00,
        "description": "Holdout Test RMSE <= $28,000.00",
    },
    "QG-03": {
        "metric": "test_r2",
        "operator": ">=",
        "threshold": 0.9000,
        "description": "Holdout Test R2 >= 0.9000",
    },
    "QG-04": {
        "metric": "val_overfit_gap_mae",
        "operator": "<=",
        "threshold": 2500.00,
        "description": "Validation Overfit Gap (Val - Train MAE) <= $2,500.00",
    },
    "QG-05": {
        "metric": "inference_integrity",
        "operator": "==",
        "threshold": 1.0,
        "description": "Inference Output Integrity (100% finite & > $0)",
    },
}


def load_yaml_config(path: Path = CONFIG_YAML_PATH) -> Dict[str, Any]:
    """Load YAML configuration if present."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_cfg: Dict[str, Any] = load_yaml_config()

# ---------------------------------------------------------------------------
# 6. MLflow Tracking & Model Registry Configuration
# ---------------------------------------------------------------------------
_MLFLOW_CFG: Dict[str, Any] = _cfg.get("mlflow", {})
_DEFAULT_ALIASES: Dict[str, str] = {
    "champion": "champion",
    "challenger": "challenger",
    "previous": "previous",
}

MLFLOW_TRACKING_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI",
    _MLFLOW_CFG.get("tracking_uri", "sqlite:///mlflow.db"),
)
MLFLOW_ARTIFACT_LOCATION: str = os.getenv(
    "MLFLOW_ARTIFACT_LOCATION",
    _MLFLOW_CFG.get("artifact_location", "./mlruns"),
)
MLFLOW_EXPERIMENT_NAME: str = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    _MLFLOW_CFG.get("experiment_name", "house-price-prediction"),
)
MLFLOW_REGISTERED_MODEL_NAME: str = os.getenv(
    "MLFLOW_REGISTERED_MODEL_NAME",
    _MLFLOW_CFG.get("registered_model_name", "house-price-lasso"),
)
MLFLOW_ALIASES: Dict[str, str] = dict(_MLFLOW_CFG.get("aliases", _DEFAULT_ALIASES))
DEFAULT_MODEL_ALIAS: str = os.getenv("MODEL_ALIAS", MLFLOW_ALIASES["champion"])

MLFLOW_CONFIG: Dict[str, Any] = {
    "tracking_uri": MLFLOW_TRACKING_URI,
    "artifact_location": MLFLOW_ARTIFACT_LOCATION,
    "experiment_name": MLFLOW_EXPERIMENT_NAME,
    "registered_model_name": MLFLOW_REGISTERED_MODEL_NAME,
    "aliases": MLFLOW_ALIASES,
    "default_serving_alias": DEFAULT_MODEL_ALIAS,
}

# ---------------------------------------------------------------------------
# 7. FastAPI Serving & Admin Endpoint Security
# ---------------------------------------------------------------------------
_raw_admin_token: Optional[str] = os.getenv("ADMIN_TOKEN")
ADMIN_TOKEN: Optional[str] = (
    _raw_admin_token.strip()
    if _raw_admin_token and _raw_admin_token.strip()
    else None
)