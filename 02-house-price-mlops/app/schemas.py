"""
Pydantic v2 request, response, and error schemas for the House Price Prediction API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


EXAMPLE_HOUSE_FEATURES: Dict[str, Any] = {
    "MSSubClass": 60,
    "MSZoning": "RL",
    "LotFrontage": 65.0,
    "LotArea": 8450.0,
    "Street": "Pave",
    "Alley": None,
    "LotShape": "Reg",
    "LandContour": "Lvl",
    "Utilities": "AllPub",
    "LotConfig": "Inside",
    "LandSlope": "Gtl",
    "Neighborhood": "CollgCr",
    "Condition1": "Norm",
    "Condition2": "Norm",
    "BldgType": "1Fam",
    "HouseStyle": "2Story",
    "OverallQual": 7,
    "OverallCond": 5,
    "YearBuilt": 2003,
    "YearRemodAdd": 2003,
    "RoofStyle": "Gable",
    "RoofMatl": "CompShg",
    "Exterior1st": "VinylSd",
    "Exterior2nd": "VinylSd",
    "MasVnrType": "BrkFace",
    "MasVnrArea": 196.0,
    "ExterQual": "Gd",
    "ExterCond": "TA",
    "Foundation": "PConc",
    "BsmtQual": "Gd",
    "BsmtCond": "TA",
    "BsmtExposure": "No",
    "BsmtFinType1": "GLQ",
    "BsmtFinSF1": 706.0,
    "BsmtFinType2": "Unf",
    "BsmtFinSF2": 0.0,
    "BsmtUnfSF": 150.0,
    "TotalBsmtSF": 856.0,
    "Heating": "GasA",
    "HeatingQC": "Ex",
    "CentralAir": "Y",
    "Electrical": "SBrkr",
    "1stFlrSF": 856.0,
    "2ndFlrSF": 854.0,
    "LowQualFinSF": 0.0,
    "GrLivArea": 1710.0,
    "BsmtFullBath": 1,
    "BsmtHalfBath": 0,
    "FullBath": 2,
    "HalfBath": 1,
    "BedroomAbvGr": 3,
    "KitchenAbvGr": 1,
    "KitchenQual": "Gd",
    "TotRmsAbvGrd": 8,
    "Functional": "Typ",
    "Fireplaces": 0,
    "FireplaceQu": None,
    "GarageType": "Attchd",
    "GarageYrBlt": 2003,
    "GarageFinish": "RFn",
    "GarageCars": 2,
    "GarageArea": 548.0,
    "GarageQual": "TA",
    "GarageCond": "TA",
    "PavedDrive": "Y",
    "WoodDeckSF": 0.0,
    "OpenPorchSF": 61.0,
    "EnclosedPorch": 0.0,
    "3SsnPorch": 0.0,
    "ScreenPorch": 0.0,
    "PoolArea": 0.0,
    "PoolQC": None,
    "Fence": None,
    "MiscFeature": None,
    "MiscVal": 0.0,
    "MoSold": 2,
    "YrSold": 2008,
    "SaleType": "WD",
    "SaleCondition": "Normal",
}


class HouseFeaturesRequest(BaseModel):
    """
    Input contract covering the 79 raw Ames Housing features.

    Unknown fields (including ``Id`` and ``SalePrice``) are strictly rejected
    via ``extra="forbid"``. All features are optional/nullable so missing
    structural amenities (e.g., ``Alley``, ``PoolQC``) and partial payloads
    can flow through the trained scikit-learn imputation pipeline.
    """

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        str_strip_whitespace=True,
        json_schema_extra={"example": EXAMPLE_HOUSE_FEATURES},
    )

    MSSubClass: Optional[Union[int, str]] = Field(
        default=None,
        description="Building class code (treated as nominal categorical, e.g., 60 or '60').",
    )
    MSZoning: Optional[str] = None
    LotFrontage: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    LotArea: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    Street: Optional[str] = None
    Alley: Optional[str] = None
    LotShape: Optional[str] = None
    LandContour: Optional[str] = None
    Utilities: Optional[str] = None
    LotConfig: Optional[str] = None
    LandSlope: Optional[str] = None
    Neighborhood: Optional[str] = None
    Condition1: Optional[str] = None
    Condition2: Optional[str] = None
    BldgType: Optional[str] = None
    HouseStyle: Optional[str] = None
    OverallQual: Optional[int] = Field(default=None, ge=1, le=10)
    OverallCond: Optional[int] = Field(default=None, ge=1, le=10)
    YearBuilt: Optional[int] = Field(default=None, ge=1800, le=2200)
    YearRemodAdd: Optional[int] = Field(default=None, ge=1800, le=2200)
    RoofStyle: Optional[str] = None
    RoofMatl: Optional[str] = None
    Exterior1st: Optional[str] = None
    Exterior2nd: Optional[str] = None
    MasVnrType: Optional[str] = None
    MasVnrArea: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    ExterQual: Optional[str] = None
    ExterCond: Optional[str] = None
    Foundation: Optional[str] = None
    BsmtQual: Optional[str] = None
    BsmtCond: Optional[str] = None
    BsmtExposure: Optional[str] = None
    BsmtFinType1: Optional[str] = None
    BsmtFinSF1: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    BsmtFinType2: Optional[str] = None
    BsmtFinSF2: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    BsmtUnfSF: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    TotalBsmtSF: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    Heating: Optional[str] = None
    HeatingQC: Optional[str] = None
    CentralAir: Optional[str] = None
    Electrical: Optional[str] = None
    first_flr_sf: Optional[float] = Field(
        default=None, alias="1stFlrSF", ge=0, allow_inf_nan=False
    )
    second_flr_sf: Optional[float] = Field(
        default=None, alias="2ndFlrSF", ge=0, allow_inf_nan=False
    )
    LowQualFinSF: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    GrLivArea: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    BsmtFullBath: Optional[int] = Field(default=None, ge=0)
    BsmtHalfBath: Optional[int] = Field(default=None, ge=0)
    FullBath: Optional[int] = Field(default=None, ge=0)
    HalfBath: Optional[int] = Field(default=None, ge=0)
    BedroomAbvGr: Optional[int] = Field(default=None, ge=0)
    KitchenAbvGr: Optional[int] = Field(default=None, ge=0)
    KitchenQual: Optional[str] = None
    TotRmsAbvGrd: Optional[int] = Field(default=None, ge=0)
    Functional: Optional[str] = None
    Fireplaces: Optional[int] = Field(default=None, ge=0)
    FireplaceQu: Optional[str] = None
    GarageType: Optional[str] = None
    # Upper bound 2300 preserves raw typo values (e.g., 2207) so DomainSemanticImputer repairs them
    GarageYrBlt: Optional[int] = Field(default=None, ge=1800, le=2300)
    GarageFinish: Optional[str] = None
    GarageCars: Optional[int] = Field(default=None, ge=0)
    GarageArea: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    GarageQual: Optional[str] = None
    GarageCond: Optional[str] = None
    PavedDrive: Optional[str] = None
    WoodDeckSF: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    OpenPorchSF: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    EnclosedPorch: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    three_ssn_porch: Optional[float] = Field(
        default=None, alias="3SsnPorch", ge=0, allow_inf_nan=False
    )
    ScreenPorch: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    PoolArea: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    PoolQC: Optional[str] = None
    Fence: Optional[str] = None
    MiscFeature: Optional[str] = None
    MiscVal: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    MoSold: Optional[int] = Field(default=None, ge=1, le=12)
    YrSold: Optional[int] = Field(default=None, ge=1800, le=2200)
    SaleType: Optional[str] = None
    SaleCondition: Optional[str] = None

    @field_validator("MSSubClass", mode="before")
    @classmethod
    def reject_boolean_subclass(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("MSSubClass must be an integer code or string, not a boolean.")
        return value


class RootResponse(BaseModel):
    """Lightweight service discovery payload returned by GET /."""

    service: str
    version: str
    status: Literal["ok", "degraded"]
    model_alias: str
    model_version: Optional[str] = None
    endpoints: Dict[str, str]


class PredictionResponse(BaseModel):
    """Response payload returned by POST /predict."""

    predicted_sale_price: float = Field(
        ...,
        description="Predicted property sale price on the original USD scale.",
    )
    currency: str = Field(default="USD")
    model_name: str
    model_version: str
    model_alias: str
    run_id: str
    request_id: str


class HealthResponse(BaseModel):
    """Response payload returned by GET /health (200 when ready, 503 when degraded)."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str
    model_alias: str
    model_version: Optional[str] = None
    run_id: Optional[str] = None
    quality_gate_status: Optional[str] = None
    tracking_uri: str
    loaded_at_utc: Optional[str] = None
    promoted_at_utc: Optional[str] = None
    rolled_back_at_utc: Optional[str] = None
    last_error: Optional[str] = None
    last_error_at_utc: Optional[str] = None


class ReloadResponse(BaseModel):
    """Response payload returned by POST /admin/reload on successful hot-reload."""

    status: Literal["reloaded"]
    previous_version: Optional[str] = None
    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    loaded_at_utc: str
    request_id: str


class ErrorResponse(BaseModel):
    """Structured error payload for validation, auth, and serving failures."""

    error: str
    message: str
    forbidden_fields: Optional[List[str]] = None
    hints: Optional[List[str]] = None
    details: Optional[List[Dict[str, Any]]] = None
    request_id: Optional[str] = None