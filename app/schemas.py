"""app/schemas.py — kontrak input/output API (Pydantic).

Request /predict SAMA PERSIS dengan Day 46: client tidak perlu tahu bahwa sekarang
modelnya diambil dari MLflow Registry. Response menambah request_id & latency_ms.
"""
from __future__ import annotations
from pydantic import BaseModel, Field, ConfigDict

class HouseFeatures(BaseModel):
    """Satu rumah = satu baris fitur. Nama & tipe field = kolom training."""

    model_config = ConfigDict(populate_by_name=True)

    OverallQual: int = Field(ge=1, le=10, examples=[7])
    GrLivArea: int = Field(gt=0, le=20_000, examples=[1710])
    GarageArea: int = Field(ge=0, le=5_000, examples=[548])
    TotalBsmtSF: int = Field(ge=0, le=20_000, examples=[856])
    first_flr_sf: int = Field(alias="1stFlrSF", gt=0, le=20_000, examples=[856])
    FullBath: int = Field(ge=0, le=10, examples=[2])
    TotRmsAbvGrd: int = Field(ge=1, le=30, examples=[8])
    YearBuilt: int = Field(ge=1800, le=2030, examples=[2003])
    YearRemodAdd: int = Field(ge=1800, le=2030, examples=[2003])
    LotArea: int = Field(gt=0, le=500_000, examples=[8450])


class PredictionResponse(BaseModel):
    harga_prediksi: int = Field(description="Prediksi harga (USD)")
    model_version: str = Field(description="Versi model di MLflow Registry yang menjawab")
    request_id: str = Field(description="ID untuk mencari baris log request ini")
    latency_ms: float
