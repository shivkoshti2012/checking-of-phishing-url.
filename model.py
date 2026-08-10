from pydantic import BaseModel


class ModelInfo(BaseModel):
    id: int
    model_name: str
    model_type: str
    accuracy: float | None
    precision_score: float | None
    recall: float | None
    f1_score: float | None
    roc_auc: float | None
    is_active: bool
    trained_at: str | None     # ISO datetime string, or None

    model_config = {"from_attributes": True}
