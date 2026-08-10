from typing import Literal
from pydantic import BaseModel


class FeedbackRequest(BaseModel):
    scan_id: int
    reported_label: Literal["phishing", "legitimate"]
    note: str | None = None


class FeedbackResponse(BaseModel):
    id: int
    message: str

    model_config = {"from_attributes": True}
