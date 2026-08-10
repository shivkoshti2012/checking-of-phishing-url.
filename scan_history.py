from datetime import datetime
from sqlalchemy import Integer, Text, VARCHAR, Float, JSON, DateTime
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base


class ScanHistory(Base):
    __tablename__ = "scan_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    prediction: Mapped[str] = mapped_column(VARCHAR(20), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_used: Mapped[str | None] = mapped_column(VARCHAR(100), nullable=True)
    features_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    shap_values_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )
