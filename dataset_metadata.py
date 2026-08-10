from datetime import datetime
from sqlalchemy import Integer, VARCHAR, DateTime
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base


class DatasetMetadata(Base):
    __tablename__ = "dataset_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_name: Mapped[str] = mapped_column(VARCHAR(100), nullable=False)
    total_records: Mapped[int | None] = mapped_column(Integer, nullable=True)
    phishing_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    legitimate_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )
