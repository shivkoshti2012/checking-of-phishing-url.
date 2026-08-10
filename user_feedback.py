from datetime import datetime
from sqlalchemy import Integer, VARCHAR, Text, DateTime, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class UserFeedback(Base):
    __tablename__ = "user_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("scan_history.id", ondelete="CASCADE"), nullable=False
    )
    reported_label: Mapped[str] = mapped_column(VARCHAR(20), nullable=False)
    feedback_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    scan: Mapped["ScanHistory"] = relationship("ScanHistory", backref="feedback")  # noqa: F821
