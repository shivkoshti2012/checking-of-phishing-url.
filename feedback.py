import logging
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.scan_history import ScanHistory
from app.models.user_feedback import UserFeedback
from app.schemas.feedback import FeedbackRequest, FeedbackResponse

log = logging.getLogger("phishguard.feedback")
router = APIRouter(prefix="/api/feedback", tags=["feedback"])

_MAX_NOTE_LENGTH = 1_000
_VALID_LABELS = {"phishing", "legitimate"}


@router.post("", response_model=FeedbackResponse, status_code=201)
async def submit_feedback(payload: FeedbackRequest, db: AsyncSession = Depends(get_db)):
    # Validate reported_label
    if payload.reported_label not in _VALID_LABELS:
        raise HTTPException(
            status_code=422,
            detail=f"reported_label must be one of: {', '.join(sorted(_VALID_LABELS))}",
        )

    # Validate note length
    note = (payload.note or "").strip()
    if len(note) > _MAX_NOTE_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Feedback note is too long ({len(note):,} characters). Maximum is {_MAX_NOTE_LENGTH:,}.",
        )

    scan = await db.get(ScanHistory, payload.scan_id)
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")

    row = UserFeedback(
        scan_id=payload.scan_id,
        reported_label=payload.reported_label,
        feedback_note=note or None,
        created_at=datetime.utcnow(),
    )
    db.add(row)
    try:
        await db.commit()
        await db.refresh(row)
    except Exception as exc:
        await db.rollback()
        log.exception("Failed to save feedback for scan_id=%s: %s", payload.scan_id, exc)
        raise HTTPException(status_code=500, detail="Failed to save feedback. Please try again.")

    log.info("Feedback saved: id=%s scan_id=%s label=%s", row.id, payload.scan_id, payload.reported_label)
    return FeedbackResponse(id=row.id, message="Feedback recorded. Thank you!")
