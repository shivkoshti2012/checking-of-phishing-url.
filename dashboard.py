from datetime import date, timedelta
from fastapi import APIRouter, Depends
from sqlalchemy import select, func, cast, Date
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.scan_history import ScanHistory
from app.models.model_registry import ModelRegistry
from app.schemas.dashboard import DashboardStats, DailyScanCount, RecentScanItem

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/stats", response_model=DashboardStats)
async def get_stats(db: AsyncSession = Depends(get_db)):
    total = (await db.execute(select(func.count()).select_from(ScanHistory))).scalar_one()

    phishing_count = (
        await db.execute(
            select(func.count()).select_from(ScanHistory)
            .where(ScanHistory.prediction == "phishing")
        )
    ).scalar_one()

    legitimate_count = (
        await db.execute(
            select(func.count()).select_from(ScanHistory)
            .where(ScanHistory.prediction == "legitimate")
        )
    ).scalar_one()

    avg_conf_row = (
        await db.execute(select(func.avg(ScanHistory.confidence)).select_from(ScanHistory))
    ).scalar_one()
    avg_confidence = round(float(avg_conf_row or 0.0), 4)

    # Active model name
    active_model_row = (
        await db.execute(
            select(ModelRegistry.model_name).where(ModelRegistry.is_active == True).limit(1)  # noqa: E712
        )
    ).scalar_one_or_none()

    recent_rows = (
        await db.execute(
            select(ScanHistory).order_by(ScanHistory.created_at.desc()).limit(10)
        )
    ).scalars().all()

    recent_scans = [
        RecentScanItem(
            id=r.id,
            url=r.url,
            prediction=r.prediction,
            confidence=r.confidence or 0.0,
            risk_level=(
                "high"   if r.prediction == "phishing" and (r.confidence or 0) >= 0.80
                else "medium" if r.prediction == "phishing"
                else "low"
            ),
            model_used=r.model_used or "unknown",
            scanned_at=r.created_at.isoformat() if r.created_at else "",
        )
        for r in recent_rows
    ]

    # ── Scans per day for the last 7 days ────────────────────────────────────
    today = date.today()
    week_ago = today - timedelta(days=6)

    try:
        day_rows = (
            await db.execute(
                select(
                    cast(ScanHistory.created_at, Date).label("day"),
                    func.count().label("cnt"),
                )
                .where(cast(ScanHistory.created_at, Date) >= week_ago)
                .group_by(cast(ScanHistory.created_at, Date))
                .order_by(cast(ScanHistory.created_at, Date))
            )
        ).all()
        day_map = {str(row.day): row.cnt for row in day_rows}
    except Exception:
        day_map = {}

    scans_by_day = [
        DailyScanCount(
            date=str(today - timedelta(days=6 - i)),
            count=day_map.get(str(today - timedelta(days=6 - i)), 0),
        )
        for i in range(7)
    ]

    return DashboardStats(
        total_scans=total,
        phishing_count=phishing_count,
        legitimate_count=legitimate_count,
        avg_confidence=avg_confidence,
        active_model=active_model_row,
        recent_scans=recent_scans,
        scans_by_day=scans_by_day,
    )
