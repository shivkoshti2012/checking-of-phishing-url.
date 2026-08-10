from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select, func, asc, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.scan_history import ScanHistory
from app.schemas.scan import ScanRequest, ScanResponse
from app.schemas.dashboard import HistoryResponse
from app.services.predictor import PhishingPredictor

router = APIRouter(prefix="/api/scan", tags=["scan"])


# ── Dependency: pull singleton from app.state ─────────────────────────────────

def _get_predictor(request: Request) -> PhishingPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        # Fallback: try module-level singleton (e.g. during testing)
        from app.services.predictor import get_predictor
        predictor = get_predictor()
    return predictor


# ── Response builder ──────────────────────────────────────────────────────────

def _to_response(row: ScanHistory, result: dict | None = None) -> ScanResponse:
    return ScanResponse(
        id               = row.id,
        url              = row.url,
        prediction       = row.prediction,
        confidence       = row.confidence or 0.0,
        risk_level       = (
            "high"   if (row.prediction == "phishing" and (row.confidence or 0) >= 0.80)
            else "medium" if row.prediction == "phishing"
            else "low"
        ),
        features         = row.features_json or {},
        shap_explanation = row.shap_values_json or [],
        model_used       = row.model_used or "unknown",
        scanned_at       = row.created_at.isoformat() if row.created_at else "",
        # Rich explainability — only present on fresh scans (not history rows)
        top_features     = (result or {}).get("top_features", []),
        explanation_plot = (result or {}).get("explanation_plot", ""),
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("", response_model=ScanResponse, status_code=201)
async def scan_url(
    payload:   ScanRequest,
    db:        AsyncSession         = Depends(get_db),
    predictor: PhishingPredictor    = Depends(_get_predictor),
):
    """
    Scan a URL for phishing.

    - Runs feature extraction → ML inference → SHAP explanation
      (via PhishingPredictor.predict_and_save, which offloads CPU work to a
      thread pool so the event loop is never blocked)
    - Persists the result to scan_history
    - Returns the full ScanResponse including top_features and explanation_plot
    """
    try:
        result, row = await predictor.predict_and_save(payload.url, db)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return _to_response(row, result)


@router.get("/history", response_model=HistoryResponse)
async def get_history(
    page:   int          = Query(1,   ge=1),
    limit:  int          = Query(20,  ge=1, le=100),
    filter: str | None   = Query(None, description="'phishing' or 'legitimate'"),
    search: str | None   = Query(None, description="URL substring search (case-insensitive)"),
    sort:   str          = Query("newest", description="newest|oldest|confidence_high|confidence_low"),
    db:     AsyncSession = Depends(get_db),
):
    # ── Ordering ──────────────────────────────────────────────────────────────
    _sort_map = {
        "newest":          desc(ScanHistory.created_at),
        "oldest":          asc(ScanHistory.created_at),
        "confidence_high": desc(ScanHistory.confidence),
        "confidence_low":  asc(ScanHistory.confidence),
    }
    order_clause = _sort_map.get(sort, desc(ScanHistory.created_at))

    # ── Base queries ──────────────────────────────────────────────────────────
    offset      = (page - 1) * limit
    query       = select(ScanHistory).order_by(order_clause)
    count_query = select(func.count()).select_from(ScanHistory)

    # ── Prediction filter ─────────────────────────────────────────────────────
    if filter in ("phishing", "legitimate"):
        query       = query.where(ScanHistory.prediction == filter)
        count_query = count_query.where(ScanHistory.prediction == filter)

    # ── URL search ────────────────────────────────────────────────────────────
    if search and search.strip():
        pattern     = f"%{search.strip().lower()}%"
        search_cond = func.lower(ScanHistory.url).like(pattern)
        query       = query.where(search_cond)
        count_query = count_query.where(search_cond)

    total = (await db.execute(count_query)).scalar_one()
    rows  = (await db.execute(query.offset(offset).limit(limit))).scalars().all()

    return HistoryResponse(
        items    = [_to_response(r) for r in rows],
        total    = total,
        page     = page,
        per_page = limit,
        pages    = -(-total // limit),   # ceiling division
    )


@router.get("/{scan_id}", response_model=ScanResponse)
async def get_scan(scan_id: int, db: AsyncSession = Depends(get_db)):
    row = await db.get(ScanHistory, scan_id)
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    return _to_response(row)
