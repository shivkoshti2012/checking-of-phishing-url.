import base64
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.model_registry import ModelRegistry
from app.schemas.model import ModelInfo

# Candidate directories to search for model result plots
_HERE         = Path(__file__).resolve().parents[3]   # project root
_PLOT_SEARCH  = [
    _HERE / "ml" / "results" / "plots",
    _HERE / "ml" / "results",
    _HERE / "ml" / "saved_models",
]

router = APIRouter(prefix="/api/models", tags=["models"])


def _reload(request: Request) -> None:
    """Reload the active model in the PhishingPredictor singleton."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is not None:
        predictor.reload_model()
    else:
        # Graceful fallback: try legacy lru_cache clear
        try:
            from app.services.prediction import reload_model as _legacy_reload
            _legacy_reload()
        except Exception:
            pass


def _to_info(row: ModelRegistry) -> ModelInfo:
    return ModelInfo(
        id=row.id,
        model_name=row.model_name,
        model_type=row.model_type,
        accuracy=row.accuracy,
        precision_score=row.precision_score,
        recall=row.recall,
        f1_score=row.f1_score,
        roc_auc=row.roc_auc,
        is_active=row.is_active,
        trained_at=row.trained_at.isoformat() if row.trained_at else None,
    )


def _find_plot(model_name: str, chart_type: str) -> Path | None:
    """Search candidate directories for a model plot image."""
    slug  = model_name.lower().replace(" ", "_").replace("-", "_")
    # Try multiple filename patterns the training scripts may produce
    stems = [
        f"{slug}_{chart_type}",
        f"{model_name}_{chart_type}",
        f"{chart_type}_{slug}",
        f"{chart_type}_{model_name}",
        slug,
    ]
    for directory in _PLOT_SEARCH:
        if not directory.is_dir():
            continue
        for stem in stems:
            for ext in (".png", ".jpg", ".jpeg", ".svg"):
                candidate = directory / (stem + ext)
                if candidate.is_file():
                    return candidate
    return None


@router.get("", response_model=list[ModelInfo])
async def list_models(db: AsyncSession = Depends(get_db)):
    rows = (
        await db.execute(select(ModelRegistry).order_by(ModelRegistry.created_at.desc()))
    ).scalars().all()
    return [_to_info(r) for r in rows]


@router.get("/active", response_model=ModelInfo)
async def get_active_model(db: AsyncSession = Depends(get_db)):
    row = (
        await db.execute(
            select(ModelRegistry).where(ModelRegistry.is_active == True).limit(1)  # noqa: E712
        )
    ).scalars().first()
    if not row:
        raise HTTPException(status_code=404, detail="No active model found")
    return _to_info(row)


@router.put("/{model_id}/activate", response_model=ModelInfo)
async def activate_model(
    model_id: int,
    request:  Request,
    db:       AsyncSession = Depends(get_db),
):
    target = await db.get(ModelRegistry, model_id)
    if not target:
        raise HTTPException(status_code=404, detail="Model not found")

    # Deactivate all others
    all_rows = (await db.execute(select(ModelRegistry))).scalars().all()
    for r in all_rows:
        r.is_active = False

    target.is_active = True
    await db.commit()
    await db.refresh(target)
    _reload(request)   # hot-swap the in-memory model
    return _to_info(target)


@router.get("/{model_id}/chart/{chart_type}")
async def get_model_chart(
    model_id:   int,
    chart_type: str,   # "confusion_matrix" | "roc_curve"
    db: AsyncSession = Depends(get_db),
):
    """
    Return a base64-encoded plot image for a model, if one exists on disk.
    chart_type must be 'confusion_matrix' or 'roc_curve'.
    """
    if chart_type not in ("confusion_matrix", "roc_curve"):
        raise HTTPException(status_code=400, detail="chart_type must be confusion_matrix or roc_curve")

    row = await db.get(ModelRegistry, model_id)
    if not row:
        raise HTTPException(status_code=404, detail="Model not found")

    path = _find_plot(row.model_name, chart_type)
    if path is None:
        raise HTTPException(status_code=404, detail="Chart image not found")

    image_b64 = base64.b64encode(path.read_bytes()).decode()
    mime      = "image/svg+xml" if path.suffix == ".svg" else "image/png"
    return JSONResponse({"image_b64": image_b64, "mime": mime})
