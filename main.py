import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.api import scan_router, feedback_router, models_router, dashboard_router
from app.middleware import RequestLoggingMiddleware, ScanRateLimitMiddleware

log = logging.getLogger(__name__)

# ── Logging configuration ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan: load the ML model once at startup, clean up on shutdown.
    The PhishingPredictor singleton is stored on ``app.state.predictor`` so every
    route can access it, and also registered via ``init_predictor()`` so the
    module-level ``get_predictor()`` accessor works for simple dependency injection.
    """
    from app.services.predictor import init_predictor
    log.info("Starting up — loading PhishingPredictor …")
    try:
        predictor = init_predictor()
        app.state.predictor = predictor
        log.info("PhishingPredictor ready: model=%s", predictor._model_name)
    except Exception as exc:
        log.warning("PhishingPredictor failed to load at startup: %s", exc)
        log.warning("API will start, but /api/scan will return 503 until a model is trained.")
        app.state.predictor = None
    yield
    # Shutdown
    log.info("Shutting down PhishingPredictor.")
    app.state.predictor = None


app = FastAPI(
    title="Phishing Detector API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware (outermost first — rate limit wraps logging wraps CORS wraps routes) ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(ScanRateLimitMiddleware, max_calls=60, window_secs=60)


# ── Global exception handlers ─────────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return 422 with a flat, human-readable error message."""
    errors = exc.errors()
    # Extract the first message — usually the most meaningful one
    first_msg = errors[0].get("msg", "Invalid request") if errors else "Invalid request"
    # Strip Pydantic's "Value error, " prefix if present
    first_msg = first_msg.removeprefix("Value error, ")
    log.info("Validation error on %s %s: %s", request.method, request.url.path, first_msg)
    return JSONResponse(
        status_code=422,
        content={"detail": first_msg, "errors": errors},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all handler — prevent raw tracebacks leaking to the client."""
    log.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred. Please try again later."},
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(scan_router)
app.include_router(feedback_router)
app.include_router(models_router)
app.include_router(dashboard_router)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/api/health", tags=["health"])
async def health(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    model_status = "ready" if predictor is not None else "no_model"
    model_name   = getattr(predictor, "_model_name", None) if predictor else None
    return {
        "status":       "ok",
        "version":      "1.0.0",
        "model_status": model_status,
        "model_name":   model_name,
    }
