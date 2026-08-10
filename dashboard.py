from pydantic import BaseModel


class RecentScanItem(BaseModel):
    id: int
    url: str
    prediction: str
    confidence: float
    risk_level: str
    model_used: str
    scanned_at: str


class DailyScanCount(BaseModel):
    date: str   # ISO date string, e.g. "2025-03-21"
    count: int


class DashboardStats(BaseModel):
    total_scans: int
    phishing_count: int
    legitimate_count: int
    avg_confidence: float
    active_model: str | None
    recent_scans: list[RecentScanItem]
    scans_by_day: list[DailyScanCount] = []


class HistoryResponse(BaseModel):
    items: list
    total: int
    page: int
    per_page: int
    pages: int
