from pydantic import BaseModel

from app.schemas.count import Box


class ExemplarCountData(BaseModel):
    count: int
    threshold: float
    separation: float
    ambiguous: bool
    near_threshold: int
    rejected_by_color: int
    exemplars: list[list[float]]
    boxes: list[Box]
    notes: list[str]
    tray_id: str | None = None
    staff_id: str | None = None


class ExemplarCountResponse(BaseModel):
    success: bool = True
    data: ExemplarCountData
