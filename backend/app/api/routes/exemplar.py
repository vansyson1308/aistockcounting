"""Training-free counting: the user taps one item, the API counts all like it."""

import asyncio
import json

from fastapi import APIRouter, File, Form, UploadFile, status

from app.agent.tools.exemplar_count import exemplar_count
from app.core.audit import audit_log
from app.core.errors import api_error
from app.cv.exemplar_count import ExemplarError
from app.cv.imageio import ImageDecodeError, decode_image
from app.schemas.exemplar import ExemplarCountResponse
from app.utils.image_validation import (
    validate_decodable_image,
    validate_file_size,
    validate_file_type,
)

router = APIRouter(prefix="", tags=["Counting"])

MAX_EXEMPLARS = 5


def _parse_exemplars(raw: str) -> list[tuple[float, float, float, float]]:
    """Accept ``[[x, y, w, h], ...]`` or ``[{"x":..,"y":..,"w":..,"h":..}, ...]``."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, list) or not 1 <= len(data) <= MAX_EXEMPLARS:
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "INVALID_EXEMPLAR",
            f"exemplars must be a JSON list of 1 to {MAX_EXEMPLARS} boxes.",
        )
    boxes: list[tuple[float, float, float, float]] = []
    for item in data:
        if isinstance(item, dict):
            item = [item.get(k) for k in ("x", "y", "w", "h")]
        if (
            not isinstance(item, list)
            or len(item) != 4
            or not all(
                isinstance(v, int | float) and not isinstance(v, bool) for v in item
            )
        ):
            raise api_error(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "INVALID_EXEMPLAR",
                "Each exemplar must be [x, y, w, h] in image pixels.",
            )
        boxes.append(tuple(float(v) for v in item))  # type: ignore[arg-type]
    return boxes


@router.post(
    "/count-like",
    response_model=ExemplarCountResponse,
    summary="Count every item that looks like the tapped exemplar(s)",
)
async def count_like_items(
    image: UploadFile = File(...),
    exemplars: str = Form(..., description="JSON list of [x, y, w, h] boxes"),
    tray_id: str | None = Form(default=None),
    staff_id: str | None = Form(default=None),
) -> ExemplarCountResponse:
    validate_file_type(image)
    payload = await image.read()
    validate_file_size(payload)
    validate_decodable_image(payload)
    boxes = _parse_exemplars(exemplars)
    try:
        img = decode_image(payload)
    except ImageDecodeError:
        raise api_error(
            status.HTTP_400_BAD_REQUEST, "INVALID_IMAGE", "Invalid image payload."
        )
    try:
        res = await asyncio.to_thread(exemplar_count, img, boxes)
    except ExemplarError as exc:
        raise api_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "INVALID_EXEMPLAR", str(exc)
        )

    out = res.outputs()
    audit_log(
        "COUNT_LIKE",
        staff_id,
        {"tray_id": tray_id, "detected_count": out["count"]},
    )
    return ExemplarCountResponse(data={"tray_id": tray_id, "staff_id": staff_id, **out})
