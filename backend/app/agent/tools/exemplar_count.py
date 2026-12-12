"""exemplar_count: count every item that looks like the one(s) the user tapped.

A thin agent-tool wrapper over :func:`app.cv.exemplar_count.count_like`. It
needs no trained weights: one box drawn around a single item is enough to
count the others of the same SKU on the tray, and items of another colour or
shape are left out. The evidence image shows the exemplars in cyan, counted
items in green and items close to the threshold in orange.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.agent.tools.draw import CYAN, GREEN, ORANGE, banner, fit
from app.agent.tools.types import ToolResultBase
from app.cv.exemplar_count import Box, ExemplarConfig, ExemplarCount, count_like


@dataclass(frozen=True)
class ExemplarResult(ToolResultBase):
    result: ExemplarCount

    @property
    def count(self) -> int:
        return self.result.count

    def outputs(self) -> dict[str, Any]:
        return self.result.as_dict()


def _evidence(img_bgr: np.ndarray, res: ExemplarCount) -> np.ndarray:
    view, s = fit(img_bgr)
    near = set(res.near_threshold)
    for i, d in enumerate(res.dets):
        if d.conf >= 1.0:  # exemplars are drawn below
            continue
        color = ORANGE if i in near else GREEN
        p0 = (int(d.x * s), int(d.y * s))
        p1 = (int((d.x + d.w) * s), int((d.y + d.h) * s))
        cv2.rectangle(view, p0, p1, color, 2)
    for x, y, w, h in res.exemplars:
        p0 = (int(x * s), int(y * s))
        p1 = (int((x + w) * s), int((y + h) * s))
        cv2.rectangle(view, p0, p1, CYAN, 3)
    lines = [f"exemplar count: {res.count}  (threshold {res.threshold:.2f})"]
    if res.ambiguous:
        lines.append("ambiguous: scores do not separate clearly, please review")
    if res.rejected_by_color:
        lines.append(
            f"{res.rejected_by_color} same-shape item(s) of another colour left out"
        )
    return banner(view, lines)


def exemplar_count(
    img_bgr: np.ndarray,
    exemplars: Sequence[Box],
    cfg: ExemplarConfig | None = None,
) -> ExemplarResult:
    """Count items like ``exemplars`` (``x, y, w, h`` boxes in image pixels)."""
    res = count_like(img_bgr, exemplars, cfg)
    return ExemplarResult(evidence=_evidence(img_bgr, res), result=res)
