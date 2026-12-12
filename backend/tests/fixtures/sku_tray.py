"""Procedural multi-SKU trays for the exemplar-counting tests. TESTS ONLY.

Each tray mixes several kinds of item (SKUs) with random rotation, small size
changes, a lighting gradient, sensor noise, JPEG compression and optional glare,
and knows the ground-truth box of every item per SKU. Like ``synth_tray``, these
images are never used for training or for any reported accuracy number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

GOLD = (55, 165, 215)  # BGR
SILVER = (205, 205, 210)
ROSE = (120, 140, 215)


@dataclass
class SkuTray:
    image: np.ndarray
    boxes: dict[str, list[tuple[float, float, float, float]]] = field(
        default_factory=dict
    )

    def count(self, sku: str) -> int:
        return len(self.boxes.get(sku, []))


def _rot(pts: np.ndarray, angle: float, cx: float, cy: float) -> np.ndarray:
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[c, -s], [s, c]])
    return pts @ r.T + np.array([cx, cy])


def _shape_points(kind: str, size: float) -> list[np.ndarray]:
    """Polygons (item-centred, unrotated) that make up one item."""
    t = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    if kind == "ring":
        outer = np.stack([np.cos(t), np.sin(t)], 1) * size
        return [outer]
    if kind == "pendant":  # teardrop with a bail on top: not symmetric
        x = np.sin(t) * size * 0.62
        y = -np.cos(t) * size
        y = np.where(y < 0, y * 0.55, y)  # narrow top, round bottom
        drop = np.stack([x, y + size * 0.15], 1)
        bail = np.stack([np.cos(t) * size * 0.2, np.sin(t) * size * 0.2 - size], 1)
        return [drop, bail]
    if kind == "bar":  # bar earring
        w, h = size * 1.1, size * 0.35
        return [np.array([[-w, -h], [w, -h], [w, h], [-w, h]], np.float64)]
    raise ValueError(kind)


def _draw(
    img: np.ndarray,
    kind: str,
    color: tuple[int, int, int],
    cx: float,
    cy: float,
    size: float,
    angle: float,
) -> tuple[float, float, float, float]:
    polys = [_rot(p, angle, cx, cy) for p in _shape_points(kind, size)]
    col = tuple(float(v) for v in color)
    dark = tuple(float(v) * 0.55 for v in color)
    for p in polys:
        cv2.fillPoly(img, [np.round(p).astype(np.int32)], col, cv2.LINE_AA)
        cv2.polylines(img, [np.round(p).astype(np.int32)], True, dark, 2, cv2.LINE_AA)
    if kind == "ring":  # the hole shows the tray
        cv2.circle(img, (round(cx), round(cy)), round(size * 0.58), (38, 30, 32), -1)
        cv2.circle(
            img, (round(cx), round(cy)), round(size * 0.58), dark, 2, cv2.LINE_AA
        )
    # A specular highlight that rotates with the item.
    hx, hy = _rot(np.array([[-size * 0.35, -size * 0.3]]), angle, cx, cy)[0]
    cv2.circle(
        img, (round(hx), round(hy)), max(2, round(size * 0.12)), (245, 245, 245), -1
    )
    allp = np.vstack(polys)
    x0, y0 = allp.min(0)
    x1, y1 = allp.max(0)
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def make_sku_tray(
    plan: dict[str, tuple[str, tuple[int, int, int], int]],
    *,
    seed: int = 0,
    size: tuple[int, int] = (900, 1200),
    item_size: float = 34.0,
    size_jitter: float = 0.06,
    gradient: float = 0.35,
    noise: float = 4.0,
    glare: bool = False,
    jpeg: int = 88,
    gap: float = 1.15,
) -> SkuTray:
    """Draw a tray. ``plan`` maps sku -> (kind, colour, n)."""
    rng = np.random.default_rng(seed)
    H, W = size
    img = np.zeros((H, W, 3), np.float32)
    img[:] = (38, 30, 32)  # dark velvet
    velvet = rng.normal(0, 5, (H // 4, W // 4)).astype(np.float32)
    velvet = cv2.resize(cv2.GaussianBlur(velvet, (5, 5), 0), (W, H))
    img += velvet[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)

    placed: list[tuple[float, float, float]] = []
    out = SkuTray(image=img)
    order = [(sku, spec) for sku, spec in plan.items() for _ in range(spec[2])]
    rng.shuffle(order)
    for sku, (kind, color, _n) in order:
        sz = item_size * (1 + rng.uniform(-size_jitter, size_jitter))
        for _try in range(400):
            cx = rng.uniform(sz * 1.6, W - sz * 1.6)
            cy = rng.uniform(sz * 1.6, H - sz * 1.6)
            if all(
                math.hypot(cx - px, cy - py) > (sz + ps) * gap for px, py, ps in placed
            ):
                break
        else:
            raise RuntimeError("tray too full")
        placed.append((cx, cy, sz))
        c = tuple(int(np.clip(v + rng.normal(0, 6), 0, 255)) for v in color)
        box = _draw(img, kind, c, cx, cy, sz, float(rng.uniform(0, 360)))
        out.boxes.setdefault(sku, []).append(box)

    f = img.astype(np.float32)
    if gradient:
        ramp = np.linspace(1 - gradient, 1 + gradient * 0.4, W, dtype=np.float32)
        f *= ramp[None, :, None]
    if glare:
        gy, gx = H * 0.3, W * 0.6
        yy, xx = np.mgrid[0:H, 0:W]
        blob = np.exp(-(((xx - gx) / (W * 0.12)) ** 2 + ((yy - gy) / (H * 0.1)) ** 2))
        f += (blob * 170)[..., None]
    f += rng.normal(0, noise, f.shape)
    img = np.clip(f, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
    assert ok
    out.image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


STANDARD = {
    "gold_pendant": ("pendant", GOLD, 9),
    "silver_pendant": ("pendant", SILVER, 6),
    "gold_ring": ("ring", GOLD, 8),
    "rose_bar": ("bar", ROSE, 5),
}
