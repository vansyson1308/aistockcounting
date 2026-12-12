"""Exemplar counting: tap one item, count every item like it. No training.

The ONNX detector needs labelled tray photos before it can count anything, and
the classical baseline counts every bright blob whatever it is. This module
counts *one SKU* from the photo itself: the user marks one item (or a few),
and the counter finds every other item that looks like it, at any rotation and
at small changes of size, while it ignores items of another kind (a silver ring
next to the gold one it was shown, for example).

How it works (OpenCV only, deterministic):

1. **Templates.** Each exemplar is cut with a margin, rotated in steps of
   ``angle_step`` degrees and scaled to every value in ``scales``, then cropped
   back to the exemplar's own size. Rotations are taken over 360 degrees because
   tray items are rarely symmetric (a pendant hangs one way).
2. **Shape score.** Each template is matched against two illumination-robust
   channels of the photo: CLAHE-equalised grey and the gradient magnitude
   (``cv2.matchTemplate`` with ``TM_CCOEFF_NORMED``). The two maps are averaged,
   and the best template is kept per pixel. A channel where the template is flat
   (no variance) is skipped, because a normalised correlation there is noise.
3. **Peaks.** Local maxima of the score map become candidates. Each carries the
   oriented rectangle of the item (from the exemplar's item pixels, rotated with
   the template), and a candidate whose centre lies on an item already taken is
   the same item, which handles long items at any angle better than box IoU.
4. **Same-SKU colour check.** The colour of each candidate's item pixels (the
   pixels that differ most from the box border, so a ring's hole does not count)
   is compared with the exemplars' in Lab, with lightness down-weighted so the
   lighting does not matter. A candidate that matches in shape but not in colour
   gets its score halved per ``color_falloff``, so a silver ring is not gold.
5. **Refinement.** The best coarse candidates are searched again at finer
   angles and sizes. A true item then scores close to the exemplar, while a
   partial match (half a bar earring, the rim of another piece) does not.
6. **Self-calibrating threshold.** The exemplar matches itself with a score of
   1, true items crowd near it and everything else sits lower. The threshold is
   the widest gap between consecutive candidate scores, kept inside
   ``[thr_floor, thr_ceil]``. When that gap is narrow the result is flagged
   ``ambiguous``, which the agent treats as weak evidence (a person looks).

Every exemplar box is always counted: the user said it is an item.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.services.detector_cv import Det

Box = tuple[float, float, float, float]  # x, y, w, h in image pixels


class ExemplarError(ValueError):
    """The exemplar boxes cannot be used (outside the image, too small...)."""


@dataclass(frozen=True)
class ExemplarConfig:
    max_side: int = 1024  # the photo is downscaled to this before matching
    min_exemplar_px: int = 20  # exemplar's short side after downscaling
    scales: tuple[float, ...] = (0.85, 0.92, 1.0, 1.08, 1.16)
    angle_step: int = 30  # degrees; 360 must be divisible by it
    peak_floor: float = 0.30  # candidates below this shape score are ignored
    thr_floor: float = 0.45
    thr_ceil: float = 0.85
    nms_iou: float = 0.30
    color_tolerance: float = 14.0  # colour distance accepted without penalty
    color_falloff: float = 14.0  # every extra falloff halves the score
    min_separation: float = 0.12  # gap between the two score groups to trust
    max_candidates: int = 600
    refine_angle: float = 5.0  # degrees, fine search around coarse matches
    refine_top: int = 150  # coarse candidates refined (best first)


@dataclass(frozen=True)
class ExemplarCount:
    dets: tuple[Det, ...]
    count: int
    threshold: float
    separation: float  # score gap at the threshold (larger = clearer)
    ambiguous: bool
    near_threshold: tuple[int, ...]  # indices of dets within 0.06 of threshold
    exemplars: tuple[Box, ...]
    rejected_by_color: int  # shape matches rejected only because of colour
    scale: float  # working-image scale used for matching
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "count": self.count,
            "threshold": round(self.threshold, 4),
            "separation": round(self.separation, 4),
            "ambiguous": self.ambiguous,
            "near_threshold": len(self.near_threshold),
            "rejected_by_color": self.rejected_by_color,
            "exemplars": [[round(v, 2) for v in b] for b in self.exemplars],
            "boxes": [d.as_dict() for d in self.dets],
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------- features


def _channels(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (equalised grey, gradient magnitude, Lab) as float32."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # OpenCV 8-bit Lab: L in 0..255 (=L*2.55), a/b offset by 128.
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return eq, mag, lab


def _rotated_crop(
    chan: np.ndarray, box: tuple[int, int, int, int], angle: float, scale: float
) -> np.ndarray | None:
    """Rotate/scale the neighbourhood of ``box`` and crop the box size back out."""
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    tw, th = max(4, round(w * scale)), max(4, round(h * scale))
    m = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    # Shift so that the item centre lands at the centre of the output patch.
    m[0, 2] += tw / 2.0 - cx
    m[1, 2] += th / 2.0 - cy
    out = cv2.warpAffine(
        chan, m, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    return out


def _item_color(lab: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray:
    """Colour of the item inside a box, robust to the lighting and to holes.

    The background colour is the median of the box border. Item pixels are the
    ones that differ from it most (the top third by Lab distance); the result is
    their median Lab. A ring's hole shows the tray, so a plain centre crop would
    describe the tray and not the ring.
    """
    H, W = lab.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(W, int(math.ceil(x + w))), min(H, int(math.ceil(y + h)))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return lab[min(H - 1, y0), min(W - 1, x0)].copy()
    patch = lab[y0:y1, x0:x1]
    border = np.concatenate(
        [patch[0], patch[-1], patch[1:-1, 0], patch[1:-1, -1]], axis=0
    )
    bg = np.median(border, axis=0)
    px = patch.reshape(-1, 3)
    dist = np.linalg.norm(px - bg, axis=1)
    cut = np.quantile(dist, 2.0 / 3.0)
    item = px[dist >= cut]
    return np.median(item, axis=0)


def _color_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Delta E with lightness down-weighted (lighting changes L, not chroma)."""
    d = a - b
    return np.sqrt((0.35 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def _gap_threshold(
    scores: np.ndarray, floor: float, ceil: float
) -> tuple[float, float]:
    """Threshold at the widest gap between consecutive candidate scores.

    True matches crowd near the exemplar's own score (1.0); partial matches (half
    an earring, the edge of another item) and the background sit lower. The
    widest gap whose upper side is at least ``floor`` separates them, and its
    width says how sure the split is. Returns (threshold, gap width).
    """
    s = np.sort(scores.astype(np.float64))[::-1]
    best_t, best_gap = floor, 0.0
    for i in range(s.size):
        hi = s[i]
        lo = s[i + 1] if i + 1 < s.size else 0.0
        if hi < floor:
            break
        t = (hi + lo) / 2.0
        if t > ceil:
            continue
        if hi - lo > best_gap:
            best_gap, best_t = hi - lo, t
    return float(np.clip(best_t, floor, ceil)), float(best_gap)


# --------------------------------------------------------------------------- counter


def _validate(
    boxes: Sequence[Sequence[float]], shape: tuple[int, int]
) -> list[tuple[float, float, float, float]]:
    if not boxes:
        raise ExemplarError("at least one exemplar box is required")
    H, W = shape
    out = []
    for b in boxes:
        if len(b) != 4:
            raise ExemplarError("an exemplar box is [x, y, w, h]")
        x, y, w, h = (float(v) for v in b)
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ExemplarError("exemplar box values must be finite")
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(W), x + w), min(float(H), y + h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ExemplarError("exemplar box lies outside the image")
        if x1 - x0 < 6 or y1 - y0 < 6:
            raise ExemplarError("exemplar box is too small: draw it around one item")
        if (x1 - x0) * (y1 - y0) > 0.25 * W * H:
            raise ExemplarError("exemplar box covers more than a quarter of the photo")
        out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def _item_rect(lab: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Corners (4x2, relative to the box centre) of the item's oriented rectangle.

    The item pixels are found as in ``_item_color``; their minimum-area
    rectangle follows the item even when the user's box is loose or the item is
    turned. Falls back to the box itself.
    """
    x, y, w, h = box
    patch = lab[y : y + h, x : x + w]
    cx, cy = w / 2.0, h / 2.0
    fallback = np.array([[-cx, -cy], [cx, -cy], [cx, cy], [-cx, cy]], np.float32)
    if patch.shape[0] < 3 or patch.shape[1] < 3:
        return fallback
    border = np.concatenate(
        [patch[0], patch[-1], patch[1:-1, 0], patch[1:-1, -1]], axis=0
    )
    dist = np.linalg.norm(patch - np.median(border, axis=0), axis=2)
    thr = max(12.0, float(np.quantile(dist, 0.5)))
    ys, xs = np.nonzero(dist >= thr)
    if xs.size < 8:
        return fallback
    pts = np.stack([xs, ys], 1).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    corners = cv2.boxPoints(rect)
    return (corners - np.array([cx, cy], np.float32)).astype(np.float32)


@dataclass(frozen=True)
class _Template:
    exemplar: int
    angle: float
    scale: float
    gray: np.ndarray
    grad: np.ndarray
    corners: np.ndarray  # 4x2, relative to the centre, already rotated/scaled


def _templates(
    eq: np.ndarray,
    mag: np.ndarray,
    lab: np.ndarray,
    ex: list[tuple[int, int, int, int]],
    cfg: ExemplarConfig,
) -> list[_Template]:
    out = []
    H, W = eq.shape
    for i, bx in enumerate(ex):
        corners = _item_rect(lab, bx)
        for scale in cfg.scales:
            for angle in range(0, 360, cfg.angle_step):
                g = _rotated_crop(eq, bx, float(angle), scale)
                m = _rotated_crop(mag, bx, float(angle), scale)
                if g.shape[0] >= H or g.shape[1] >= W:
                    continue
                rot = cv2.getRotationMatrix2D((0.0, 0.0), float(angle), scale)
                c = corners @ rot[:, :2].T
                out.append(
                    _Template(i, float(angle), scale, g, m, c.astype(np.float32))
                )
    return out


def _inside(pt: tuple[float, float], poly: np.ndarray, shrink: float) -> bool:
    c = poly.mean(axis=0)
    p = (poly - c) * shrink + c
    return cv2.pointPolygonTest(p.reshape(-1, 1, 2), pt, False) >= 0


def _score_at(
    eq: np.ndarray,
    mag: np.ndarray,
    bx: tuple[int, int, int, int],
    angle: float,
    scale: float,
    x: int,
    y: int,
    margin: int,
) -> tuple[float, int, int]:
    """Best shape score of one template near (x, y). Returns (score, x, y)."""
    g = _rotated_crop(eq, bx, angle, scale)
    m = _rotated_crop(mag, bx, angle, scale)
    th, tw = g.shape
    H, W = eq.shape
    x0, y0 = x - tw // 2 - margin, y - th // 2 - margin
    x1, y1 = x0 + tw + 2 * margin, y0 + th + 2 * margin
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return -1.0, x, y
    maps = [
        cv2.matchTemplate(chan[y0:y1, x0:x1], tpl, cv2.TM_CCOEFF_NORMED)
        for chan, tpl in ((eq, g), (mag, m))
        if float(tpl.std()) > 1e-3
    ]
    if not maps:
        return -1.0, x, y
    sc = np.nan_to_num(np.mean(maps, axis=0), nan=-1.0)
    _, mx, _, loc = cv2.minMaxLoc(sc)
    return float(mx), x0 + loc[0] + tw // 2, y0 + loc[1] + th // 2


def _refine(
    eq: np.ndarray,
    mag: np.ndarray,
    lab: np.ndarray,
    ex: list[tuple[int, int, int, int]],
    t: _Template,
    x: int,
    y: int,
    cfg: ExemplarConfig,
) -> tuple[float, np.ndarray]:
    """Search finer angles and scales around a coarse match.

    The coarse grid can be off by half an ``angle_step``; a true item then
    scores lower than it should, while a partial match (half a bar earring)
    does not improve much. Refining separates the two groups.
    Returns (score, item polygon in the working image).
    """
    bx = ex[t.exemplar]
    half = cfg.angle_step / 2.0
    best = (-1.0, t.angle, t.scale, x, y)
    margin = max(2, int(min(bx[2], bx[3]) * 0.12))
    for da in np.arange(-half, half + 0.1, cfg.refine_angle):
        for ds in (0.94, 1.0, 1.06):
            a, sc = t.angle + float(da), t.scale * ds
            v, nx, ny = _score_at(eq, mag, bx, a, sc, x, y, margin)
            if v > best[0]:
                best = (v, a, sc, nx, ny)
    v, a, sc, nx, ny = best
    rot = cv2.getRotationMatrix2D((0.0, 0.0), a, sc)
    corners = _item_rect(lab, bx) @ rot[:, :2].T
    return v, (corners + np.array([nx, ny], np.float32)).astype(np.float32)


def count_like(
    img_bgr: np.ndarray,
    exemplars: Sequence[Sequence[float]],
    cfg: ExemplarConfig | None = None,
) -> ExemplarCount:
    """Count the items in ``img_bgr`` that look like the ``exemplars``."""
    cfg = cfg or ExemplarConfig()
    if cfg.angle_step <= 0 or 360 % cfg.angle_step:
        raise ExemplarError("angle_step must divide 360")
    ex_full = _validate(exemplars, img_bgr.shape[:2])

    H0, W0 = img_bgr.shape[:2]
    s = min(1.0, cfg.max_side / float(max(H0, W0)))
    # Upscale small photos where the exemplar would be too small to describe.
    short = min(min(b[2], b[3]) for b in ex_full) * s
    if short < cfg.min_exemplar_px:
        s = min(4.0, s * cfg.min_exemplar_px / max(short, 1.0))
    work = (
        img_bgr
        if s == 1.0
        else cv2.resize(
            img_bgr,
            (max(1, round(W0 * s)), max(1, round(H0 * s))),
            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
        )
    )
    H, W = work.shape[:2]
    ex = [
        (
            min(W - 4, round(x * s)),
            min(H - 4, round(y * s)),
            max(4, min(W - round(x * s), round(w * s))),
            max(4, min(H - round(y * s), round(h * s))),
        )
        for x, y, w, h in ex_full
    ]
    eq, mag, lab = _channels(work)
    ex_colors = np.array([_item_color(lab, *b) for b in ex])
    templates = _templates(eq, mag, lab, ex, cfg)
    if not templates:
        raise ExemplarError("the exemplar is too large for this photo")

    best = np.full((H, W), -1.0, np.float32)
    best_idx = np.full((H, W), -1, np.int32)
    for ti, t in enumerate(templates):
        maps = [
            cv2.matchTemplate(chan, tpl, cv2.TM_CCOEFF_NORMED)
            for chan, tpl in ((eq, t.gray), (mag, t.grad))
            if float(tpl.std()) > 1e-3
        ]
        if not maps:
            continue
        score = np.nan_to_num(np.mean(maps, axis=0), nan=-1.0, posinf=-1.0, neginf=-1.0)
        # matchTemplate indexes by the template's top-left corner; move to centre.
        oy, ox = t.gray.shape[0] // 2, t.gray.shape[1] // 2
        region = best[oy : oy + score.shape[0], ox : ox + score.shape[1]]
        ridx = best_idx[oy : oy + score.shape[0], ox : ox + score.shape[1]]
        better = score > region
        region[better] = score[better]
        ridx[better] = ti

    notes: list[str] = []
    # Peaks: local maxima, about a third of the smallest exemplar apart.
    k = max(3, int(min(min(b[2], b[3]) for b in ex) * 0.35) | 1)
    dil = cv2.dilate(best, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ys, xs = np.nonzero((best >= dil) & (best >= cfg.peak_floor) & (best_idx >= 0))
    order = np.argsort(best[ys, xs])[::-1]
    if order.size > cfg.max_candidates:
        order = order[: cfg.max_candidates]
        notes.append(f"candidate list cut to {cfg.max_candidates}")
    ys, xs = ys[order], xs[order]

    ex_polys = [
        _item_rect(lab, b)
        + np.array([b[0] + b[2] / 2.0, b[1] + b[3] / 2.0], np.float32)
        for b in ex
    ]
    # Coarse suppression first, so the refinement runs once per item.
    coarse: list[tuple[int, int, int]] = []  # (x, y, template index)
    coarse_polys: list[np.ndarray] = list(ex_polys)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
        ti = int(best_idx[y, x])
        poly = templates[ti].corners + np.array([x, y], np.float32)
        if any(_inside((float(x), float(y)), p, 0.6) for p in coarse_polys):
            continue
        coarse_polys.append(poly)
        coarse.append((x, y, ti))
        if len(coarse) >= cfg.refine_top:
            break

    # Each candidate: (polygon, final score, shape score, colour penalised).
    raw: list[tuple[np.ndarray, float, float, bool]] = []
    for x, y, ti in coarse:
        shape_score, poly = _refine(eq, mag, lab, ex, templates[ti], x, y, cfg)
        shape_score = max(shape_score, float(best[y, x]))
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        col = _item_color(lab, float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        de = float(np.min(_color_distance(ex_colors, col)))
        factor = 0.5 ** (max(0.0, de - cfg.color_tolerance) / cfg.color_falloff)
        raw.append((poly, shape_score * factor, shape_score, factor < 0.5))

    # Greedy suppression: a candidate whose centre lies on an item already
    # taken (an exemplar or a better candidate) is the same item.
    raw.sort(key=lambda c: -c[1])
    taken: list[np.ndarray] = list(ex_polys)
    cand: list[tuple[np.ndarray, float, float, bool]] = []
    for c in raw:
        centre = tuple(float(v) for v in c[0].mean(axis=0))
        if any(_inside(centre, p, 0.85) for p in taken):
            continue
        taken.append(c[0])
        cand.append(c)

    final_scores = np.array([c[1] for c in cand] + [1.0] * len(ex), np.float64)
    thr, sep = _gap_threshold(final_scores, cfg.thr_floor, cfg.thr_ceil)
    kept_mask = final_scores >= thr
    ambiguous = sep < cfg.min_separation
    if ambiguous:
        notes.append("kept and rejected scores are close: a person should check")

    dets: list[Det] = []
    near: list[int] = []
    rejected_by_color = 0
    for (poly, final, shape_score, color_pen), keep_it in zip(
        cand, kept_mask[: len(cand)], strict=True
    ):
        if not keep_it:
            if color_pen and shape_score >= thr:
                rejected_by_color += 1
            continue
        conf = 0.5 + 0.5 * (final - thr) / max(1e-6, 1.0 - thr)
        if final - thr < 0.06:
            near.append(len(dets))
        x0, y0 = np.maximum(poly.min(axis=0), 0)
        x1, y1 = np.minimum(poly.max(axis=0), [W, H])
        dets.append(
            Det(
                float(x0) / s,
                float(y0) / s,
                float(x1 - x0) / s,
                float(y1 - y0) / s,
                float(np.clip(conf, 0.5, 0.99)),
            )
        )
    for x, y, w, h in ex_full:
        dets.append(Det(x, y, w, h, 1.0))
    if rejected_by_color:
        notes.append(
            f"{rejected_by_color} similar-shaped item(s) of another colour not counted"
        )

    return ExemplarCount(
        dets=tuple(dets),
        count=len(dets),
        threshold=thr,
        separation=sep,
        ambiguous=ambiguous,
        near_threshold=tuple(near),
        exemplars=tuple(ex_full),
        rejected_by_color=rejected_by_color,
        scale=s,
        notes=tuple(notes),
    )
