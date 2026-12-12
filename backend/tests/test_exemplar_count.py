"""Exemplar ("tap one, count all like it") counting on synthetic multi-SKU trays.

The trays come from ``tests/fixtures/sku_tray.py``: rings, pendants and bars in
gold, silver and rose, rotated at random, with a lighting gradient, noise and
JPEG artefacts. They are test fixtures only, not a measure of accuracy on
real photos.
"""

import json
import math

import cv2
import numpy as np
import pytest

from app.agent.tools import TOOL_NAMES, ExemplarResult, exemplar_count
from app.cv.exemplar_count import (
    ExemplarConfig,
    ExemplarError,
    _gap_threshold,
    count_like,
)
from tests.fixtures.sku_tray import GOLD, SILVER, STANDARD, make_sku_tray


@pytest.fixture(scope="module")
def tray():
    return make_sku_tray(STANDARD, seed=0)


def _centre_in(det, box) -> bool:
    cx, cy = det.x + det.w / 2, det.y + det.h / 2
    x, y, w, h = box
    return x <= cx <= x + w and y <= cy <= y + h


@pytest.mark.parametrize("sku", list(STANDARD))
def test_counts_each_sku_from_one_exemplar(tray, sku):
    res = count_like(tray.image, [tray.boxes[sku][0]])
    assert res.count == tray.count(sku)
    assert not res.ambiguous
    # every counted box sits on a real item of that SKU
    for d in res.dets:
        assert any(_centre_in(d, b) for b in tray.boxes[sku])


def test_same_shape_other_colour_is_left_out(tray):
    res = count_like(tray.image, [tray.boxes["gold_pendant"][0]])
    assert res.rejected_by_color > 0
    for d in res.dets:
        assert not any(_centre_in(d, b) for b in tray.boxes["silver_pendant"])
    assert any("another colour" in n for n in res.notes)


def test_several_exemplars_are_counted_once(tray):
    boxes = tray.boxes["gold_ring"][:2]
    res = count_like(tray.image, boxes)
    assert res.count == tray.count("gold_ring")
    assert sum(d.conf == 1.0 for d in res.dets) == 2


def test_glare_and_other_seed_stay_close():
    t = make_sku_tray(STANDARD, seed=1, glare=True)
    for sku in ("gold_pendant", "rose_bar"):
        res = count_like(t.image, [t.boxes[sku][0]])
        assert abs(res.count - t.count(sku)) <= 1


def test_lone_item_counts_one():
    t = make_sku_tray({"ring": ("ring", GOLD, 1), "bar": ("bar", SILVER, 3)}, seed=4)
    res = count_like(t.image, [t.boxes["ring"][0]])
    assert res.count == 1


def test_tiny_exemplar_upscales_working_image():
    t = make_sku_tray(
        {"ring": ("ring", GOLD, 6)}, seed=2, size=(500, 700), item_size=24
    )
    res = count_like(t.image, [t.boxes["ring"][0]], ExemplarConfig(max_side=256))
    assert res.scale > 256 / 700
    assert abs(res.count - 6) <= 1


@pytest.mark.parametrize(
    "boxes",
    [
        [],
        [(10, 10, 20)],
        [(10, 10, float("nan"), 20)],
        [(-50, -50, 20, 20)],
        [(5000, 10, 20, 20)],
        [(0, 0, 1100, 800)],
        [(10, 10, 2, 2)],
    ],
)
def test_bad_exemplars_raise(tray, boxes):
    with pytest.raises(ExemplarError):
        count_like(tray.image, boxes)


def test_gap_threshold_picks_widest_gap():
    scores = np.array([1.0, 0.97, 0.95, 0.94, 0.62, 0.58, 0.40, 0.38])
    thr, gap = _gap_threshold(scores, 0.45, 0.85)
    assert 0.62 < thr < 0.94
    assert gap == pytest.approx(0.32)
    # nothing above the floor apart from the top score
    thr, gap = _gap_threshold(np.array([1.0, 0.2, 0.1]), 0.45, 0.85)
    assert 0.2 < thr <= 0.85


def test_agent_tool_outputs_and_evidence(tray):
    res = exemplar_count(tray.image, [tray.boxes["rose_bar"][0]])
    assert isinstance(res, ExemplarResult)
    out = res.outputs()
    assert out["count"] == res.count == tray.count("rose_bar")
    assert len(out["boxes"]) == out["count"]
    assert res.evidence is not None and res.evidence.ndim == 3
    assert res.evidence.shape[0] > tray.image.shape[0] * min(
        1.0, 1280 / max(tray.image.shape[:2])
    )
    # the planner's tool set is unchanged: exemplar counting is user-driven
    assert "exemplar_count" not in TOOL_NAMES
    json.dumps(out)


def test_result_is_rotation_invariant(tray):
    rot = cv2.rotate(tray.image, cv2.ROTATE_90_CLOCKWISE)
    h = tray.image.shape[0]
    x, y, w, bh = tray.boxes["gold_ring"][0]
    box = (h - (y + bh), x, bh, w)
    res = count_like(rot, [box])
    assert res.count == tray.count("gold_ring")
    assert not math.isnan(res.threshold)


# ---------------------------------------------------------------- API


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def small_tray():
    plan = {"g": ("ring", GOLD, 5), "s": ("pendant", SILVER, 4)}
    return make_sku_tray(plan, seed=3, size=(600, 800))


@pytest.mark.asyncio
async def test_api_count_like(client, small_tray):
    files = {"image": ("tray.png", _png(small_tray.image), "image/png")}
    data = {
        "exemplars": json.dumps([list(small_tray.boxes["g"][0])]),
        "tray_id": "T9",
    }
    res = await client.post("/api/v1/count-like", files=files, data=data)
    assert res.status_code == 200, res.text
    body = res.json()["data"]
    assert body["count"] == 5
    assert body["tray_id"] == "T9"
    assert len(body["boxes"]) == 5


@pytest.mark.asyncio
async def test_api_accepts_box_objects(client, small_tray):
    x, y, w, h = small_tray.boxes["s"][0]
    files = {"image": ("tray.png", _png(small_tray.image), "image/png")}
    data = {"exemplars": json.dumps([{"x": x, "y": y, "w": w, "h": h}])}
    res = await client.post("/api/v1/count-like", files=files, data=data)
    assert res.status_code == 200, res.text
    assert res.json()["data"]["count"] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exemplars",
    [
        "not json",
        "[]",
        json.dumps([[1, 2, 3]]),
        json.dumps([[True, 1, 2, 3]]),
        json.dumps([[0, 0, 5, 5]] * 6),
        json.dumps([[5000, 5000, 20, 20]]),
    ],
)
async def test_api_rejects_bad_exemplars(client, small_tray, exemplars):
    files = {"image": ("tray.png", _png(small_tray.image), "image/png")}
    res = await client.post(
        "/api/v1/count-like", files=files, data={"exemplars": exemplars}
    )
    assert res.status_code == 422
    assert "INVALID_EXEMPLAR" in res.text


@pytest.mark.asyncio
async def test_api_rejects_bad_file(client):
    files = {"image": ("tray.txt", b"hello", "text/plain")}
    res = await client.post(
        "/api/v1/count-like", files=files, data={"exemplars": "[[1,1,20,20]]"}
    )
    assert res.status_code == 400
