# Count by example (training-free, OpenCV 5)

`POST /api/v1/count-like` and the agent tool `exemplar_count` count every item on a
tray that looks like one the user tapped. They need **no trained weights and no
labelled photos**, so they work today, while blocker B-001 (no real tray photos, so
no YOLOX model) still stands. The YOLOX path stays the product path for counting
everything on a tray; this answers the other everyday question: *"how many of this
SKU are here?"*

## How it works (`backend/app/cv/exemplar_count.py`)

1. **Templates.** Each exemplar box is cut out at 12 angles (30° steps) and 5 scales
   (0.85–1.16), on two channels: CLAHE grey and Sobel gradient magnitude. The item's
   own outline is found inside the box (pixels that differ from the box border,
   `cv2.minAreaRect`), so detections are oriented rectangles, not loose boxes.
2. **Shape score.** `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) on both channels, the
   best over all templates kept per pixel.
3. **Peaks.** Local maxima (`cv2.dilate`), then duplicate suppression by
   *centre-inside-oriented-rectangle* rather than box IoU, which merges the partial
   matches that long, rotated items (bars, pendants) produce.
4. **Refinement.** Each surviving candidate is re-scored at ±15° in 5° steps and
   ×0.94/1.0/1.06 scale.
5. **Same SKU, by colour.** The item's colour is the median Lab of its own pixels (so a
   ring's hole, which shows the tray, does not count), compared with lightness
   weighted 0.35 so lighting gradients and glare matter less than hue. Candidates
   further than the tolerance are penalised; a gold pendant does not count silver
   pendants of the same shape. The response says how many were left out.
6. **Threshold without tuning.** The cut-off is the widest gap in the sorted scores
   (inside `[0.45, 0.85]`). When that gap is narrow (< 0.12) the result is flagged
   `ambiguous` and items within 0.06 of it are listed as `near_threshold`, so the
   agent's policy can send it to a human, as for any weak count.

Exemplars are always counted (confidence 1.0); found items carry 0.5–0.99.

## API

```bash
curl -F image=@tray.jpg \
     -F 'exemplars=[[412, 230, 58, 61]]' \
     -F tray_id=TRAY-A1 \
     http://localhost/api/v1/count-like
```

`exemplars` is a JSON list of 1–5 boxes, `[x, y, w, h]` or `{"x":…,"y":…,"w":…,"h":…}`,
in pixels of the uploaded image. Bad boxes (outside the photo, under 6 px, over a
quarter of the photo) return 422 `INVALID_EXEMPLAR`. Nothing is stored; the call is
audited as `COUNT_LIKE`.

## Measured so far: synthetic only

`backend/tests/fixtures/sku_tray.py` draws trays with four SKUs (gold pendant ×9,
silver pendant ×6, gold ring ×8, rose bar ×5) at random rotations, with a lighting
gradient, noise, JPEG artefacts and optional glare. Counting each SKU from its first
item, over seeds 0–5 with and without glare (48 counts):

| | Result |
|---|---|
| Exact count | 43 / 48 |
| Total absolute error | 5 items (all off by one, all on seeds 2–5) |
| Time per count, 900×1200 photo | 2.4–3.3 s on one sandbox CPU |

These are **test fixtures, not evidence about real trays**. Real photos (B-001) are
needed before any accuracy claim; until then the counts go through the same human
approval gate as every other count.

## Not done yet

- A tap-to-select UI on the scan page (the API and tool are ready for it).
- The planner does not call `exemplar_count` on its own; it is user-driven, so
  `TOOL_NAMES` is unchanged.
- Speed: the 12×5 template sweep is the cost. Running angles in parallel threads or
  pruning by a coarse pass at half resolution are the next steps if 3 s is too slow.
