from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def choose(paths):
    return next((p for p in paths if p.exists()), None)

INPUT = choose([ROOT / "VSCode" / "input_videos", ROOT / "input_videos"])
CONFIG = choose([
    ROOT / "VSCode" / "config" / "roi_config_normalized.json",
    ROOT / "config" / "roi_config_normalized.json"
])
DEST = ROOT / "Documentation" / "assets" / "roi_previews"
DEST.mkdir(parents=True, exist_ok=True)

if INPUT is None or CONFIG is None:
    raise FileNotFoundError("Input videos or ROI configuration not found.")

config = json.loads(CONFIG.read_text(encoding="utf-8-sig"))

def find_polygon(obj, stem):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() == stem.lower():
                result = find_polygon(value, stem)
                if result is not None:
                    return result
        for value in obj.values():
            result = find_polygon(value, stem)
            if result is not None:
                return result
    elif isinstance(obj, list):
        if len(obj) >= 3 and all(
            isinstance(p, (list, tuple)) and len(p) >= 2
            and all(isinstance(v, (int, float)) for v in p[:2])
            for p in obj
        ):
            return obj
        for value in obj:
            result = find_polygon(value, stem)
            if result is not None:
                return result
    return None

print("\nROI VALIDATION")
print("=" * 48)

for stem in ["d1", "d2", "d3", "d4"]:
    video = INPUT / f"{stem}.mp4"
    if not video.exists():
        print(f"[FAIL] {stem}: input video missing")
        continue

    polygon = find_polygon(config, stem)
    if polygon is None:
        print(f"[FAIL] {stem}: ROI polygon not found in configuration")
        continue

    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
        print(f"[FAIL] {stem}: invalid polygon shape")
        continue

    if not np.isfinite(points[:, :2]).all():
        print(f"[FAIL] {stem}: polygon contains non-finite values")
        continue

    if np.any(points[:, :2] < 0) or np.any(points[:, :2] > 1):
        print(f"[FAIL] {stem}: normalized coordinates must be in [0,1]")
        continue

    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()

    if not ok:
        print(f"[FAIL] {stem}: cannot read first frame")
        continue

    height, width = frame.shape[:2]
    pixel_points = np.column_stack((
        points[:, 0] * width,
        points[:, 1] * height
    )).astype(np.int32)

    overlay = frame.copy()
    cv2.fillPoly(overlay, [pixel_points], (0, 165, 255))
    preview = cv2.addWeighted(frame, 0.72, overlay, 0.28, 0)
    cv2.polylines(preview, [pixel_points], True, (0, 0, 255), 3)

    for i, point in enumerate(pixel_points):
        cv2.circle(preview, tuple(point), 6, (255, 255, 0), -1)
        cv2.putText(preview, str(i + 1), tuple(point + [5, -7]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    destination = DEST / f"{stem}_roi_preview.jpg"
    cv2.imwrite(str(destination), preview)

    print(f"[PASS] {stem}: {len(points)} polygon points, {width}x{height}")
    print(f"       Saved: {destination.relative_to(ROOT)}")

print("=" * 48)
print("ROI preview generation finished.")
