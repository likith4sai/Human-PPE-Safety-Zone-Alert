from pathlib import Path
import cv2
import csv
import time
import json

ROOT = Path(__file__).resolve().parents[2]

def choose(paths):
    return next((p for p in paths if p.exists()), None)

INPUT = choose([ROOT / "VSCode" / "input_videos", ROOT / "input_videos"])
OUTPUT = choose([ROOT / "VSCode" / "outputs", ROOT / "outputs"])

REPORT_DIR = ROOT / "VSCode" / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

if INPUT is None or OUTPUT is None:
    raise FileNotFoundError("Input or output video directory missing.")

def inspect_video(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        return {"file": path.name, "error": "Could not open video"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = expected_frames / fps if fps > 0 else 0

    decoded = 0
    start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        decoded += 1

    elapsed = time.perf_counter() - start
    cap.release()

    decode_fps = decoded / elapsed if elapsed > 0 else 0

    return {
        "file": path.name,
        "type": "processed" if "safety_output" in path.name else "input",
        "width": width,
        "height": height,
        "source_fps": round(fps, 3),
        "expected_frames": expected_frames,
        "decoded_frames": decoded,
        "duration_seconds": round(duration, 3),
        "decode_time_seconds": round(elapsed, 3),
        "decode_fps": round(decode_fps, 2),
        "file_size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "complete_decode": decoded == expected_frames
    }

videos = []

for path in sorted(INPUT.glob("*.mp4")):
    videos.append(path)

for path in sorted(OUTPUT.glob("*_safety_output_v2.mp4")):
    videos.append(path)

if not videos:
    raise FileNotFoundError("No input or processed MP4 files found.")

results = []

print("\nVIDEO PERFORMANCE AND INTEGRITY BENCHMARK")
print("=" * 75)

for path in videos:
    result = inspect_video(path)
    results.append(result)

    print(f"\n{result['file']}")

    if "error" in result:
        print("ERROR:", result["error"])
        continue

    print(f"Resolution: {result['width']} x {result['height']}")
    print(f"Frames decoded: {result['decoded_frames']}/{result['expected_frames']}")
    print(f"Duration: {result['duration_seconds']} seconds")
    print(f"Decode speed: {result['decode_fps']} FPS")
    print(f"Complete decode: {result['complete_decode']}")

csv_path = REPORT_DIR / "video_performance_benchmark.csv"
json_path = REPORT_DIR / "video_performance_benchmark.json"

fields = sorted({key for row in results for key in row})

with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

json_path.write_text(json.dumps({
    "benchmark_type": "OpenCV video decoding benchmark",
    "not_model_inference_fps": True,
    "results": results
}, indent=2), encoding="utf-8")

print("\n" + "=" * 75)
print("Benchmark completed.")
print(f"CSV: {csv_path}")
print(f"JSON: {json_path}")
print("NOTE: Decode FPS is not YOLO inference FPS or end-to-end processing FPS.")
