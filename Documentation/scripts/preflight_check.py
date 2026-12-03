from pathlib import Path
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[2]

def first_existing(paths):
    return next((p for p in paths if p.exists()), None)

APP = first_existing([ROOT / "VSCode" / "run.py", ROOT / "run.py"])
INPUT = first_existing([ROOT / "VSCode" / "input_videos", ROOT / "input_videos"])
OUTPUT = first_existing([ROOT / "VSCode" / "outputs", ROOT / "outputs"])
CONFIG = first_existing([
    ROOT / "VSCode" / "config" / "roi_config_normalized.json",
    ROOT / "config" / "roi_config_normalized.json"
])
MODELS = first_existing([ROOT / "VSCode" / "models", ROOT / "models"])

print("\nHUMAN & PPE SAFETY ALERT - PREFLIGHT CHECK")
print("=" * 52)

checks = []

def report(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" - {detail}" if detail else ""))
    checks.append(condition)

report("Application entry point", APP is not None, str(APP) if APP else "run.py not found")
report("Input video directory", INPUT is not None, str(INPUT) if INPUT else "Not found")
report("Output directory", OUTPUT is not None, str(OUTPUT) if OUTPUT else "Not found")
report("ROI configuration", CONFIG is not None, str(CONFIG) if CONFIG else "Not found")
report("Model directory", MODELS is not None, str(MODELS) if MODELS else "Not found")

if INPUT:
    for name in ["d1.mp4", "d2.mp4", "d3.mp4", "d4.mp4"]:
        report(f"Input video {name}", (INPUT / name).is_file())

if MODELS:
    checkpoints = list(MODELS.rglob("*.pt"))
    report("Model checkpoint available", bool(checkpoints),
           ", ".join(p.name for p in checkpoints) if checkpoints else "No .pt checkpoint found")

if CONFIG:
    try:
        data = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
        report("ROI JSON readable", isinstance(data, dict), "JSON parsed")
    except Exception as exc:
        report("ROI JSON readable", False, str(exc))

for package in ["cv2", "numpy", "ultralytics", "PIL"]:
    report(f"Python package: {package}",
           importlib.util.find_spec(package) is not None)

print("=" * 52)
print(f"RESULT: {sum(checks)}/{len(checks)} checks passed")

if all(checks):
    print("Preflight completed successfully.")
else:
    print("Resolve the failed checks before running the application.")
    sys.exit(1)
