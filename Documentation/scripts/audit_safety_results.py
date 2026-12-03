from pathlib import Path
import csv
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

def choose(paths):
    return next((p for p in paths if p.exists()), None)

OUTPUT = choose([ROOT / "VSCode" / "outputs", ROOT / "outputs"])
REPORT_DIR = ROOT / "VSCode" / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

if OUTPUT is None:
    raise FileNotFoundError("Output directory not found.")

csv_files = sorted(OUTPUT.rglob("*.csv"))
csv_files = [p for p in csv_files if "reports" not in p.parts]

if not csv_files:
    raise FileNotFoundError(f"No event CSV files found under {OUTPUT}")

def normalize(value):
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")

def find_column(headers, candidates):
    lookup = {normalize(h): h for h in headers}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None

results = []
total_rows = 0
total_green = 0
total_red = 0
total_unknown = 0
total_green_violations = 0
total_unrecognized = 0

print("\nSAFETY EVENT CONSISTENCY AUDIT")
print("=" * 65)

for csv_path in csv_files:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        rows = list(reader)

    status_col = find_column(headers, [
        "status", "safety_status", "decision", "alert", "label", "final_status"
    ])
    inside_col = find_column(headers, [
        "inside_roi", "in_roi", "roi_violation", "is_inside_roi"
    ])
    helmet_col = find_column(headers, [
        "helmet_verified", "helmet_match", "has_helmet",
        "helmet_detected", "helmet_present"
    ])
    nohelmet_col = find_column(headers, [
        "no_helmet_detected", "no_helmet", "nohelmet_detected"
    ])

    counts = Counter()
    green_violations = []
    unrecognized = []

    for row_number, row in enumerate(rows, start=2):
        total_rows += 1

        status = normalize(row.get(status_col, "")) if status_col else ""
        counts[status or "missing_status"] += 1

        if status.startswith("green"):
            total_green += 1
            reasons = []

            if inside_col:
                value = normalize(row.get(inside_col, ""))
                if value in ("true", "1", "yes", "inside", "in"):
                    reasons.append("GREEN_INSIDE_ROI")

            if helmet_col:
                value = normalize(row.get(helmet_col, ""))
                if value in ("false", "0", "no", "unverified", "none", "unknown"):
                    reasons.append("GREEN_WITHOUT_HELMET_VERIFICATION")

            if nohelmet_col:
                value = normalize(row.get(nohelmet_col, ""))
                if value in ("true", "1", "yes"):
                    reasons.append("GREEN_WITH_NO_HELMET_DETECTION")

            # These status names encode the intended safety decision.
            if "roi" in status or "unverified" in status or "no_helmet" in status:
                reasons.append("GREEN_STATUS_CONFLICT")

            if reasons:
                green_violations.append({
                    "row": row_number,
                    "status": status,
                    "reasons": sorted(set(reasons))
                })

        elif status.startswith("red"):
            total_red += 1
        else:
            total_unknown += 1
            unrecognized.append({"row": row_number, "status": status})

    total_green_violations += len(green_violations)
    total_unrecognized += len(unrecognized)

    result = {
        "file": str(csv_path.relative_to(ROOT)),
        "rows": len(rows),
        "status_column": status_col,
        "available_columns": headers,
        "status_counts": dict(counts),
        "green_violations": green_violations,
        "unrecognized_statuses": unrecognized,
        "checks": {
            "green_status_conflicts": len(green_violations),
            "unrecognized_or_missing_statuses": len(unrecognized)
        }
    }
    results.append(result)

    print(f"\nFile: {csv_path.name}")
    print(f"Rows: {len(rows)}")
    print(f"Status column: {status_col or 'NOT FOUND'}")
    print(f"Status counts: {dict(counts)}")
    print(f"Potential green conflicts: {len(green_violations)}")
    print(f"Unrecognized/missing statuses: {len(unrecognized)}")

    if not status_col:
        print("WARNING: No recognized status column. Inspect the CSV schema.")

summary = {
    "audit_type": "Automated event-log consistency audit",
    "not_ground_truth_accuracy": True,
    "csv_files_checked": len(results),
    "total_event_rows": total_rows,
    "green_rows": total_green,
    "red_rows": total_red,
    "unknown_rows": total_unknown,
    "potential_green_conflicts": total_green_violations,
    "unrecognized_or_missing_statuses": total_unrecognized,
    "files": results
}

destination = REPORT_DIR / "safety_audit_report.json"
destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\n" + "=" * 65)
print(f"CSV files checked: {len(results)}")
print(f"Event rows: {total_rows}")
print(f"Potential green conflicts: {total_green_violations}")
print(f"Unknown/missing statuses: {total_unrecognized}")
print(f"Saved: {destination}")

print("\nNOTE: This checks event-log consistency, not detection accuracy.")
