from pathlib import Path
import cv2
import math
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (ROOT / "VSCode" / "input_videos") if (ROOT / "VSCode" / "input_videos" / "d1.mp4").exists() else (ROOT / "input_videos")
OUTPUT_DIR = (ROOT / "VSCode" / "outputs") if (ROOT / "VSCode" / "outputs" / "d1_safety_output_v2.mp4").exists() else (ROOT / "outputs")

EVIDENCE_DIR = ROOT / "Documentation" / "assets" / "result_frames"
CONTACT_DIR = ROOT / "Documentation" / "assets" / "contact_sheets"

# Six representative positions throughout each video.
SAMPLE_POSITIONS = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]

THUMBNAIL_WIDTH = 480
THUMBNAIL_HEIGHT = 270
SHEET_COLUMNS = 2


def get_font(size=18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frame_count / fps if fps > 0 else 0
    cap.release()

    return {
        "fps": fps,
        "frames": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }


def extract_frame(video_path, timestamp, destination):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"WARNING: Cannot open {video_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or frame_count <= 0:
        cap.release()
        return False

    frame_number = min(int(timestamp * fps), frame_count - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()
    cap.release()

    if not success:
        print(f"WARNING: Could not read frame at {timestamp:.2f}s from {video_path.name}")
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(
        str(destination),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )
    return success


def make_contact_sheet(image_paths, destination, title):
    valid_images = []

    for path in image_paths:
        if path.exists():
            try:
                image = Image.open(path).convert("RGB")
                image.thumbnail((THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT))
                valid_images.append((path, image.copy()))
            except Exception as error:
                print(f"WARNING: Could not load {path}: {error}")

    if not valid_images:
        print(f"No images available for contact sheet: {title}")
        return False

    cell_width = THUMBNAIL_WIDTH + 30
    cell_height = THUMBNAIL_HEIGHT + 65
    rows = math.ceil(len(valid_images) / SHEET_COLUMNS)

    sheet = Image.new(
        "RGB",
        (SHEET_COLUMNS * cell_width + 30, rows * cell_height + 100),
        "white"
    )
    draw = ImageDraw.Draw(sheet)
    font = get_font(18)
    small_font = get_font(14)

    draw.text((20, 20), title, fill="black", font=get_font(25))

    for index, (path, image) in enumerate(valid_images):
        column = index % SHEET_COLUMNS
        row = index // SHEET_COLUMNS

        x = 15 + column * cell_width
        y = 75 + row * cell_height

        image_x = x + (THUMBNAIL_WIDTH - image.width) // 2
        image_y = y

        sheet.paste(image, (image_x, image_y))
        draw.rectangle(
            [x, y, x + THUMBNAIL_WIDTH, y + THUMBNAIL_HEIGHT],
            outline="black",
            width=2
        )

        draw.text(
            (x, y + THUMBNAIL_HEIGHT + 8),
            path.name,
            fill="black",
            font=small_font
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, quality=95)
    print(f"Created contact sheet: {destination.relative_to(ROOT)}")
    return True


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory missing: {INPUT_DIR}")

    if not OUTPUT_DIR.exists():
        raise FileNotFoundError(f"Output directory missing: {OUTPUT_DIR}")

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    CONTACT_DIR.mkdir(parents=True, exist_ok=True)

    input_images_all = []
    output_images_all = []
    paired_sheets = []
    report_lines = [
        "# Video Frame Evidence Index",
        "",
        "Representative frames extracted from the original input videos and processed safety outputs.",
        "",
        "Frames are sampled at matching normalized positions throughout each video.",
        "",
        "## Contact Sheets",
        ""
    ]

    videos = sorted(INPUT_DIR.glob("*.mp4"))

    if not videos:
        raise FileNotFoundError(f"No MP4 files found in {INPUT_DIR}")

    for input_video in videos:
        stem = input_video.stem
        output_video = OUTPUT_DIR / f"{stem}_safety_output_v2.mp4"

        if not output_video.exists():
            print(f"WARNING: Processed video missing for {stem}; skipping its comparison.")
            continue

        input_info = video_info(input_video)
        output_info = video_info(output_video)

        print(f"\nProcessing {stem}")
        print(f"  Input:  {input_info['frames']} frames, {input_info['duration']:.1f}s")
        print(f"  Output: {output_info['frames']} frames, {output_info['duration']:.1f}s")

        input_folder = EVIDENCE_DIR / "input" / stem
        output_folder = EVIDENCE_DIR / "processed" / stem
        comparison_folder = EVIDENCE_DIR / "comparisons" / stem

        input_frames = []
        output_frames = []
        comparison_frames = []

        # Use the same percentage positions in each video.
        for sample_index, position in enumerate(SAMPLE_POSITIONS, start=1):
            input_time = position * input_info["duration"]
            output_time = position * output_info["duration"]

            timestamp_label = f"{int(position * 100):02d}pct"

            input_frame = input_folder / f"{stem}_input_{timestamp_label}_{input_time:.1f}s.jpg"
            output_frame = output_folder / f"{stem}_output_{timestamp_label}_{output_time:.1f}s.jpg"

            if extract_frame(input_video, input_time, input_frame):
                input_frames.append(input_frame)
                input_images_all.append(input_frame)

            if extract_frame(output_video, output_time, output_frame):
                output_frames.append(output_frame)
                output_images_all.append(output_frame)

            # Create a side-by-side comparison at each sampled position.
            if input_frame.exists() and output_frame.exists():
                try:
                    left = Image.open(input_frame).convert("RGB")
                    right = Image.open(output_frame).convert("RGB")

                    left.thumbnail((THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT))
                    right.thumbnail((THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT))

                    pair = Image.new(
                        "RGB",
                        (THUMBNAIL_WIDTH * 2 + 30, THUMBNAIL_HEIGHT + 75),
                        "white"
                    )
                    draw = ImageDraw.Draw(pair)

                    pair.paste(left, (0, 45))
                    pair.paste(right, (THUMBNAIL_WIDTH + 30, 45))

                    draw.text((5, 10), f"Original - {stem} - {timestamp_label}", fill="black")
                    draw.text((THUMBNAIL_WIDTH + 35, 10), f"Processed - {stem} - {timestamp_label}", fill="black")

                    comparison_path = comparison_folder / f"{stem}_comparison_{timestamp_label}.jpg"
                    comparison_path.parent.mkdir(parents=True, exist_ok=True)
                    pair.save(comparison_path, quality=95)
                    comparison_frames.append(comparison_path)
                except Exception as error:
                    print(f"WARNING: Comparison failed: {error}")

        # Individual contact sheets per video.
        input_sheet = CONTACT_DIR / f"{stem}_input_contact_sheet.jpg"
        output_sheet = CONTACT_DIR / f"{stem}_processed_contact_sheet.jpg"
        comparison_sheet = CONTACT_DIR / f"{stem}_comparison_contact_sheet.jpg"

        make_contact_sheet(input_frames, input_sheet, f"{stem} - Original Input Frames")
        make_contact_sheet(output_frames, output_sheet, f"{stem} - Processed Safety Frames")
        make_contact_sheet(comparison_frames, comparison_sheet, f"{stem} - Input vs Processed Comparisons")

        report_lines.extend([
            f"### {stem}",
            "",
            f"- Original video: `VSCode/input_videos/{input_video.name}`",
            f"- Processed video: `VSCode/outputs/{output_video.name}`",
            f"- Original frames: `Documentation/assets/result_frames/input/{stem}/`",
            f"- Processed frames: `Documentation/assets/result_frames/processed/{stem}/`",
            f"- Comparison frames: `Documentation/assets/result_frames/comparisons/{stem}/`",
            f"- Input contact sheet: `Documentation/assets/contact_sheets/{input_sheet.name}`",
            f"- Processed contact sheet: `Documentation/assets/contact_sheets/{output_sheet.name}`",
            f"- Comparison contact sheet: `Documentation/assets/contact_sheets/{comparison_sheet.name}`",
            f"- Input duration: {input_info['duration']:.2f}s; output duration: {output_info['duration']:.2f}s",
            ""
        ])

        paired_sheets.append(comparison_sheet)

    # Overall contact sheets across all four videos.
    make_contact_sheet(
        input_images_all,
        CONTACT_DIR / "ALL_INPUT_VIDEOS_contact_sheet.jpg",
        "All Original Input Video Frames"
    )

    make_contact_sheet(
        output_images_all,
        CONTACT_DIR / "ALL_PROCESSED_VIDEOS_contact_sheet.jpg",
        "All Processed Safety Output Frames"
    )

    report_lines.extend([
        "## Overall Contact Sheets",
        "",
        "- `Documentation/assets/contact_sheets/ALL_INPUT_VIDEOS_contact_sheet.jpg`",
        "- `Documentation/assets/contact_sheets/ALL_PROCESSED_VIDEOS_contact_sheet.jpg`",
        "",
        "## Sampling Method",
        "",
        "Six frames per video were sampled at 10%, 25%, 40%, 55%, 70% and 85% of the video duration.",
        "Original and processed videos were sampled independently at the same normalized positions.",
        "These are representative visual samples, not an exhaustive review or ground-truth accuracy evaluation.",
        ""
    ])

    index_path = ROOT / "Documentation" / "FRAME_EVIDENCE_INDEX.md"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n========================================")
    print("FRAME EXTRACTION COMPLETED")
    print("========================================")
    print(f"Evidence frames: {EVIDENCE_DIR}")
    print(f"Contact sheets:  {CONTACT_DIR}")
    print(f"Evidence index:  {index_path}")
    print("\nReview the contact sheets before selecting final report images.")


if __name__ == "__main__":
    main()


