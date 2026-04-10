from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

APO_IMG_DIR = RAW / "apo_imgs_v1" / "apo_images_new_model_v1"
APO_MASK_DIR = RAW / "apo_masks_v1" / "apo_masks_new_model_v1"
FASC_IMG_DIR = RAW / "fasc_imgs_v1" / "fasc_images_new_model_v1"
FASC_MASK_DIR = RAW / "fasc_masks_v1" / "fasc_masks_new_model_v1"
TEST_DIR = RAW / "test_images_v2" / "test_set_v2"

MT_MM_PER_PIXEL = 0.08
FL_MM_PER_PIXEL = 0.10


def fit_line(points: np.ndarray) -> tuple[float, float]:
    x = points[:, 0].astype(np.float32)
    y = points[:, 1].astype(np.float32)
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def line_angle_deg(slope: float) -> float:
    return float(abs(np.degrees(np.arctan(slope))))


def extract_apo_labels(mask_path: Path) -> tuple[float, float] | None:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype("uint8"), 8)
    components = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 50:
            continue
        ys, xs = np.where(labels == idx)
        points = np.column_stack([xs, ys])
        slope, intercept = fit_line(points)
        components.append((points[:, 1].mean(), slope, intercept, points))

    if len(components) < 2:
        return None

    components.sort(key=lambda item: item[0])
    upper = components[0]
    lower = components[-1]

    x0 = max(upper[3][:, 0].min(), lower[3][:, 0].min())
    x1 = min(upper[3][:, 0].max(), lower[3][:, 0].max())
    xs = np.arange(x0, x1 + 1, dtype=np.float32)
    upper_y = upper[1] * xs + upper[2]
    lower_y = lower[1] * xs + lower[2]

    thickness_px = float(np.mean(lower_y - upper_y))
    mt_mm = thickness_px * MT_MM_PER_PIXEL
    lower_angle_deg = line_angle_deg(lower[1])
    return mt_mm, lower_angle_deg


def detect_aponeuroses_from_image(image_path: Path) -> tuple[tuple[float, float], tuple[float, float]] | None:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=max(120, image.shape[1] // 6),
        maxLineGap=20,
    )
    if lines is None:
        return None

    candidates = []
    for raw in lines[:, 0, :]:
        x1, y1, x2, y2 = map(int, raw)
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        angle = line_angle_deg(slope)
        length = math.hypot(x2 - x1, y2 - y1)
        if angle > 20:
            continue
        intercept = y1 - slope * x1
        center_y = (y1 + y2) / 2.0
        candidates.append((center_y, length, slope, intercept))

    if len(candidates) < 2:
        return None

    candidates.sort(key=lambda item: (item[0], -item[1]))
    upper = candidates[0]
    lower = candidates[-1]
    return (upper[2], upper[3]), (lower[2], lower[3])


def extract_fasc_labels(image_path: Path, mask_path: Path) -> tuple[float, float] | None:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(mask > 0)
    if len(xs) < 10:
        return None

    points = np.column_stack([xs, ys])
    fasc_slope, fasc_intercept = fit_line(points)
    fasc_angle = line_angle_deg(fasc_slope)

    direction = np.array([1.0, fasc_slope], dtype=np.float32)
    direction /= np.linalg.norm(direction)
    projections = points @ direction
    visible_span_px = float(projections.max() - projections.min())

    apo_lines = detect_aponeuroses_from_image(image_path)
    if apo_lines is None:
        pa_deg = min(30.0, fasc_angle * 2.5)
        fl_mm = visible_span_px * FL_MM_PER_PIXEL
        return pa_deg, fl_mm

    (_, _), (lower_slope, lower_intercept) = apo_lines
    pa_deg = abs(line_angle_deg(fasc_slope) - line_angle_deg(lower_slope))
    if pa_deg < 1.0:
        pa_deg = fasc_angle * 2.5

    upper_line, lower_line = apo_lines
    upper_slope, upper_intercept = upper_line
    lower_slope, lower_intercept = lower_line

    def intersect(line_slope: float, line_intercept: float) -> np.ndarray | None:
        denom = fasc_slope - line_slope
        if abs(denom) < 1e-6:
            return None
        x = (line_intercept - fasc_intercept) / denom
        y = fasc_slope * x + fasc_intercept
        return np.array([x, y], dtype=np.float32)

    upper_point = intersect(upper_slope, upper_intercept)
    lower_point = intersect(lower_slope, lower_intercept)
    if upper_point is not None and lower_point is not None:
        full_length_px = float(np.linalg.norm(lower_point - upper_point))
    else:
        full_length_px = visible_span_px

    if full_length_px <= 0 or full_length_px > max(2000.0, visible_span_px * 2.5):
        full_length_px = visible_span_px

    fl_mm = full_length_px * FL_MM_PER_PIXEL
    return pa_deg, fl_mm


def relative_posix(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def build_mt_dataframe() -> pd.DataFrame:
    rows = []
    for image_path in sorted(APO_IMG_DIR.glob("image_*.tif")):
        mask_path = APO_MASK_DIR / image_path.name
        if not mask_path.exists():
            continue
        result = extract_apo_labels(mask_path)
        if result is None:
            continue
        mt_mm, apo_angle_deg = result
        rows.append(
            {
                "image_id": image_path.name,
                "image_path": relative_posix(image_path),
                "mt_mm": round(mt_mm, 4),
                "apo_angle_deg": round(apo_angle_deg, 4),
            }
        )
    return pd.DataFrame(rows)


def build_pa_fl_dataframe() -> pd.DataFrame:
    rows = []
    for image_path in sorted(FASC_IMG_DIR.glob("image_*.tif")):
        mask_path = FASC_MASK_DIR / image_path.name
        if not mask_path.exists():
            continue
        result = extract_fasc_labels(image_path, mask_path)
        if result is None:
            continue
        pa_deg, fl_mm = result
        rows.append(
            {
                "image_id": image_path.name,
                "image_path": relative_posix(image_path),
                "pa_deg": round(pa_deg, 4),
                "fl_mm": round(fl_mm, 4),
            }
        )
    return pd.DataFrame(rows)


def build_test_dataframe() -> pd.DataFrame:
    rows = []
    for image_path in sorted(TEST_DIR.glob("*")):
        if image_path.suffix.lower() not in {".tif", ".png", ".jpg", ".jpeg"}:
            continue
        rows.append(
            {
                "image_id": image_path.name,
                "image_path": relative_posix(image_path),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    mt_df = build_mt_dataframe()
    pa_fl_df = build_pa_fl_dataframe()
    test_df = build_test_dataframe()

    mt_df.to_csv(PROCESSED / "train_mt.csv", index=False)
    pa_fl_df.to_csv(PROCESSED / "train_pa_fl.csv", index=False)
    test_df.to_csv(PROCESSED / "test.csv", index=False)

    print("Saved", PROCESSED / "train_mt.csv", mt_df.shape)
    print("Saved", PROCESSED / "train_pa_fl.csv", pa_fl_df.shape)
    print("Saved", PROCESSED / "test.csv", test_df.shape)


if __name__ == "__main__":
    main()
