from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import dlib
import numpy as np
from imutils import face_utils


@dataclass
class FaceTrackResult:
    landmarks: np.ndarray
    box_pts: np.ndarray
    tilt_deg: float
    roi_rgb_mean: Tuple[float, float, float]


def check_lighting_quality(
    frame_bgr: np.ndarray,
    min_luminance: float = 80.0,
    max_luminance: float = 220.0,
    min_blue_level: float = 20.0,
    min_blue_to_red_ratio: float = 0.18,
) -> Tuple[bool, float]:
    """Validate luminance Y in [min_luminance, max_luminance] and full-spectrum Blue channel adequacy."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    mean_luminance = float(np.mean(ycrcb[:, :, 0]))

    mean_blue = float(np.mean(frame_bgr[:, :, 0]))
    mean_red = float(np.mean(frame_bgr[:, :, 2]))
    blue_spectrum_ok = (mean_blue >= min_blue_level) and (
        (mean_blue / (mean_red + 1e-8)) >= min_blue_to_red_ratio
    )
    luminance_ok = min_luminance <= mean_luminance <= max_luminance
    return (luminance_ok and blue_spectrum_ok), mean_luminance


def build_skin_roi_mask(image_hw: Tuple[int, int], shape: np.ndarray) -> np.ndarray:
    """Build polygon mask covering clean skin on forehead and both cheeks (excluding eyes, brows, mouth)."""
    h, w = int(image_hw[0]), int(image_hw[1])
    mask = np.zeros((h, w), dtype=np.uint8)

    left_cheek = np.array([shape[2], shape[3], shape[4], shape[31], shape[41]], dtype=np.int32)
    right_cheek = np.array([shape[12], shape[13], shape[14], shape[35], shape[46]], dtype=np.int32)

    p19 = shape[19].astype(np.float64)
    p24 = shape[24].astype(np.float64)
    brow_mid = 0.5 * (p19 + p24)
    nose_bridge_tip = shape[30].astype(np.float64)

    # Unit vector pointing from nose through eyebrow midpoint up onto the forehead (rotation-aware)
    up_vec = brow_mid - nose_bridge_tip
    up_norm = float(np.linalg.norm(up_vec))
    if up_norm > 1e-6:
        up_unit = up_vec / up_norm
    else:
        up_unit = np.array([0.0, -1.0], dtype=np.float64)

    forehead_h = max(10.0, up_norm * 0.55)
    brow_margin = 8.0

    fh_bl = p19 + up_unit * brow_margin
    fh_br = p24 + up_unit * brow_margin
    fh_tr = p24 + up_unit * forehead_h
    fh_tl = p19 + up_unit * forehead_h

    forehead = np.round(np.array([fh_tl, fh_tr, fh_br, fh_bl])).astype(np.int32)
    forehead[:, 0] = np.clip(forehead[:, 0], 0, max(0, w - 1))
    forehead[:, 1] = np.clip(forehead[:, 1], 0, max(0, h - 1))

    cv2.fillPoly(mask, [left_cheek, right_cheek, forehead], 255)
    return mask


def get_roi_rgb_mean(frame_rgb: np.ndarray, shape: np.ndarray) -> Tuple[float, float, float]:
    """Compute spatial average (R, G, B) across clean forehead & cheek skin polygons, excluding white glare."""
    mask = build_skin_roi_mask(frame_rgb.shape[:2], shape)
    # Exclude white-saturated specular reflection pixels (>= 252 across all channels)
    saturated = (
        (frame_rgb[:, :, 0] >= 252)
        & (frame_rgb[:, :, 1] >= 252)
        & (frame_rgb[:, :, 2] >= 252)
    )
    clean_mask = np.where(saturated, np.uint8(0), mask)
    if np.count_nonzero(clean_mask) < 16:
        clean_mask = mask

    r_val, g_val, b_val, _ = cv2.mean(frame_rgb, mask=clean_mask)
    return float(r_val), float(g_val), float(b_val)


def compute_rotated_face_box(shape: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute head-tilt-aligned minimum area bounding rectangle and roll angle in degrees."""
    rotated_box = cv2.minAreaRect(shape.astype(np.float32))
    box_pts = np.intp(cv2.boxPoints(rotated_box))

    # Compute signed head roll angle from outer eye landmarks (36 -> 45)
    left_eye_outer = shape[36].astype(np.float64)
    right_eye_outer = shape[45].astype(np.float64)
    dy = right_eye_outer[1] - left_eye_outer[1]
    dx = right_eye_outer[0] - left_eye_outer[0]
    tilt_deg = float(np.degrees(np.arctan2(dy, dx)))
    return box_pts, tilt_deg


class FaceTracker:
    """Dlib HOG face detector (with 0.5x downscale acceleration) + 68-landmark ROI tracker."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        detect_scale: float = 0.5,
    ) -> None:
        if model_path is None:
            default_path = Path(__file__).resolve().parents[1] / "models" / "shape_predictor_68_face_landmarks.dat"
            model_path = str(default_path)
        model_file = Path(model_path).resolve()
        if not model_file.is_file():
            raise FileNotFoundError(
                f"Missing mandatory Dlib 68-landmark weights at: {model_file}"
            )
        self.model_path = str(model_file)
        self.detect_scale = float(np.clip(detect_scale, 0.25, 1.0))
        self.detector = dlib.get_frontal_face_detector()
        # Dlib's C++ std::ifstream on Windows fails on UTF-8/Vietnamese directory paths;
        # loading by ASCII filename from its parent directory ensures Unicode path safety.
        prev_cwd = os.getcwd()
        try:
            os.chdir(str(model_file.parent))
            self.predictor = dlib.shape_predictor(model_file.name)
        finally:
            os.chdir(prev_cwd)

    def track(self, frame_bgr: np.ndarray) -> Optional[FaceTrackResult]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.detect_scale < 1.0:
            small_gray = cv2.resize(
                gray,
                (0, 0),
                fx=self.detect_scale,
                fy=self.detect_scale,
                interpolation=cv2.INTER_LINEAR,
            )
            small_rects = self.detector(small_gray, 0)
            inv = 1.0 / self.detect_scale
            rects = [
                dlib.rectangle(
                    int(round(r.left() * inv)),
                    int(round(r.top() * inv)),
                    int(round(r.right() * inv)),
                    int(round(r.bottom() * inv)),
                )
                for r in small_rects
            ]
        else:
            rects = list(self.detector(gray, 0))

        if len(rects) == 0:
            return None

        rect = max(rects, key=lambda r: r.width() * r.height())
        shape = self.predictor(gray, rect)
        shape_np = face_utils.shape_to_np(shape)

        box_pts, tilt_deg = compute_rotated_face_box(shape_np)
        roi_rgb = get_roi_rgb_mean(rgb, shape_np)
        return FaceTrackResult(
            landmarks=shape_np,
            box_pts=box_pts,
            tilt_deg=tilt_deg,
            roi_rgb_mean=roi_rgb,
        )
