from pathlib import Path
import cv2
import numpy as np
import pytest

from core.face_tracker import (
    FaceTracker,
    build_skin_roi_mask,
    check_lighting_quality,
    compute_rotated_face_box,
    get_roi_rgb_mean,
)


def _synthetic_68_landmarks(center_x: int = 320, center_y: int = 260, angle_deg: float = 0.0) -> np.ndarray:
    """Construct an anatomically plausible 68-point Dlib landmark layout for geometric ROI testing."""
    pts = np.zeros((68, 2), dtype=np.float64)
    # Jawline 0..16
    jaw_angles = np.linspace(np.pi, 0.0, 17)
    pts[0:17, 0] = -95.0 * np.cos(jaw_angles)
    pts[0:17, 1] = 105.0 * np.sin(jaw_angles) - 10.0
    # Left eyebrow 17..21, Right eyebrow 22..26
    pts[17:22, 0] = np.linspace(-75, -20, 5)
    pts[17:22, 1] = -55.0
    pts[22:27, 0] = np.linspace(20, 75, 5)
    pts[22:27, 1] = -55.0
    # Nose bridge 27..30 & lower nose 31..35
    pts[27:31, 0] = 0.0
    pts[27:31, 1] = np.linspace(-40, 10, 4)
    pts[31:36, 0] = np.linspace(-22, 22, 5)
    pts[31:36, 1] = 22.0
    # Left eye 36..41
    pts[36:42, 0] = [-60, -48, -36, -26, -36, -48]
    pts[36:42, 1] = [-30, -36, -36, -30, -24, -24]
    # Right eye 42..47
    pts[42:48, 0] = [26, 36, 48, 60, 48, 36]
    pts[42:48, 1] = [-30, -36, -36, -30, -24, -24]
    # Mouth 48..67
    pts[48:68, 0] = np.linspace(-35, 35, 20)
    pts[48:68, 1] = 55.0

    if angle_deg != 0.0:
        rad = np.deg2rad(angle_deg)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        pts = pts @ rot.T

    pts[:, 0] += center_x
    pts[:, 1] += center_y
    return np.round(pts).astype(np.int32)


def test_check_lighting_quality_accepts_balanced_white_light():
    # Balanced BGR frame (B=125, G=140, R=155 -> Y ~ 143, sufficient Blue)
    frame_bgr = np.full((240, 320, 3), (125, 140, 155), dtype=np.uint8)
    ok, lum = check_lighting_quality(frame_bgr)
    assert ok is True
    assert 80.0 <= lum <= 220.0


def test_check_lighting_quality_rejects_dark_and_overexposed_frames():
    dark_bgr = np.full((240, 320, 3), (25, 30, 35), dtype=np.uint8)
    ok_dark, lum_dark = check_lighting_quality(dark_bgr)
    assert ok_dark is False
    assert lum_dark < 80.0

    bright_bgr = np.full((240, 320, 3), (240, 245, 250), dtype=np.uint8)
    ok_bright, lum_bright = check_lighting_quality(bright_bgr)
    assert ok_bright is False
    assert lum_bright > 220.0


def test_check_lighting_quality_rejects_yellow_monochromatic_light_missing_blue():
    # High Red & Green (Y ~ 146) but starved Blue channel (B=8) -> unsafe for Red/Blue SpO2 RoR
    yellow_bgr = np.full((240, 320, 3), (8, 165, 210), dtype=np.uint8)
    ok_yellow, lum_yellow = check_lighting_quality(yellow_bgr)
    assert 80.0 <= lum_yellow <= 220.0
    assert ok_yellow is False


def test_get_roi_rgb_mean_extracts_clean_forehead_and_cheeks_excluding_eyes_and_mouth():
    shape = _synthetic_68_landmarks()
    frame_rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    mask = build_skin_roi_mask(frame_rgb.shape[:2], shape)
    assert np.count_nonzero(mask) > 500

    # Paint clean skin ROI with known RGB (180, 140, 120)
    frame_rgb[mask == 255] = (180, 140, 120)
    # Contaminate eyes and mouth with extreme bright cyan/magenta to verify they are excluded from mask
    for eye_pt in shape[36:48]:
        cv2.circle(frame_rgb, tuple(eye_pt), 2, (0, 255, 255), -1)
    for mouth_pt in shape[48:68]:
        cv2.circle(frame_rgb, tuple(mouth_pt), 4, (255, 0, 255), -1)

    r_mean, g_mean, b_mean = get_roi_rgb_mean(frame_rgb, shape)
    assert r_mean == pytest.approx(180.0, abs=1.0)
    assert g_mean == pytest.approx(140.0, abs=1.0)
    assert b_mean == pytest.approx(120.0, abs=1.0)


def test_compute_rotated_face_box_tracks_head_tilt():
    shape = _synthetic_68_landmarks(angle_deg=18.0)
    box_pts, tilt_deg = compute_rotated_face_box(shape)
    assert box_pts.shape == (4, 2)
    assert np.issubdtype(box_pts.dtype, np.integer)
    assert tilt_deg == pytest.approx(18.0, abs=2.5)


def test_face_tracker_loads_dlib_68_model_with_downscaled_hog():
    model_path = Path(__file__).resolve().parents[1] / "models" / "shape_predictor_68_face_landmarks.dat"
    tracker = FaceTracker(model_path=str(model_path), detect_scale=0.5)
    blank_bgr = np.full((720, 1280, 3), 128, dtype=np.uint8)
    result = tracker.track(blank_bgr)
    assert result is None
