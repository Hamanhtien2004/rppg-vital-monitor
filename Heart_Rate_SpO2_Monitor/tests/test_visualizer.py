import numpy as np

from core.visualizer import VitalSignsVisualizer


def _dummy_landmarks() -> np.ndarray:
    xs = np.linspace(220, 420, 68, dtype=np.int32)
    ys = np.linspace(160, 360, 68, dtype=np.int32)
    return np.column_stack([xs, ys])


def test_visualizer_renders_landmarks_rotated_box_and_calculating_overlay():
    vis = VitalSignsVisualizer()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    shape = _dummy_landmarks()
    box_pts = np.array([[200, 140], [440, 140], [440, 380], [200, 380]], dtype=np.int32)

    out = vis.draw_tracking_and_vitals(
        frame_bgr=frame.copy(),
        shape_np=shape,
        box_pts=box_pts,
        bpm=None,
        spo2=None,
        luminance=135.0,
        fps=30.0,
    )
    assert out.shape == frame.shape
    # Ensure green box pixels (0, 255, 0) and red landmark/text pixels (0, 0, 255) were drawn
    assert np.any((out[:, :, 1] == 255) & (out[:, :, 0] == 0) & (out[:, :, 2] == 0))
    assert np.any((out[:, :, 2] == 255) & (out[:, :, 0] == 0) & (out[:, :, 1] == 0))
    # Bottom regulatory disclaimer bar modified bottom region
    assert np.count_nonzero(out[-45:, :]) > 0


def test_visualizer_renders_bpm_and_spo2_readouts():
    vis = VitalSignsVisualizer()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    shape = _dummy_landmarks()
    box_pts = np.array([[200, 140], [440, 140], [440, 380], [200, 380]], dtype=np.int32)

    out = vis.draw_tracking_and_vitals(
        frame_bgr=frame.copy(),
        shape_np=shape,
        box_pts=box_pts,
        bpm=76.50,
        spo2=98.2,
        luminance=142.0,
        fps=30.2,
    )
    # Top-left HUD area for BPM (y ~ 15..55) and SpO2 (y ~ 60..105) must both have rendered pixels
    assert np.count_nonzero(out[15:55, 20:320]) > 0
    assert np.count_nonzero(out[60:105, 20:320]) > 0


def test_visualizer_renders_low_light_and_no_face_warnings():
    vis = VitalSignsVisualizer()
    frame_low = np.zeros((480, 640, 3), dtype=np.uint8)
    out_low = vis.draw_low_light_warning(frame_low.copy(), luminance=45.0)
    assert np.count_nonzero(out_low[15:65, 20:550]) > 0

    frame_no_face = np.zeros((480, 640, 3), dtype=np.uint8)
    out_no_face = vis.draw_no_face_warning(frame_no_face.copy())
    assert np.count_nonzero(out_no_face[15:65, 20:400]) > 0
