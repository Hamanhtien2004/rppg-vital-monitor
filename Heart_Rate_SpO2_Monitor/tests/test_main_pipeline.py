import cv2
import numpy as np
import pytest

from core.face_tracker import FaceTrackResult
from main import ThreadedCamera, configure_camera_for_spo2, process_single_frame
from core.vital_signs_processor import VitalSignsProcessor
from core.visualizer import VitalSignsVisualizer


class _FakeCapture:
    def __init__(self):
        self.props = {}

    def set(self, prop_id, value):
        self.props[prop_id] = value
        return True

    def get(self, prop_id):
        return self.props.get(prop_id, 0.0)


class _StubTracker:
    def __init__(self, track_result=None):
        self._result = track_result

    def track(self, frame_bgr):
        return self._result


def test_configure_camera_locks_auto_white_balance_and_720p_30fps():
    cap = _FakeCapture()
    configure_camera_for_spo2(cap, width=1280, height=720, fps=30)
    assert cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert cap.props[cv2.CAP_PROP_FRAME_HEIGHT] == 720
    assert cap.props[cv2.CAP_PROP_FPS] == 30
    # Mandatory SpO2 hardware constraint: disable Auto White Balance
    assert cap.props[cv2.CAP_PROP_AUTO_WB] == 0


def test_process_single_frame_resets_processor_on_bad_lighting():
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    proc.add_sample(0.0, (150.0, 130.0, 115.0))
    vis = VitalSignsVisualizer()
    tracker = _StubTracker(track_result=None)

    dark_frame = np.full((480, 640, 3), 15, dtype=np.uint8)
    rendered, status = process_single_frame(
        frame_bgr=dark_frame,
        timestamp=1.0,
        tracker=tracker,
        processor=proc,
        visualizer=vis,
        fps=30.0,
    )
    assert status == "bad_light"
    assert proc.times == []
    assert rendered.shape == dark_frame.shape


def test_process_single_frame_resets_processor_when_no_face_detected():
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    proc.add_sample(0.0, (150.0, 130.0, 115.0))
    vis = VitalSignsVisualizer()
    tracker = _StubTracker(track_result=None)

    normal_frame = np.full((480, 640, 3), (125, 140, 155), dtype=np.uint8)
    rendered, status = process_single_frame(
        frame_bgr=normal_frame,
        timestamp=1.0,
        tracker=tracker,
        processor=proc,
        visualizer=vis,
        fps=30.0,
    )
    assert status == "no_face"
    assert proc.times == []
    assert rendered.shape == normal_frame.shape


def test_end_to_end_pipeline_transitions_from_calculating_to_accurate_bpm_and_spo2():
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0, calib_a=100.0, calib_b=5.5)
    vis = VitalSignsVisualizer()
    landmarks = np.column_stack([
        np.linspace(500, 780, 68, dtype=np.int32),
        np.linspace(220, 500, 68, dtype=np.int32),
    ])
    box_pts = np.array([[480, 200], [800, 200], [800, 520], [480, 520]], dtype=np.int32)
    base_frame = np.full((720, 1280, 3), (125, 140, 155), dtype=np.uint8)

    true_bpm = 78.0
    target_ror = 0.50  # Expected SpO2 = 100.0 - 5.5 * 0.50 = 97.25%
    statuses = []

    for i in range(360):  # 12.0 seconds @ 30 FPS
        t = i / 30.0
        phase = 2.0 * np.pi * (true_bpm / 60.0) * t
        dc_r, dc_g, dc_b = 162.0, 134.0, 118.0
        ratio_b = 0.008
        ratio_r = target_ror * ratio_b
        rgb_mean = (
            dc_r + (dc_r * ratio_r) * np.sin(phase),
            dc_g - (dc_g * 0.018) * np.sin(phase),
            dc_b + (dc_b * ratio_b) * np.sin(phase),
        )
        track_res = FaceTrackResult(
            landmarks=landmarks,
            box_pts=box_pts,
            tilt_deg=0.0,
            roi_rgb_mean=rgb_mean,
        )
        tracker = _StubTracker(track_result=track_res)
        _, status = process_single_frame(
            frame_bgr=base_frame.copy(),
            timestamp=t,
            tracker=tracker,
            processor=proc,
            visualizer=vis,
            fps=30.0,
        )
        statuses.append(status)

    assert statuses[0] == "calculating"
    assert statuses[250] == "calculating"  # 8.3s < 10.0s window
    assert statuses[-1] == "measuring"

    final_bpm, final_spo2 = proc.compute_vitals()
    assert final_bpm == pytest.approx(true_bpm, abs=2.0)
    assert final_spo2 == pytest.approx(97.25, abs=1.0)


def test_video_file_camera_preserves_exact_video_timestamps_without_frame_drops(tmp_path):
    video_path = tmp_path / "synthetic_30fps.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        30.0,
        (320, 240),
    )
    total_frames = 45
    for idx in range(total_frames):
        writer.write(np.full((240, 320, 3), 120 + (idx % 20), dtype=np.uint8))
    writer.release()

    cam = ThreadedCamera(source=str(video_path)).start()
    try:
        timestamps = []
        last_seq = 0
        while True:
            has_new, frame, ts, seq, eof = cam.read_latest(last_seq)
            if has_new:
                last_seq = seq
                timestamps.append(ts)
            elif eof:
                break
        # Must read every single frame in video-file mode with accurate 30 FPS timestamps
        assert len(timestamps) == total_frames
        assert (timestamps[-1] - timestamps[0]) == pytest.approx((total_frames - 1) / 30.0, abs=0.05)
    finally:
        cam.release()
