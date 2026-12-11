import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Optional, Tuple, Union

# Auto-relaunch inside local .venv if user clicks IDE Run button with global Python selected
if __name__ == "__main__":
    _venv_py = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    if _venv_py.is_file() and Path(sys.executable).resolve() != _venv_py.resolve():
        _env = os.environ.copy()
        _env["OPENBLAS_NUM_THREADS"] = "1"
        _env["OMP_NUM_THREADS"] = "1"
        raise SystemExit(
            subprocess.call([str(_venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=_env)
        )

# Must set OpenBLAS thread count in both UCRT and MSVCRT before importing NumPy/SciPy on Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if os.name == "nt":
    try:
        ctypes.cdll.msvcrt._putenv(b"OPENBLAS_NUM_THREADS=1")
        ctypes.cdll.msvcrt._putenv(b"OMP_NUM_THREADS=1")
    except Exception:
        pass

import cv2
import numpy as np

from core.face_tracker import FaceTracker, check_lighting_quality
from core.history_store import MeasurementHistoryStore
from core.vital_signs_processor import VitalSignsProcessor
from core.visualizer import VitalSignsVisualizer


def configure_camera_for_spo2(
    cap,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    wb_temperature: int = 4600,
) -> None:
    """Apply mandatory optical & hardware camera constraints for rPPG BPM & SpO2 measurement."""
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # Mandatory SpO2 hardware constraint: lock Auto White Balance so Red/Blue gain ratio cannot drift
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    if hasattr(cv2, "CAP_PROP_WB_TEMPERATURE"):
        cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb_temperature)


class ThreadedCamera:
    """Asynchronous camera reader thread decoupling hardware acquisition (>=30 FPS) from Dlib/SciPy compute."""

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.is_live_camera = isinstance(source, int)
        if self.is_live_camera and os.name == "nt":
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(source)
        else:
            self.cap = cv2.VideoCapture(source)

        if self.is_live_camera and self.cap.isOpened():
            configure_camera_for_spo2(self.cap, width=width, height=height, fps=fps)

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._frame_seq: int = 0
        self._eof: bool = not self.cap.isOpened()
        raw_fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap.isOpened() else 0.0
        self._file_fps: float = float(raw_fps) if (raw_fps and raw_fps > 1.0) else float(fps)

    def is_opened(self) -> bool:
        return bool(self.cap.isOpened())

    def start(self) -> "ThreadedCamera":
        if not self.is_opened():
            self._eof = True
            return self
        if self.is_live_camera:
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
        return self

    def _capture_loop(self) -> None:
        while self._running:
            ret, frame = self.cap.read()
            now = time.time()
            if not ret or frame is None:
                with self._lock:
                    self._eof = True
                self._running = False
                break
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = now
                self._frame_seq += 1

    def read_latest(self, last_seq: int) -> Tuple[bool, Optional[np.ndarray], float, int, bool]:
        if not self.is_live_camera:
            if self._eof:
                return False, None, self._latest_ts, last_seq, True
            ret, frame = self.cap.read()
            if not ret or frame is None:
                self._eof = True
                return False, None, self._latest_ts, last_seq, True
            ts = self._frame_seq / self._file_fps
            self._frame_seq += 1
            self._latest_ts = ts
            return True, frame, ts, self._frame_seq, False

        with self._lock:
            if self._latest_frame is None:
                return False, None, 0.0, last_seq, self._eof
            if self._frame_seq == last_seq:
                return False, None, self._latest_ts, last_seq, self._eof
            return True, self._latest_frame.copy(), self._latest_ts, self._frame_seq, self._eof

    def release(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


def process_single_frame(
    frame_bgr: np.ndarray,
    timestamp: float,
    tracker: FaceTracker,
    processor: VitalSignsProcessor,
    visualizer: VitalSignsVisualizer,
    fps: float = 0.0,
    min_luminance: float = 80.0,
    max_luminance: float = 220.0,
    history_store: Optional[MeasurementHistoryStore] = None,
) -> Tuple[np.ndarray, str]:
    """Execute one complete rPPG BPM + SpO2 pipeline step on a single BGR frame."""
    light_ok, lum_val = check_lighting_quality(
        frame_bgr,
        min_luminance=min_luminance,
        max_luminance=max_luminance,
    )
    if not light_ok:
        processor.reset()
        rendered = visualizer.draw_low_light_warning(
            frame_bgr, luminance=lum_val, fps=fps, history_store=history_store
        )
        return rendered, "bad_light"

    track_res = tracker.track(frame_bgr)
    if track_res is None:
        processor.reset()
        rendered = visualizer.draw_no_face_warning(
            frame_bgr, luminance=lum_val, fps=fps, history_store=history_store
        )
        return rendered, "no_face"

    processor.add_sample(timestamp, track_res.roi_rgb_mean)
    bpm, spo2 = processor.compute_vitals()
    progress = processor.buffer_progress()
    if history_store is not None and bpm is not None and spo2 is not None:
        history_store.maybe_record(now_ts=timestamp, bpm=bpm, spo2=spo2, luminance=lum_val, label="Auto")

    rendered = visualizer.draw_tracking_and_vitals(
        frame_bgr=frame_bgr,
        shape_np=track_res.landmarks,
        box_pts=track_res.box_pts,
        bpm=bpm,
        spo2=spo2,
        luminance=lum_val,
        fps=fps,
        buffer_progress=progress,
        history_store=history_store,
    )
    status = "calculating" if (bpm is None or spo2 is None) else "measuring"
    return rendered, status


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Contactless rPPG Real-Time Heart Rate (BPM) & Oxygen Saturation (SpO2) Monitor"
    )
    default_model = Path(__file__).resolve().parent / "models" / "shape_predictor_68_face_landmarks.dat"
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--video", type=str, default=None, help="Optional video file path instead of live webcam")
    parser.add_argument("--model", type=str, default=str(default_model), help="Path to Dlib 68-landmark .dat model")
    parser.add_argument("--window", type=float, default=10.0, help="Minimum sliding window duration in seconds")
    parser.add_argument("--detect-scale", type=float, default=0.5, help="HOG detection downscale factor (default: 0.5)")
    parser.add_argument("--calib-a", type=float, default=100.0, help="SpO2 linear calibration intercept A")
    parser.add_argument("--calib-b", type=float, default=5.5, help="SpO2 linear calibration slope B")
    parser.add_argument("--min-lum", type=float, default=80.0, help="Minimum valid Y-channel luminance")
    parser.add_argument("--max-lum", type=float, default=220.0, help="Maximum valid Y-channel luminance")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop automatically after N processed frames (0=infinite)")
    parser.add_argument("--headless", action="store_true", help="Run without opening cv2.imshow GUI window")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    tracker = FaceTracker(model_path=args.model, detect_scale=args.detect_scale)
    processor = VitalSignsProcessor(
        fs=30.0,
        window_seconds=args.window,
        calib_a=args.calib_a,
        calib_b=args.calib_b,
    )
    visualizer = VitalSignsVisualizer(show_history_panel=True, panel_width=360)
    history_store = MeasurementHistoryStore(auto_interval_sec=5.0)

    source: Union[int, str] = args.video if args.video else args.camera
    cam = ThreadedCamera(source=source, width=1280, height=720, fps=30).start()
    if not cam.is_opened():
        print(f"[ERROR] Unable to open video/camera source: {source}")
        return 1

    last_seq = 0
    processed_count = 0
    fps_ema = 30.0
    prev_loop_ts = time.time()

    try:
        while True:
            has_new, frame, frame_ts, seq, eof = cam.read_latest(last_seq)
            if not has_new:
                if eof:
                    break
                time.sleep(0.003)
                continue

            last_seq = seq
            now_loop = time.time()
            dt = max(1e-4, now_loop - prev_loop_ts)
            prev_loop_ts = now_loop
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            rendered, _ = process_single_frame(
                frame_bgr=frame,
                timestamp=frame_ts,
                tracker=tracker,
                processor=processor,
                visualizer=visualizer,
                fps=fps_ema,
                min_luminance=args.min_lum,
                max_luminance=args.max_lum,
                history_store=history_store,
            )
            processed_count += 1

            if not args.headless:
                cv2.imshow("rPPG Vital Signs Monitor (BPM & SpO2 + History)", rendered)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key in (ord("t"), 9):  # 't' or Tab switches History / Stats tab
                    visualizer.toggle_tab()
                elif key == ord("c"):
                    history_store.clear()
                elif key == ord("s"):
                    bpm_now, spo2_now = processor.compute_vitals()
                    if bpm_now is not None and spo2_now is not None:
                        _, lum_now = check_lighting_quality(frame, args.min_lum, args.max_lum)
                        history_store.add_record(bpm=bpm_now, spo2=spo2_now, luminance=lum_now, label="Manual")

            if args.max_frames > 0 and processed_count >= args.max_frames:
                break
    finally:
        cam.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
