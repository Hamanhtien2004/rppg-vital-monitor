from pathlib import Path
import numpy as np
import pytest

from core.history_store import MeasurementHistoryStore
from core.visualizer import VitalSignsVisualizer


def test_history_store_records_persists_csv_and_computes_summary(tmp_path):
    csv_path = tmp_path / "measurement_history.csv"
    store = MeasurementHistoryStore(csv_path=str(csv_path), auto_interval_sec=5.0)

    # First auto-log succeeds
    added1 = store.maybe_record(now_ts=100.0, bpm=74.5, spo2=98.1, luminance=140.0, label="Auto")
    assert added1 is True
    # Too soon (< 5.0s) -> skipped for auto-log
    added2 = store.maybe_record(now_ts=102.0, bpm=75.0, spo2=98.0, luminance=141.0, label="Auto")
    assert added2 is False
    # Manual log always records immediately
    rec = store.add_record(bpm=78.5, spo2=97.3, luminance=142.0, label="Manual", timestamp_str="20:15:00")
    assert rec.bpm == pytest.approx(78.5)
    assert len(store.records) == 2
    assert csv_path.is_file()

    # Reload from CSV to verify persistence
    reloaded = MeasurementHistoryStore(csv_path=str(csv_path), auto_interval_sec=5.0)
    assert len(reloaded.records) == 2
    summary = reloaded.summary()
    assert summary["count"] == 2
    assert summary["avg_bpm"] == pytest.approx(76.5, abs=0.01)
    assert summary["avg_spo2"] == pytest.approx(97.7, abs=0.01)

    reloaded.clear()
    assert len(reloaded.records) == 0


def test_visualizer_attaches_side_history_tab_panel(tmp_path):
    store = MeasurementHistoryStore(csv_path=str(tmp_path / "hist.csv"))
    store.add_record(bpm=75.2, spo2=98.4, luminance=138.0, label="Auto", timestamp_str="20:10:05")

    vis = VitalSignsVisualizer(show_history_panel=True, panel_width=360)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    no_face = vis.draw_no_face_warning(frame.copy(), luminance=130.0, fps=30.0, history_store=store)

    # Output width must include the 360px side history panel (1280 + 360 = 1640)
    assert no_face.shape == (720, 1280 + 360, 3)
    # Side panel region must contain rendered table text & tab header pixels
    assert np.count_nonzero(no_face[:, 1280:]) > 1000
