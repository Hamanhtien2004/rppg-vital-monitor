import numpy as np
import pytest

from core.vital_signs_processor import VitalSignsProcessor


def _generate_rppg_stream(
    duration_sec: float = 12.0,
    bpm_true: float = 75.0,
    target_ror: float = 0.45,
    seed: int = 7,
):
    """Generate realistic jittered-timestamp RGB skin ROI averages with known BPM & RoR."""
    rng = np.random.default_rng(seed)
    # Simulate slight webcam frame-interval jitter around 30 FPS
    n_frames = int(duration_sec * 30)
    dt = rng.normal(loc=1.0 / 30.0, scale=0.0015, size=n_frames)
    dt = np.clip(dt, 0.015, 0.055)
    timestamps = np.cumsum(dt)
    timestamps -= timestamps[0]

    freq_hz = bpm_true / 60.0
    phase = 2.0 * np.pi * freq_hz * timestamps

    dc_r, dc_g, dc_b = 165.0, 132.0, 118.0
    # Choose AC amplitudes so (AC_R / DC_R) / (AC_B / DC_B) == target_ror
    # While Green has the strongest pulsatile contrast for POS projection
    ratio_blue = 0.008  # AC_B_peak / DC_B
    ratio_red = target_ror * ratio_blue
    ac_b_amp = dc_b * ratio_blue
    ac_r_amp = dc_r * ratio_red
    ac_g_amp = dc_g * 0.018

    r_sig = dc_r + ac_r_amp * np.sin(phase)
    g_sig = dc_g - ac_g_amp * np.sin(phase)
    b_sig = dc_b + ac_b_amp * np.sin(phase)

    rgb_samples = np.column_stack([r_sig, g_sig, b_sig])
    return timestamps, rgb_samples


def test_returns_none_before_minimum_window():
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    ts, rgb = _generate_rppg_stream(duration_sec=6.0, bpm_true=72.0)
    for t, sample in zip(ts, rgb):
        proc.add_sample(float(t), tuple(sample))
    bpm, spo2 = proc.compute_vitals()
    assert bpm is None
    assert spo2 is None


def test_sliding_buffer_caps_at_15_seconds():
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    ts, rgb = _generate_rppg_stream(duration_sec=20.0, bpm_true=72.0)
    for t, sample in zip(ts, rgb):
        proc.add_sample(float(t), tuple(sample))
    assert (proc.times[-1] - proc.times[0]) <= 15.0
    assert len(proc.times) == len(proc.rgb_buffer)


def test_reset_clears_all_buffers_and_history():
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    ts, rgb = _generate_rppg_stream(duration_sec=12.0, bpm_true=75.0)
    for t, sample in zip(ts, rgb):
        proc.add_sample(float(t), tuple(sample))
    bpm, spo2 = proc.compute_vitals()
    assert bpm is not None and spo2 is not None

    proc.reset()
    assert proc.times == []
    assert proc.rgb_buffer == []
    assert proc.bpm_history == []
    assert proc.spo2_history == []
    assert proc.compute_vitals() == (None, None)


@pytest.mark.parametrize(
    "true_bpm,target_ror",
    [
        (75.0, 0.45),   # Normal resting HR, SpO2 ~ 97.5%
        (96.0, 0.80),   # Elevated HR, SpO2 ~ 95.6%
    ],
)
def test_accurately_recovers_bpm_and_spo2_from_synthetic_rppg_signal(true_bpm, target_ror):
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    ts, rgb = _generate_rppg_stream(duration_sec=12.5, bpm_true=true_bpm, target_ror=target_ror)
    for t, sample in zip(ts, rgb):
        proc.add_sample(float(t), tuple(sample))

    bpm, spo2 = proc.compute_vitals()
    expected_spo2 = np.clip(proc.calib_a - proc.calib_b * target_ror, 90.0, 99.9)

    assert bpm is not None
    assert spo2 is not None
    assert abs(bpm - true_bpm) <= 2.0, f"Expected BPM ~{true_bpm}, got {bpm}"
    assert abs(spo2 - expected_spo2) <= 1.0, f"Expected SpO2 ~{expected_spo2}, got {spo2}"


def test_rejects_broadband_white_noise_via_snr_gate():
    rng = np.random.default_rng(12345)
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    # 12 seconds at 30 Hz of multi-frequency flat random noise
    for i in range(360):
        t = i / 30.0
        sample = (
            150.0 + rng.normal(0.0, 4.0),
            130.0 + rng.normal(0.0, 4.0),
            115.0 + rng.normal(0.0, 4.0),
        )
        proc.add_sample(t, sample)
    bpm, spo2 = proc.compute_vitals()
    assert bpm is None
    assert spo2 is None


def test_rejects_unphysiological_spo2_under_corrupted_blue_spectrum():
    proc = VitalSignsProcessor(fs=30.0, window_seconds=10.0)
    # Simulate extreme RoR = 4.0 (e.g. yellow incandescent light lacking blue spectrum -> raw SpO2 = 78% < 85%)
    ts, rgb = _generate_rppg_stream(duration_sec=12.0, bpm_true=72.0, target_ror=4.0)
    for t, sample in zip(ts, rgb):
        proc.add_sample(float(t), tuple(sample))
    bpm, spo2 = proc.compute_vitals()
    assert bpm is not None
    # With no prior valid SpO2 calibration, unphysiological (<85%) value must be rejected rather than clamped to 90.0%
    assert spo2 is None

    # If prior valid calibration exists, it must hold the last calibrated value instead of outputting a bogus reading
    proc.spo2_history.append(97.4)
    bpm2, spo2_held = proc.compute_vitals()
    assert bpm2 is not None
    assert spo2_held == pytest.approx(97.4, abs=0.1)
