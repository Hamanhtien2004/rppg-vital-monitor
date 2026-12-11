import threading
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq


class VitalSignsProcessor:
    """Dual-branch rPPG signal processor for simultaneous BPM (POS + FFT) and SpO2 (Red/Blue RoR)."""

    def __init__(
        self,
        fs: float = 30.0,
        window_seconds: float = 10.0,
        max_buffer_seconds: float = 15.0,
        low_hz: float = 0.75,
        high_hz: float = 3.0,
        calib_a: float = 100.0,
        calib_b: float = 5.5,
        min_snr_ratio: float = 0.42,
        peak_lobe_half_width_hz: float = 0.10,
    ) -> None:
        self.fs = float(fs)
        self.window_seconds = float(window_seconds)
        self.max_buffer_seconds = float(max_buffer_seconds)
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.calib_a = float(calib_a)
        self.calib_b = float(calib_b)
        self.min_snr_ratio = float(min_snr_ratio)
        self.peak_lobe_half_width_hz = float(peak_lobe_half_width_hz)

        self.times: List[float] = []
        self.rgb_buffer: List[Tuple[float, float, float]] = []
        self.bpm_history: List[float] = []
        self.spo2_history: List[float] = []
        self.last_snr: float = 0.0
        self.last_ror: Optional[float] = None
        self._lock = threading.Lock()

    def add_sample(self, timestamp: float, rgb_mean: Sequence[float]) -> None:
        with self._lock:
            self.times.append(float(timestamp))
            self.rgb_buffer.append((float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2])))
            while len(self.times) > 1 and (self.times[-1] - self.times[0]) > self.max_buffer_seconds:
                self.times.pop(0)
                self.rgb_buffer.pop(0)

    def reset(self) -> None:
        with self._lock:
            self.times.clear()
            self.rgb_buffer.clear()
            self.bpm_history.clear()
            self.spo2_history.clear()
            self.last_snr = 0.0
            self.last_ror = None

    def buffer_progress(self) -> float:
        with self._lock:
            if len(self.times) < 2 or self.window_seconds <= 0:
                return 0.0
            duration = self.times[-1] - self.times[0]
            return float(np.clip(duration / self.window_seconds, 0.0, 1.0))

    def compute_vitals(self) -> Tuple[Optional[float], Optional[float]]:
        with self._lock:
            if len(self.times) < 2:
                return None, None
            duration = self.times[-1] - self.times[0]
            if duration < self.window_seconds:
                return None, None

            times_snapshot = np.asarray(self.times, dtype=np.float64)
            rgb_arr = np.asarray(self.rgb_buffer, dtype=np.float64)

        num_samples = int(duration * self.fs)
        if num_samples < 32:
            return None, None

        # 1. Interpolate raw (R, G, B) signals onto uniform fs = 30.0 Hz grid
        even_times = np.linspace(times_snapshot[0], times_snapshot[-1], num_samples)
        r_interp = np.interp(even_times, times_snapshot, rgb_arr[:, 0])
        g_interp = np.interp(even_times, times_snapshot, rgb_arr[:, 1])
        b_interp = np.interp(even_times, times_snapshot, rgb_arr[:, 2])

        nyquist = 0.5 * self.fs
        b_band, a_band = signal.butter(4, [self.low_hz / nyquist, self.high_hz / nyquist], btype="band")
        b_low, a_low = signal.butter(4, 0.5 / nyquist, btype="low")

        # ==================== BRANCH 1: HEART RATE (BPM - POS + FFT) ====================
        r_norm = r_interp / (np.mean(r_interp) + 1e-8) - 1.0
        g_norm = g_interp / (np.mean(g_interp) + 1e-8) - 1.0
        b_norm = b_interp / (np.mean(b_interp) + 1e-8) - 1.0

        s1 = g_norm - b_norm
        s2 = g_norm + b_norm - 2.0 * r_norm
        alpha = np.std(s1) / (np.std(s2) + 1e-8)
        pulse_signal = s1 + alpha * s2

        detrended = signal.detrend(pulse_signal)
        filtered_pulse = signal.filtfilt(b_band, a_band, detrended)

        windowed = filtered_pulse * np.hamming(len(filtered_pulse))
        n_fft = 4096
        fft_mag = np.abs(rfft(windowed, n=n_fft))
        freqs = rfftfreq(n_fft, d=1.0 / self.fs)

        valid_mask = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        valid_freqs = freqs[valid_mask]
        valid_mags = fft_mag[valid_mask]
        if len(valid_mags) == 0:
            return None, None

        peak_idx = int(np.argmax(valid_mags))
        peak_freq = float(valid_freqs[peak_idx])
        # Integrate power across the Hamming main lobe around f_peak so 4096-point zero-padding
        # does not artificially dilute peak power across ~25 oversampled bins
        lobe_mask = np.abs(valid_freqs - peak_freq) <= self.peak_lobe_half_width_hz
        lobe_power = float(np.sum(valid_mags[lobe_mask] ** 2))
        total_power = float(np.sum(valid_mags ** 2) + 1e-8)
        snr_ratio = lobe_power / total_power

        with self._lock:
            self.last_snr = snr_ratio

        if snr_ratio < self.min_snr_ratio:
            return None, None

        raw_bpm = float(valid_freqs[peak_idx] * 60.0)
        with self._lock:
            self.bpm_history.append(raw_bpm)
            if len(self.bpm_history) > 8:
                self.bpm_history.pop(0)
            smooth_bpm = float(np.mean(self.bpm_history))

        # ==================== BRANCH 2: OXYGEN SATURATION (SpO2 - RATIO OF RATIOS) ====================
        dc_red = float(np.mean(signal.filtfilt(b_low, a_low, r_interp)))
        dc_blue = float(np.mean(signal.filtfilt(b_low, a_low, b_interp)))

        ac_red_sig = signal.filtfilt(b_band, a_band, signal.detrend(r_interp))
        ac_blue_sig = signal.filtfilt(b_band, a_band, signal.detrend(b_interp))

        ac_red_rms = float(np.sqrt(np.mean(ac_red_sig ** 2)))
        ac_blue_rms = float(np.sqrt(np.mean(ac_blue_sig ** 2)))

        with self._lock:
            if dc_red > 1.0 and dc_blue > 1.0 and ac_blue_rms > 1e-6:
                ratio_red = ac_red_rms / dc_red
                ratio_blue = ac_blue_rms / dc_blue
                ror = ratio_red / (ratio_blue + 1e-8)
                self.last_ror = float(ror)

                raw_spo2 = self.calib_a - self.calib_b * ror
                # Section 2.2 Physiological Clamping:
                # Reject motion/monochromatic-light artifacts outside [85%, 100%]; hold previous calibration
                if 85.0 <= raw_spo2 <= 100.0:
                    clamped_spo2 = float(np.clip(raw_spo2, 90.0, 99.9))
                    self.spo2_history.append(clamped_spo2)
                    if len(self.spo2_history) > 10:
                        self.spo2_history.pop(0)
                    smooth_spo2: Optional[float] = float(np.mean(self.spo2_history))
                else:
                    smooth_spo2 = float(np.mean(self.spo2_history)) if self.spo2_history else None
            else:
                smooth_spo2 = float(np.mean(self.spo2_history)) if self.spo2_history else None

        return smooth_bpm, smooth_spo2
