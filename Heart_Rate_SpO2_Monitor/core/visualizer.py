from typing import Optional

import cv2
import numpy as np

from core.history_store import MeasurementHistoryStore


class VitalSignsVisualizer:
    """Renders rotated face bounding box, 68 indexed landmarks, BPM/SpO2 HUD, side History Tab, and Wellness disclaimer."""

    DISCLAIMER_TEXT = "Wellness / Screening Only (RGB rPPG) - Not a Medical Device"

    def __init__(self, show_history_panel: bool = False, panel_width: int = 360) -> None:
        self.show_history_panel = bool(show_history_panel)
        self.panel_width = int(panel_width)
        self.active_tab: str = "history"  # "history" | "stats"

    def toggle_tab(self) -> str:
        self.active_tab = "stats" if self.active_tab == "history" else "history"
        return self.active_tab

    def _draw_footer(
        self,
        frame_bgr: np.ndarray,
        luminance: Optional[float] = None,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        bar_h = 34
        overlay = frame_bgr.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, frame_bgr, 0.28, 0, frame_bgr)

        cv2.putText(
            frame_bgr,
            self.DISCLAIMER_TEXT,
            (14, h - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (210, 230, 255),
            1,
            cv2.LINE_AA,
        )

        metrics = ["AWB: LOCKED"]
        if luminance is not None:
            metrics.append(f"Y: {luminance:.0f}")
        if fps is not None and fps > 0:
            metrics.append(f"FPS: {fps:.1f}")
        right_txt = " | ".join(metrics)
        (tw, _), _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        if w - tw - 16 > 360:
            cv2.putText(
                frame_bgr,
                right_txt,
                (w - tw - 14, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (180, 255, 180),
                1,
                cv2.LINE_AA,
            )
        return frame_bgr

    def _attach_history_panel(
        self,
        frame_bgr: np.ndarray,
        history_store: Optional[MeasurementHistoryStore],
    ) -> np.ndarray:
        if not self.show_history_panel and history_store is None:
            return frame_bgr

        h = frame_bgr.shape[0]
        pw = self.panel_width
        panel = np.full((h, pw, 3), (24, 28, 34), dtype=np.uint8)
        cv2.line(panel, (0, 0), (0, h), (65, 78, 94), 2)

        # Draw 2 side-by-side Tabs at top of side panel
        tab_w = (pw - 24) // 2
        is_hist = self.active_tab == "history"
        cv2.rectangle(panel, (10, 12), (10 + tab_w, 46), (42, 118, 88) if is_hist else (38, 44, 54), -1)
        cv2.rectangle(panel, (14 + tab_w, 12), (14 + 2 * tab_w, 46), (42, 118, 88) if not is_hist else (38, 44, 54), -1)
        cv2.putText(panel, "LICH SU DO", (26, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 250, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, "THONG KE", (34 + tab_w, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 250, 255), 1, cv2.LINE_AA)

        records = history_store.records if history_store is not None else []
        stats = history_store.summary() if history_store is not None else {
            "count": 0, "avg_bpm": 0.0, "avg_spo2": 0.0, "min_bpm": 0.0, "max_bpm": 0.0, "min_spo2": 0.0, "max_spo2": 0.0
        }

        # Summary strip
        cv2.rectangle(panel, (10, 56), (pw - 10, 108), (34, 40, 48), -1)
        cv2.putText(
            panel,
            f"Mau: {int(stats['count'])} | TB BPM: {stats['avg_bpm']:.1f} | TB SpO2: {stats['avg_spo2']:.1f}%",
            (18, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (175, 235, 205),
            1,
            cv2.LINE_AA,
        )

        if is_hist:
            # Table header
            cv2.putText(panel, "THOI GIAN     BPM      SpO2    LOAI", (16, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 175, 200), 1, cv2.LINE_AA)
            cv2.line(panel, (12, 142), (pw - 12, 142), (60, 70, 82), 1)

            if not records:
                cv2.putText(panel, "Chua co ban ghi do.", (16, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 150, 165), 1, cv2.LINE_AA)
                cv2.putText(panel, "Giu yen mat 10s de tu dong luu", (16, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 135, 150), 1, cv2.LINE_AA)
            else:
                max_rows = max(4, (h - 210) // 28)
                recent = list(reversed(records[-max_rows:]))
                y_cursor = 168
                for idx, rec in enumerate(recent):
                    if idx % 2 == 0:
                        cv2.rectangle(panel, (10, y_cursor - 17), (pw - 10, y_cursor + 7), (30, 35, 43), -1)
                    row_txt = f"{rec.timestamp_str:10s}  {rec.bpm:6.1f}   {rec.spo2:5.1f}%   {rec.label[:6]}"
                    cv2.putText(panel, row_txt, (16, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1, cv2.LINE_AA)
                    y_cursor += 28
        else:
            lines = [
                f"Tong so lan do : {int(stats['count'])}",
                f"BPM trung binh : {stats['avg_bpm']:.2f} BPM",
                f"BPM thap/cao   : {stats['min_bpm']:.1f} - {stats['max_bpm']:.1f}",
                f"SpO2 trung binh: {stats['avg_spo2']:.1f} %",
                f"SpO2 thap/cao  : {stats['min_spo2']:.1f}% - {stats['max_spo2']:.1f}%",
                "",
                "Cong nghe: POS + Butterworth + FFT 4096",
                "SpO2: Red/Blue AC/DC Ratio-of-Ratios",
                "File luu: history/measurement_history.csv",
            ]
            y_cursor = 148
            for line in lines:
                cv2.putText(panel, line, (16, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 235, 245), 1, cv2.LINE_AA)
                y_cursor += 30

        # Bottom shortcut hint bar
        cv2.rectangle(panel, (0, h - 34), (pw, h), (18, 20, 25), -1)
        cv2.putText(
            panel,
            "[S] Luu  [T] Tab  [C] Xoa  [Q] Thoat",
            (16, h - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (180, 215, 255),
            1,
            cv2.LINE_AA,
        )
        return np.hstack([frame_bgr, panel])

    def draw_tracking_and_vitals(
        self,
        frame_bgr: np.ndarray,
        shape_np: np.ndarray,
        box_pts: np.ndarray,
        bpm: Optional[float],
        spo2: Optional[float],
        luminance: Optional[float] = None,
        fps: Optional[float] = None,
        buffer_progress: Optional[float] = None,
        history_store: Optional[MeasurementHistoryStore] = None,
    ) -> np.ndarray:
        cv2.drawContours(frame_bgr, [box_pts], 0, (0, 255, 0), 2)

        for idx, (x, y) in enumerate(shape_np):
            px, py = int(x), int(y)
            cv2.circle(frame_bgr, (px, py), 2, (0, 0, 255), -1)
            cv2.putText(
                frame_bgr,
                str(idx),
                (px + 2, py - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (0, 0, 255),
                1,
            )

        if bpm is None or spo2 is None:
            if buffer_progress is not None and buffer_progress < 1.0:
                msg = f"Calculating BPM & SpO2... ({int(buffer_progress * 100)}%)"
            else:
                msg = "Calculating BPM & SpO2..."
            cv2.putText(
                frame_bgr,
                msg,
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame_bgr,
                f"BPM: {bpm:.2f}",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_bgr,
                f"SpO2: {spo2:.1f}%",
                (25, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (255, 180, 0),
                2,
                cv2.LINE_AA,
            )

        self._draw_footer(frame_bgr, luminance=luminance, fps=fps)
        return self._attach_history_panel(frame_bgr, history_store)

    def draw_low_light_warning(
        self,
        frame_bgr: np.ndarray,
        luminance: float,
        fps: Optional[float] = None,
        history_store: Optional[MeasurementHistoryStore] = None,
    ) -> np.ndarray:
        cv2.putText(
            frame_bgr,
            f"Low/Bad Light (Y={luminance:.0f}) - Adjust Lighting!",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
        self._draw_footer(frame_bgr, luminance=luminance, fps=fps)
        return self._attach_history_panel(frame_bgr, history_store)

    def draw_no_face_warning(
        self,
        frame_bgr: np.ndarray,
        luminance: Optional[float] = None,
        fps: Optional[float] = None,
        history_store: Optional[MeasurementHistoryStore] = None,
    ) -> np.ndarray:
        cv2.putText(
            frame_bgr,
            "No Face Detected",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        self._draw_footer(frame_bgr, luminance=luminance, fps=fps)
        return self._attach_history_panel(frame_bgr, history_store)
