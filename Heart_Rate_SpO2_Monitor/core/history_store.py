import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class MeasurementRecord:
    timestamp_str: str
    iso_time: str
    bpm: float
    spo2: float
    luminance: float
    label: str = "Auto"


class MeasurementHistoryStore:
    """Persists BPM & SpO2 measurement history to CSV and provides real-time session statistics."""

    FIELDNAMES = ["iso_time", "timestamp_str", "bpm", "spo2", "luminance", "label"]

    def __init__(
        self,
        csv_path: Optional[str] = None,
        auto_interval_sec: float = 5.0,
        max_memory_records: int = 200,
    ) -> None:
        if csv_path is None:
            default_csv = Path(__file__).resolve().parents[1] / "history" / "measurement_history.csv"
            csv_path = str(default_csv)
        self.csv_path = Path(csv_path)
        self.auto_interval_sec = float(auto_interval_sec)
        self.max_memory_records = int(max_memory_records)
        self.records: List[MeasurementRecord] = []
        self._last_auto_ts: Optional[float] = None
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.csv_path.is_file():
            return
        try:
            with self.csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.records.append(
                        MeasurementRecord(
                            timestamp_str=row.get("timestamp_str", ""),
                            iso_time=row.get("iso_time", ""),
                            bpm=float(row.get("bpm", 0.0)),
                            spo2=float(row.get("spo2", 0.0)),
                            luminance=float(row.get("luminance", 0.0)),
                            label=row.get("label", "Auto"),
                        )
                    )
            if len(self.records) > self.max_memory_records:
                self.records = self.records[-self.max_memory_records :]
        except Exception:
            self.records = []

    def _append_csv_row(self, rec: MeasurementRecord) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.csv_path.is_file() or self.csv_path.stat().st_size == 0
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "iso_time": rec.iso_time,
                    "timestamp_str": rec.timestamp_str,
                    "bpm": f"{rec.bpm:.2f}",
                    "spo2": f"{rec.spo2:.1f}",
                    "luminance": f"{rec.luminance:.1f}",
                    "label": rec.label,
                }
            )

    def add_record(
        self,
        bpm: float,
        spo2: float,
        luminance: float = 0.0,
        label: str = "Manual",
        timestamp_str: Optional[str] = None,
    ) -> MeasurementRecord:
        now_dt = datetime.now()
        rec = MeasurementRecord(
            timestamp_str=timestamp_str or now_dt.strftime("%H:%M:%S"),
            iso_time=now_dt.isoformat(timespec="seconds"),
            bpm=float(bpm),
            spo2=float(spo2),
            luminance=float(luminance),
            label=label,
        )
        self.records.append(rec)
        if len(self.records) > self.max_memory_records:
            self.records.pop(0)
        self._append_csv_row(rec)
        return rec

    def maybe_record(
        self,
        now_ts: float,
        bpm: Optional[float],
        spo2: Optional[float],
        luminance: float = 0.0,
        label: str = "Auto",
    ) -> bool:
        if bpm is None or spo2 is None:
            return False
        if self._last_auto_ts is not None and (now_ts - self._last_auto_ts) < self.auto_interval_sec:
            return False
        self._last_auto_ts = float(now_ts)
        self.add_record(bpm=bpm, spo2=spo2, luminance=luminance, label=label)
        return True

    def clear(self) -> None:
        self.records.clear()
        self._last_auto_ts = None
        if self.csv_path.is_file():
            self.csv_path.unlink()

    def summary(self) -> Dict[str, float]:
        if not self.records:
            return {
                "count": 0,
                "avg_bpm": 0.0,
                "min_bpm": 0.0,
                "max_bpm": 0.0,
                "avg_spo2": 0.0,
                "min_spo2": 0.0,
                "max_spo2": 0.0,
            }
        bpms = [r.bpm for r in self.records]
        spo2s = [r.spo2 for r in self.records]
        return {
            "count": len(self.records),
            "avg_bpm": sum(bpms) / len(bpms),
            "min_bpm": min(bpms),
            "max_bpm": max(bpms),
            "avg_spo2": sum(spo2s) / len(spo2s),
            "min_spo2": min(spo2s),
            "max_spo2": max(spo2s),
        }
