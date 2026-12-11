export interface StorageAdapter {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface HistoryRecord {
  id: string;
  isoTime: string;
  displayTime: string;
  bpm: number;
  spo2: number;
  luminance: number;
  snr: number;
  mode: 'Tự động' | 'Thủ công';
}

export interface HistorySummary {
  count: number;
  avgBpm: number;
  minBpm: number;
  maxBpm: number;
  avgSpo2: number;
  minSpo2: number;
  maxSpo2: number;
}

const STORAGE_KEY = 'rppg_vital_history_v2';

export class HistoryStore {
  private records: HistoryRecord[] = [];
  private lastAutoSec: number | null = null;
  private storage: StorageAdapter;
  private autoIntervalSec: number;
  private maxRecords: number;

  constructor(storage: StorageAdapter = window.localStorage, autoIntervalSec = 5.0, maxRecords = 200) {
    this.storage = storage;
    this.autoIntervalSec = autoIntervalSec;
    this.maxRecords = maxRecords;
    this.load();
  }

  private load(): void {
    try {
      const raw = this.storage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        this.records = parsed;
      }
    } catch {
      this.records = [];
    }
  }

  private save(): void {
    try {
      this.storage.setItem(STORAGE_KEY, JSON.stringify(this.records));
    } catch {
      // Ignore quota errors in restricted browsing modes
    }
  }

  public getRecords(): HistoryRecord[] {
    return [...this.records];
  }

  public addRecord(input: {
    bpm: number;
    spo2: number;
    luminance: number;
    snr: number;
    mode?: 'Tự động' | 'Thủ công';
  }): HistoryRecord {
    const now = new Date();
    const rec: HistoryRecord = {
      id: `${now.getTime()}-${Math.random().toString(36).slice(2, 7)}`,
      isoTime: now.toISOString(),
      displayTime: now.toLocaleTimeString('vi-VN', { hour12: false }),
      bpm: Number(input.bpm.toFixed(2)),
      spo2: Number(input.spo2.toFixed(1)),
      luminance: Math.round(input.luminance),
      snr: Number(input.snr.toFixed(2)),
      mode: input.mode ?? 'Thủ công',
    };
    this.records.unshift(rec);
    if (this.records.length > this.maxRecords) {
      this.records.length = this.maxRecords;
    }
    this.save();
    return rec;
  }

  public maybeAutoRecord(
    nowSec: number,
    input: { bpm: number | null; spo2: number | null; luminance: number; snr: number }
  ): boolean {
    if (input.bpm === null || input.spo2 === null) return false;
    if (this.lastAutoSec !== null && nowSec - this.lastAutoSec < this.autoIntervalSec) {
      return false;
    }
    this.lastAutoSec = nowSec;
    this.addRecord({
      bpm: input.bpm,
      spo2: input.spo2,
      luminance: input.luminance,
      snr: input.snr,
      mode: 'Tự động',
    });
    return true;
  }

  public removeRecord(id: string): void {
    this.records = this.records.filter((r) => r.id !== id);
    this.save();
  }

  public clear(): void {
    this.records = [];
    this.lastAutoSec = null;
    this.storage.removeItem(STORAGE_KEY);
  }

  public getSummary(): HistorySummary {
    if (this.records.length === 0) {
      return { count: 0, avgBpm: 0, minBpm: 0, maxBpm: 0, avgSpo2: 0, minSpo2: 0, maxSpo2: 0 };
    }
    const bpms = this.records.map((r) => r.bpm);
    const spo2s = this.records.map((r) => r.spo2);
    const sumBpm = bpms.reduce((a, b) => a + b, 0);
    const sumSpo2 = spo2s.reduce((a, b) => a + b, 0);
    return {
      count: this.records.length,
      avgBpm: sumBpm / bpms.length,
      minBpm: Math.min(...bpms),
      maxBpm: Math.max(...bpms),
      avgSpo2: sumSpo2 / spo2s.length,
      minSpo2: Math.min(...spo2s),
      maxSpo2: Math.max(...spo2s),
    };
  }
}

export function recordsToCsv(records: HistoryRecord[]): string {
  const header = 'Thời gian,BPM,SpO2 (%),Độ sáng Y,SNR,Chế độ,Thời điểm ISO';
  const rows = records.map(
    (r) => `${r.displayTime},${r.bpm.toFixed(2)},${r.spo2.toFixed(1)},${r.luminance},${r.snr.toFixed(2)},${r.mode},${r.isoTime}`
  );
  // Prepend UTF-8 BOM so Microsoft Excel renders Vietnamese headers accurately
  return `\uFEFF${[header, ...rows].join('\r\n')}`;
}
