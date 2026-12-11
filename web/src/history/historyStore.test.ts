import { describe, expect, it } from 'vitest';
import { HistoryStore, recordsToCsv } from './historyStore';

class MemoryStorage {
  private map = new Map<string, string>();
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  setItem(key: string, val: string): void {
    this.map.set(key, val);
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
}

describe('HistoryStore (Measurement History Tab persistence & CSV export)', () => {
  it('throttles auto-records, persists manual records, computes stats, and exports CSV', () => {
    const storage = new MemoryStorage();
    const store = new HistoryStore(storage, 5.0);

    expect(store.maybeAutoRecord(10.0, { bpm: 74.2, spo2: 98.1, luminance: 140, snr: 0.72 })).toBe(true);
    expect(store.maybeAutoRecord(12.0, { bpm: 75.0, spo2: 98.0, luminance: 141, snr: 0.75 })).toBe(false);
    store.addRecord({ bpm: 78.8, spo2: 97.3, luminance: 142, snr: 0.80, mode: 'Thủ công' });

    expect(store.getRecords().length).toBe(2);

    // Reload from same storage to confirm persistence
    const reloaded = new HistoryStore(storage, 5.0);
    expect(reloaded.getRecords().length).toBe(2);
    const stats = reloaded.getSummary();
    expect(stats.count).toBe(2);
    expect(stats.avgBpm).toBeCloseTo(76.5, 1);
    expect(stats.avgSpo2).toBeCloseTo(97.7, 1);

    const csv = recordsToCsv(reloaded.getRecords());
    expect(csv).toContain('Thời gian,BPM,SpO2 (%),Độ sáng Y,SNR,Chế độ');
    expect(csv).toContain('78.80');
    expect(csv).toContain('97.3');

    reloaded.clear();
    expect(reloaded.getRecords().length).toBe(0);
  });
});
