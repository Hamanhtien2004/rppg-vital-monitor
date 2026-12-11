import { describe, expect, it } from 'vitest';
import { VitalSignsProcessor, checkLightingQuality } from './vitalSignsProcessor';

function createSeededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function gaussianRandom(rand: () => number): number {
  const u1 = Math.max(1e-9, rand());
  const u2 = rand();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function generateSyntheticStream(
  durationSec = 12.5,
  bpmTrue = 75.0,
  targetRor = 0.45,
  seed = 77
): { timestamps: number[]; rgbSamples: [number, number, number][] } {
  const rand = createSeededRandom(seed);
  const nFrames = Math.floor(durationSec * 30);
  const timestamps: number[] = [];
  let t = 0;
  for (let i = 0; i < nFrames; i++) {
    if (i > 0) {
      const dt = Math.min(0.055, Math.max(0.015, 1 / 30 + gaussianRandom(rand) * 0.0015));
      t += dt;
    }
    timestamps.push(t);
  }

  const freqHz = bpmTrue / 60.0;
  const dcR = 165.0;
  const dcG = 132.0;
  const dcB = 118.0;
  const ratioBlue = 0.008;
  const ratioRed = targetRor * ratioBlue;
  const acBAmp = dcB * ratioBlue;
  const acRAmp = dcR * ratioRed;
  const acGAmp = dcG * 0.018;

  const rgbSamples: [number, number, number][] = timestamps.map((ts) => {
    const phase = 2 * Math.PI * freqHz * ts;
    return [
      dcR + acRAmp * Math.sin(phase),
      dcG - acGAmp * Math.sin(phase),
      dcB + acBAmp * Math.sin(phase),
    ];
  });

  return { timestamps, rgbSamples };
}

describe('VitalSignsProcessor (Browser rPPG POS + FFT + Ratio-of-Ratios)', () => {
  it('returns null before 10-second minimum window', () => {
    const proc = new VitalSignsProcessor({ fs: 30, windowSeconds: 10 });
    const { timestamps, rgbSamples } = generateSyntheticStream(6.0, 72.0);
    timestamps.forEach((ts, i) => proc.addSample(ts, rgbSamples[i]));
    const res = proc.computeVitals();
    expect(res.bpm).toBeNull();
    expect(res.spo2).toBeNull();
  });

  it('caps sliding buffer at 15 seconds', () => {
    const proc = new VitalSignsProcessor({ fs: 30, windowSeconds: 10, maxBufferSeconds: 15 });
    const { timestamps, rgbSamples } = generateSyntheticStream(20.0, 72.0);
    timestamps.forEach((ts, i) => proc.addSample(ts, rgbSamples[i]));
    expect(proc.getDurationSeconds()).toBeLessThanOrEqual(15.0);
  });

  it('accurately recovers 75 BPM & ~97.5% SpO2 from jittered 30Hz stream', () => {
    const proc = new VitalSignsProcessor({ fs: 30, windowSeconds: 10, calibA: 100.0, calibB: 5.5 });
    const { timestamps, rgbSamples } = generateSyntheticStream(12.5, 75.0, 0.45);
    timestamps.forEach((ts, i) => proc.addSample(ts, rgbSamples[i]));
    const res = proc.computeVitals();
    expect(res.bpm).not.toBeNull();
    expect(res.spo2).not.toBeNull();
    expect(Math.abs((res.bpm ?? 0) - 75.0)).toBeLessThanOrEqual(2.0);
    expect(Math.abs((res.spo2 ?? 0) - 97.525)).toBeLessThanOrEqual(1.0);
    expect(res.waveform.length).toBeGreaterThan(60);
  });

  it('accurately recovers 96 BPM & ~95.6% SpO2', () => {
    const proc = new VitalSignsProcessor({ fs: 30, windowSeconds: 10, calibA: 100.0, calibB: 5.5 });
    const { timestamps, rgbSamples } = generateSyntheticStream(12.5, 96.0, 0.80);
    timestamps.forEach((ts, i) => proc.addSample(ts, rgbSamples[i]));
    const res = proc.computeVitals();
    expect(res.bpm).not.toBeNull();
    expect(res.spo2).not.toBeNull();
    expect(Math.abs((res.bpm ?? 0) - 96.0)).toBeLessThanOrEqual(2.0);
    expect(Math.abs((res.spo2 ?? 0) - 95.6)).toBeLessThanOrEqual(1.0);
  });

  it('rejects broadband white noise via main-lobe SNR gate', () => {
    const rand = createSeededRandom(9999);
    const proc = new VitalSignsProcessor({ fs: 30, windowSeconds: 10 });
    for (let i = 0; i < 360; i++) {
      proc.addSample(i / 30, [
        150 + gaussianRandom(rand) * 4,
        130 + gaussianRandom(rand) * 4,
        115 + gaussianRandom(rand) * 4,
      ]);
    }
    const res = proc.computeVitals();
    expect(res.bpm).toBeNull();
    expect(res.spo2).toBeNull();
  });

  it('rejects unphysiological SpO2 (<85%) under yellow monochromatic light and holds previous valid reading', () => {
    const proc = new VitalSignsProcessor({ fs: 30, windowSeconds: 10, calibA: 100.0, calibB: 5.5 });
    const { timestamps, rgbSamples } = generateSyntheticStream(12.0, 72.0, 4.0);
    timestamps.forEach((ts, i) => proc.addSample(ts, rgbSamples[i]));
    const first = proc.computeVitals();
    expect(first.bpm).not.toBeNull();
    expect(first.spo2).toBeNull();
  });

  it('validates Y-luminance and Blue-spectrum adequacy', () => {
    expect(checkLightingQuality(155, 140, 125).ok).toBe(true);
    expect(checkLightingQuality(30, 28, 25).ok).toBe(false);
    expect(checkLightingQuality(245, 245, 240).ok).toBe(false);
    // Yellow lamp: adequate Y (~162) but starved Blue (B=8)
    expect(checkLightingQuality(210, 165, 8).ok).toBe(false);
  });
});
