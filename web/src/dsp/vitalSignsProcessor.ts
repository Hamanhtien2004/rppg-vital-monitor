import {
  Biquad,
  designButterworthBandpass,
  designButterworthLowpass,
  filtfiltSOS,
  linearDetrend,
  rfftMagnitude,
} from './filters';

export interface ProcessorOptions {
  fs?: number;
  windowSeconds?: number;
  maxBufferSeconds?: number;
  lowHz?: number;
  highHz?: number;
  calibA?: number;
  calibB?: number;
  minSnrRatio?: number;
  peakLobeHalfWidthHz?: number;
}

export interface VitalSignsResult {
  bpm: number | null;
  spo2: number | null;
  snr: number;
  ror: number | null;
  bufferProgress: number;
  waveform: number[];
}

export interface LightingCheckResult {
  ok: boolean;
  luminance: number;
  reason?: string;
}

export function checkLightingQuality(
  meanR: number,
  meanG: number,
  meanB: number,
  minLum = 80.0,
  maxLum = 220.0
): LightingCheckResult {
  // ITU-R BT.601 Y-channel luminance matching OpenCV BGR2YCrCb
  const luminance = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB;
  if (luminance < minLum) {
    return { ok: false, luminance, reason: `Thiếu sáng (Y=${Math.round(luminance)} < ${minLum})` };
  }
  if (luminance > maxLum) {
    return { ok: false, luminance, reason: `Chói sáng quá mức (Y=${Math.round(luminance)} > ${maxLum})` };
  }
  const blueRatio = meanB / (meanR + 1e-8);
  if (meanB < 20.0 || blueRatio < 0.18) {
    return {
      ok: false,
      luminance,
      reason: 'Ánh đèn vàng thiếu phổ Xanh dương (không an toàn cho SpO2)',
    };
  }
  return { ok: true, luminance };
}

function interpUniform(evenTimes: Float64Array, srcTimes: number[], srcVals: number[]): Float64Array {
  const out = new Float64Array(evenTimes.length);
  let j = 0;
  const maxIdx = srcTimes.length - 1;
  for (let i = 0; i < evenTimes.length; i++) {
    const t = evenTimes[i];
    while (j < maxIdx - 1 && srcTimes[j + 1] < t) {
      j++;
    }
    const t0 = srcTimes[j];
    const t1 = srcTimes[j + 1];
    const v0 = srcVals[j];
    const v1 = srcVals[j + 1];
    const alpha = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
    out[i] = v0 + alpha * (v1 - v0);
  }
  return out;
}

function meanOf(arr: Float64Array): number {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i];
  return arr.length > 0 ? s / arr.length : 0;
}

function stdOf(arr: Float64Array): number {
  const m = meanOf(arr);
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    s += d * d;
  }
  return arr.length > 0 ? Math.sqrt(s / arr.length) : 0;
}

function rmsOf(arr: Float64Array): number {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  return arr.length > 0 ? Math.sqrt(s / arr.length) : 0;
}

export class VitalSignsProcessor {
  public fs: number;
  public windowSeconds: number;
  public maxBufferSeconds: number;
  public lowHz: number;
  public highHz: number;
  public calibA: number;
  public calibB: number;
  public minSnrRatio: number;
  public peakLobeHalfWidthHz: number;

  private times: number[] = [];
  private rBuf: number[] = [];
  private gBuf: number[] = [];
  private bBuf: number[] = [];
  private bpmHistory: number[] = [];
  private spo2History: number[] = [];

  private bandpassSOS: Biquad[];
  private lowpassSOS: Biquad[];

  constructor(opts: ProcessorOptions = {}) {
    this.fs = opts.fs ?? 30.0;
    this.windowSeconds = opts.windowSeconds ?? 10.0;
    this.maxBufferSeconds = opts.maxBufferSeconds ?? 15.0;
    this.lowHz = opts.lowHz ?? 0.75;
    this.highHz = opts.highHz ?? 3.0;
    this.calibA = opts.calibA ?? 100.0;
    this.calibB = opts.calibB ?? 5.5;
    this.minSnrRatio = opts.minSnrRatio ?? 0.42;
    this.peakLobeHalfWidthHz = opts.peakLobeHalfWidthHz ?? 0.10;

    this.bandpassSOS = designButterworthBandpass(4, this.lowHz, this.highHz, this.fs);
    this.lowpassSOS = designButterworthLowpass(4, 0.5, this.fs);
  }

  public addSample(timestampSec: number, rgbMean: [number, number, number]): void {
    this.times.push(timestampSec);
    this.rBuf.push(rgbMean[0]);
    this.gBuf.push(rgbMean[1]);
    this.bBuf.push(rgbMean[2]);

    while (this.times.length > 1 && this.times[this.times.length - 1] - this.times[0] > this.maxBufferSeconds) {
      this.times.shift();
      this.rBuf.shift();
      this.gBuf.shift();
      this.bBuf.shift();
    }
  }

  public reset(): void {
    this.times = [];
    this.rBuf = [];
    this.gBuf = [];
    this.bBuf = [];
    this.bpmHistory = [];
    this.spo2History = [];
  }

  public getDurationSeconds(): number {
    if (this.times.length < 2) return 0;
    return this.times[this.times.length - 1] - this.times[0];
  }

  public getBufferProgress(): number {
    if (this.windowSeconds <= 0) return 1;
    return Math.min(1, Math.max(0, this.getDurationSeconds() / this.windowSeconds));
  }

  public computeVitals(): VitalSignsResult {
    const progress = this.getBufferProgress();
    const duration = this.getDurationSeconds();
    if (this.times.length < 2 || duration < this.windowSeconds) {
      return { bpm: null, spo2: null, snr: 0, ror: null, bufferProgress: progress, waveform: [] };
    }

    const numSamples = Math.floor(duration * this.fs);
    if (numSamples < 64) {
      return { bpm: null, spo2: null, snr: 0, ror: null, bufferProgress: progress, waveform: [] };
    }

    const evenTimes = new Float64Array(numSamples);
    const tStart = this.times[0];
    const step = duration / (numSamples - 1);
    for (let i = 0; i < numSamples; i++) {
      evenTimes[i] = tStart + i * step;
    }

    const rInterp = interpUniform(evenTimes, this.times, this.rBuf);
    const gInterp = interpUniform(evenTimes, this.times, this.gBuf);
    const bInterp = interpUniform(evenTimes, this.times, this.bBuf);

    // ==================== BRANCH 1: HEART RATE (POS + Butterworth + 4096-pt FFT) ====================
    const rMean = meanOf(rInterp) + 1e-8;
    const gMean = meanOf(gInterp) + 1e-8;
    const bMean = meanOf(bInterp) + 1e-8;

    const s1 = new Float64Array(numSamples);
    const s2 = new Float64Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      const rn = rInterp[i] / rMean - 1.0;
      const gn = gInterp[i] / gMean - 1.0;
      const bn = bInterp[i] / bMean - 1.0;
      s1[i] = gn - bn;
      s2[i] = gn + bn - 2.0 * rn;
    }
    const alpha = stdOf(s1) / (stdOf(s2) + 1e-8);
    const pulse = new Float64Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      pulse[i] = s1[i] + alpha * s2[i];
    }

    const filteredPulse = filtfiltSOS(this.bandpassSOS, linearDetrend(pulse));

    // Extract recent ~5s normalized waveform for live oscilloscope display
    const waveLen = Math.min(numSamples, Math.floor(5 * this.fs));
    const waveSlice = filteredPulse.subarray(numSamples - waveLen);
    const waveStd = stdOf(waveSlice) + 1e-8;
    const waveform = Array.from(waveSlice, (v) => Math.max(-3, Math.min(3, v / waveStd)));

    const windowed = new Float64Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      const hamming = 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (numSamples - 1));
      windowed[i] = filteredPulse[i] * hamming;
    }

    const nFft = 4096;
    const { freqs, mags, bins } = rfftMagnitude(windowed, nFft);
    const validIndices: number[] = [];
    let peakBin = -1;
    let peakMag = -1;
    let totalPower = 1e-8;

    for (let k = 0; k < bins; k++) {
      const fHz = freqs[k] * this.fs;
      if (fHz >= this.lowHz && fHz <= this.highHz) {
        validIndices.push(k);
        const p = mags[k] * mags[k];
        totalPower += p;
        if (mags[k] > peakMag) {
          peakMag = mags[k];
          peakBin = k;
        }
      }
    }

    if (peakBin < 0) {
      return { bpm: null, spo2: null, snr: 0, ror: null, bufferProgress: progress, waveform };
    }

    const peakFreqHz = freqs[peakBin] * this.fs;
    let lobePower = 0;
    for (const k of validIndices) {
      const fHz = freqs[k] * this.fs;
      if (Math.abs(fHz - peakFreqHz) <= this.peakLobeHalfWidthHz) {
        lobePower += mags[k] * mags[k];
      }
    }
    const snrRatio = lobePower / totalPower;
    if (snrRatio < this.minSnrRatio) {
      return { bpm: null, spo2: null, snr: snrRatio, ror: null, bufferProgress: progress, waveform };
    }

    const rawBpm = peakFreqHz * 60.0;
    this.bpmHistory.push(rawBpm);
    if (this.bpmHistory.length > 8) this.bpmHistory.shift();
    const smoothBpm = this.bpmHistory.reduce((a, b) => a + b, 0) / this.bpmHistory.length;

    // ==================== BRANCH 2: SpO2 (Red/Blue AC/DC Ratio-of-Ratios) ====================
    const dcRed = meanOf(filtfiltSOS(this.lowpassSOS, rInterp));
    const dcBlue = meanOf(filtfiltSOS(this.lowpassSOS, bInterp));

    const acRedRms = rmsOf(filtfiltSOS(this.bandpassSOS, linearDetrend(rInterp)));
    const acBlueRms = rmsOf(filtfiltSOS(this.bandpassSOS, linearDetrend(bInterp)));

    let smoothSpo2: number | null = null;
    let rorVal: number | null = null;

    if (dcRed > 1.0 && dcBlue > 1.0 && acBlueRms > 1e-6) {
      const ratioRed = acRedRms / dcRed;
      const ratioBlue = acBlueRms / dcBlue;
      rorVal = ratioRed / (ratioBlue + 1e-8);

      const rawSpo2 = this.calibA - this.calibB * rorVal;
      if (rawSpo2 >= 85.0 && rawSpo2 <= 100.0) {
        const clamped = Math.min(99.9, Math.max(90.0, rawSpo2));
        this.spo2History.push(clamped);
        if (this.spo2History.length > 10) this.spo2History.shift();
        smoothSpo2 = this.spo2History.reduce((a, b) => a + b, 0) / this.spo2History.length;
      } else if (this.spo2History.length > 0) {
        smoothSpo2 = this.spo2History.reduce((a, b) => a + b, 0) / this.spo2History.length;
      }
    } else if (this.spo2History.length > 0) {
      smoothSpo2 = this.spo2History.reduce((a, b) => a + b, 0) / this.spo2History.length;
    }

    return {
      bpm: smoothBpm,
      spo2: smoothSpo2,
      snr: snrRatio,
      ror: rorVal,
      bufferProgress: progress,
      waveform,
    };
  }
}
