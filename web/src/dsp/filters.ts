export interface Biquad {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

interface Complex {
  re: number;
  im: number;
}

function cAdd(a: Complex, b: Complex): Complex {
  return { re: a.re + b.re, im: a.im + b.im };
}

function cSub(a: Complex, b: Complex): Complex {
  return { re: a.re - b.re, im: a.im - b.im };
}

function cMul(a: Complex, b: Complex): Complex {
  return {
    re: a.re * b.re - a.im * b.im,
    im: a.re * b.im + a.im * b.re,
  };
}

function cDiv(a: Complex, b: Complex): Complex {
  const denom = b.re * b.re + b.im * b.im;
  return {
    re: (a.re * b.re + a.im * b.im) / denom,
    im: (a.im * b.re - a.re * b.im) / denom,
  };
}

function cSqrt(z: Complex): Complex {
  const r = Math.hypot(z.re, z.im);
  const re = Math.sqrt(0.5 * (r + z.re));
  const im = (z.im >= 0 ? 1 : -1) * Math.sqrt(Math.max(0, 0.5 * (r - z.re)));
  return { re, im };
}

function bilinearPole(s: Complex, fs: number): Complex {
  const twoFs = { re: 2 * fs, im: 0 };
  return cDiv(cAdd(twoFs, s), cSub(twoFs, s));
}

function butterworthPrototypePoles(order: number): Complex[] {
  const poles: Complex[] = [];
  for (let k = 1; k <= order; k++) {
    const theta = (Math.PI * (2 * k + order - 1)) / (2 * order);
    poles.push({ re: Math.cos(theta), im: Math.sin(theta) });
  }
  return poles;
}

/**
 * Design Nth-order (even N, default 4) Butterworth low-pass filter as cascaded biquad sections.
 */
export function designButterworthLowpass(order: number, fcHz: number, fsHz: number): Biquad[] {
  const wc = 2 * fsHz * Math.tan((Math.PI * fcHz) / fsHz);
  const sections: Biquad[] = [];
  const half = Math.floor(order / 2);

  for (let k = 1; k <= half; k++) {
    const theta = (Math.PI * (2 * k + order - 1)) / (2 * order);
    const sPole = { re: wc * Math.cos(theta), im: wc * Math.sin(theta) };
    const zPole = bilinearPole(sPole, fsHz);

    const a1 = -2 * zPole.re;
    const a2 = zPole.re * zPole.re + zPole.im * zPole.im;
    // Zeros at z = -1 => (1 + z^-1)^2; normalize DC gain (z = 1) to 1.0
    const gain = (1 + a1 + a2) / 4.0;
    sections.push({
      b0: gain,
      b1: 2 * gain,
      b2: gain,
      a1,
      a2,
    });
  }
  return sections;
}

/**
 * Design Nth-order Butterworth band-pass filter (2N total poles = N cascaded biquads),
 * matching scipy.signal.butter(order, [lowHz / nyq, highHz / nyq], btype='band').
 */
export function designButterworthBandpass(
  order: number,
  lowHz: number,
  highHz: number,
  fsHz: number
): Biquad[] {
  const w1 = 2 * fsHz * Math.tan((Math.PI * lowHz) / fsHz);
  const w2 = 2 * fsHz * Math.tan((Math.PI * highHz) / fsHz);
  const bw = w2 - w1;
  const w0Sq = w1 * w2;
  const wCenterRad = (2 * Math.PI * Math.sqrt(lowHz * highHz)) / fsHz;
  const zCenter: Complex = { re: Math.cos(-wCenterRad), im: Math.sin(-wCenterRad) };
  const zCenter2 = cMul(zCenter, zCenter);

  const proto = butterworthPrototypePoles(order);
  const upperHalfProto = proto.filter((p) => p.im > 0);
  const sections: Biquad[] = [];

  for (const pk of upperHalfProto) {
    // Lowpass-to-bandpass s-plane mapping: s^2 - (pk * bw)*s + w0^2 = 0
    const bTerm: Complex = { re: pk.re * bw, im: pk.im * bw };
    const disc = cSub(cMul(bTerm, bTerm), { re: 4 * w0Sq, im: 0 });
    const root = cSqrt(disc);
    const s1 = cMul({ re: 0.5, im: 0 }, cAdd(bTerm, root));
    const s2 = cMul({ re: 0.5, im: 0 }, cSub(bTerm, root));

    for (const sPole of [s1, s2]) {
      const zPole = bilinearPole(sPole, fsHz);
      const a1 = -2 * zPole.re;
      const a2 = zPole.re * zPole.re + zPole.im * zPole.im;

      // Each bandpass biquad has one zero at z = +1 and one zero at z = -1 => (1 - z^-2)
      const numAtCenter = cSub({ re: 1, im: 0 }, zCenter2);
      const denAtCenter = cAdd(
        cAdd({ re: 1, im: 0 }, cMul({ re: a1, im: 0 }, zCenter)),
        cMul({ re: a2, im: 0 }, zCenter2)
      );
      const hMag = Math.hypot(numAtCenter.re, numAtCenter.im) / Math.hypot(denAtCenter.re, denAtCenter.im);
      const g = 1.0 / (hMag + 1e-12);

      sections.push({
        b0: g,
        b1: 0,
        b2: -g,
        a1,
        a2,
      });
    }
  }
  return sections;
}

function applyBiquadForward(sec: Biquad, x: Float64Array): Float64Array {
  const n = x.length;
  const y = new Float64Array(n);
  // Steady-state step response initialization to suppress startup transient
  const dcGain = (sec.b0 + sec.b1 + sec.b2) / (1 + sec.a1 + sec.a2 + 1e-12);
  let x1 = x[0];
  let x2 = x[0];
  let y1 = x[0] * dcGain;
  let y2 = y1;

  for (let i = 0; i < n; i++) {
    const xi = x[i];
    const yi = sec.b0 * xi + sec.b1 * x1 + sec.b2 * x2 - sec.a1 * y1 - sec.a2 * y2;
    y[i] = yi;
    x2 = x1;
    x1 = xi;
    y2 = y1;
    y1 = yi;
  }
  return y;
}

function forwardSOS(sections: Biquad[], x: Float64Array): Float64Array {
  let cur = x;
  for (const sec of sections) {
    cur = applyBiquadForward(sec, cur);
  }
  return cur;
}

/**
 * Zero-phase forward-backward IIR filtering with odd-reflection endpoint padding (scipy.signal.filtfilt equivalent).
 */
export function filtfiltSOS(sections: Biquad[], input: Float64Array): Float64Array {
  const n = input.length;
  const padLen = Math.min(n - 2, Math.max(12, sections.length * 6));
  const padded = new Float64Array(n + 2 * padLen);

  const leftEdge = input[0];
  for (let i = 0; i < padLen; i++) {
    padded[i] = 2 * leftEdge - input[padLen - i];
  }
  padded.set(input, padLen);
  const rightEdge = input[n - 1];
  for (let i = 0; i < padLen; i++) {
    padded[padLen + n + i] = 2 * rightEdge - input[n - 2 - i];
  }

  const fwd = forwardSOS(sections, padded);
  const rev = new Float64Array(fwd.length);
  for (let i = 0; i < fwd.length; i++) {
    rev[i] = fwd[fwd.length - 1 - i];
  }
  const bwd = forwardSOS(sections, rev);

  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = bwd[bwd.length - 1 - (padLen + i)];
  }
  return out;
}

export function linearDetrend(x: Float64Array): Float64Array {
  const n = x.length;
  if (n < 2) return new Float64Array(x);
  const meanT = 0.5 * (n - 1);
  let meanX = 0;
  for (let i = 0; i < n; i++) meanX += x[i];
  meanX /= n;

  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dt = i - meanT;
    num += dt * (x[i] - meanX);
    den += dt * dt;
  }
  const slope = den > 0 ? num / den : 0;
  const intercept = meanX - slope * meanT;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = x[i] - (slope * i + intercept);
  }
  return out;
}

/**
 * In-place Radix-2 Cooley-Tukey real FFT returning magnitude spectrum for k = 0..nFft/2.
 */
export function rfftMagnitude(signal: Float64Array, nFft = 4096): { freqs: Float64Array; mags: Float64Array } & { bins: number } {
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const copyLen = Math.min(signal.length, nFft);
  for (let i = 0; i < copyLen; i++) re[i] = signal[i];

  // Bit-reversal permutation
  let j = 0;
  for (let i = 1; i < nFft; i++) {
    let bit = nFft >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
    }
  }

  for (let len = 2; len <= nFft; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;

    for (let i = 0; i < nFft; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let k = 0; k < half; k++) {
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + half] * wRe - im[i + k + half] * wIm;
        const vIm = re[i + k + half] * wIm + im[i + k + half] * wRe;

        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;

        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }

  const bins = (nFft >> 1) + 1;
  const mags = new Float64Array(bins);
  const freqs = new Float64Array(bins);
  for (let k = 0; k < bins; k++) {
    mags[k] = Math.hypot(re[k], im[k]);
    freqs[k] = k / nFft;
  }
  return { freqs, mags, bins };
}
