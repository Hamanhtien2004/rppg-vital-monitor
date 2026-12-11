import { FaceFrameExtraction } from '../vision/faceRoiExtractor';

export function drawFaceOverlay(
  canvas: HTMLCanvasElement,
  extraction: FaceFrameExtraction,
  showRoiPolygons: boolean,
  showLandmarks: boolean
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!extraction.detected) return;

  if (showRoiPolygons) {
    ctx.save();
    ctx.fillStyle = 'rgba(16, 185, 129, 0.16)';
    ctx.strokeStyle = 'rgba(52, 211, 153, 0.65)';
    ctx.lineWidth = 1.25;
    for (const poly of extraction.roiPolygons) {
      ctx.beginPath();
      poly.forEach((pt, idx) => {
        if (idx === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  if (extraction.rotatedBox) {
    ctx.save();
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    extraction.rotatedBox.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
  }

  if (showLandmarks) {
    ctx.save();
    ctx.fillStyle = '#ef4444';
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    extraction.landmarks68.forEach((pt, idx) => {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 2.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText(String(idx), pt.x + 3, pt.y - 3);
    });
    ctx.restore();
  }
}

export function drawPulseWaveform(canvas: HTMLCanvasElement, waveform: number[]): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;

  ctx.fillStyle = '#0c131b';
  ctx.fillRect(0, 0, w, h);

  // Subtle clinical oscilloscope grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.11)';
  ctx.lineWidth = 1;
  const gridStep = 24;
  ctx.beginPath();
  for (let x = gridStep; x < w; x += gridStep) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = gridStep; y < h; y += gridStep) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  if (waveform.length < 4) {
    ctx.fillStyle = '#64748b';
    ctx.font = '12px system-ui, -apple-system, sans-serif';
    ctx.fillText('Đang thu nhận sóng mạch quang học POS (0.75 – 3.0 Hz)...', 16, h / 2 + 4);
    return;
  }

  ctx.save();
  ctx.strokeStyle = '#10b981';
  ctx.lineWidth = 2;
  ctx.beginPath();
  const midY = h * 0.5;
  const scaleY = h * 0.16;
  for (let i = 0; i < waveform.length; i++) {
    const x = (i / (waveform.length - 1)) * (w - 16) + 8;
    const y = midY - waveform[i] * scaleY;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}
