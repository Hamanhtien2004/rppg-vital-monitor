import { checkLightingQuality, VitalSignsProcessor } from './dsp/vitalSignsProcessor';
import { HistoryStore, recordsToCsv } from './history/historyStore';
import { drawFaceOverlay, drawPulseWaveform } from './ui/waveformRenderer';
import { FaceRoiExtractor } from './vision/faceRoiExtractor';

const videoEl = document.getElementById('webcam-video') as HTMLVideoElement;
const overlayCanvas = document.getElementById('overlay-canvas') as HTMLCanvasElement;
const waveformCanvas = document.getElementById('waveform-canvas') as HTMLCanvasElement;
const placeholderEl = document.getElementById('stage-placeholder') as HTMLDivElement;
const statusBannerEl = document.getElementById('status-banner') as HTMLDivElement;

const btnToggleCam = document.getElementById('btn-toggle-cam') as HTMLButtonElement;
const valBpmEl = document.getElementById('val-bpm') as HTMLDivElement;
const valSpo2El = document.getElementById('val-spo2') as HTMLDivElement;
const valQualityEl = document.getElementById('val-quality') as HTMLDivElement;
const badgeAwbEl = document.getElementById('badge-awb') as HTMLSpanElement;
const bufferBarEl = document.getElementById('buffer-bar') as HTMLDivElement;
const subTelemetryEl = document.getElementById('sub-telemetry') as HTMLDivElement;
const rorReadoutEl = document.getElementById('ror-readout') as HTMLSpanElement;

const historyTbody = document.getElementById('history-tbody') as HTMLTableSectionElement;
const historyEmptyEl = document.getElementById('history-empty') as HTMLDivElement;
const historyCountBadge = document.getElementById('history-count-badge') as HTMLSpanElement;
const sumCountEl = document.getElementById('sum-count') as HTMLElement;
const sumBpmEl = document.getElementById('sum-bpm') as HTMLElement;
const sumSpo2El = document.getElementById('sum-spo2') as HTMLElement;
const btnSaveNow = document.getElementById('btn-save-now') as HTMLButtonElement;
const btnExportCsv = document.getElementById('btn-export-csv') as HTMLButtonElement;
const btnClearHistory = document.getElementById('btn-clear-history') as HTMLButtonElement;

const selectCamera = document.getElementById('select-camera') as HTMLSelectElement;
const inputCalibA = document.getElementById('input-calib-a') as HTMLInputElement;
const inputCalibB = document.getElementById('input-calib-b') as HTMLInputElement;
const inputMinLum = document.getElementById('input-min-lum') as HTMLInputElement;
const inputMaxLum = document.getElementById('input-max-lum') as HTMLInputElement;
const chkLandmarks = document.getElementById('chk-landmarks') as HTMLInputElement;
const chkRoi = document.getElementById('chk-roi') as HTMLInputElement;
const btnResetCalib = document.getElementById('btn-reset-calib') as HTMLButtonElement;

const processor = new VitalSignsProcessor({ fs: 30.0, windowSeconds: 10.0, calibA: 100.0, calibB: 5.5 });
const historyStore = new HistoryStore(window.localStorage, 5.0);
const extractor = new FaceRoiExtractor();

let stream: MediaStream | null = null;
let rafId: number | null = null;
let isRunning = false;
let fpsEma = 30.0;
let prevFrameMs = 0;
let latestValidSample: { bpm: number; spo2: number; luminance: number; snr: number } | null = null;

function renderHistoryUI(): void {
  const records = historyStore.getRecords();
  const summary = historyStore.getSummary();

  historyCountBadge.textContent = String(summary.count);
  sumCountEl.textContent = String(summary.count);
  sumBpmEl.textContent = summary.count > 0 ? `${summary.avgBpm.toFixed(1)} BPM` : '-- BPM';
  sumSpo2El.textContent = summary.count > 0 ? `${summary.avgSpo2.toFixed(1)}%` : '-- %';

  historyTbody.innerHTML = '';
  if (records.length === 0) {
    historyEmptyEl.classList.remove('hidden');
    return;
  }
  historyEmptyEl.classList.add('hidden');

  for (const rec of records) {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${rec.displayTime}</td>
      <td class="td-bpm">${rec.bpm.toFixed(1)}</td>
      <td class="td-spo2">${rec.spo2.toFixed(1)}%</td>
      <td>Y=${rec.luminance} &bull; ${rec.mode}</td>
      <td><button type="button" class="btn-row-del" data-id="${rec.id}" aria-label="Xóa bản ghi ${rec.displayTime}">&times;</button></td>
    `;
    historyTbody.appendChild(tr);
  }
}

historyTbody.addEventListener('click', (ev) => {
  const target = (ev.target as HTMLElement).closest<HTMLButtonElement>('.btn-row-del');
  if (!target?.dataset.id) return;
  historyStore.removeRecord(target.dataset.id);
  renderHistoryUI();
});

btnSaveNow.addEventListener('click', () => {
  if (!latestValidSample) return;
  historyStore.addRecord({ ...latestValidSample, mode: 'Thủ công' });
  renderHistoryUI();
});

btnExportCsv.addEventListener('click', () => {
  const records = historyStore.getRecords();
  const csv = recordsToCsv(records);
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `lich_su_do_bpm_spo2_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
});

btnClearHistory.addEventListener('click', () => {
  historyStore.clear();
  renderHistoryUI();
});

// Accessible keyboard-navigable Tabs
const tabButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
const tabPanels = Array.from(document.querySelectorAll<HTMLElement>('[role="tabpanel"]'));

function activateTab(nextBtn: HTMLButtonElement, focus = false): void {
  const targetId = nextBtn.getAttribute('aria-controls');
  for (const btn of tabButtons) {
    const active = btn === nextBtn;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
    btn.tabIndex = active ? 0 : -1;
  }
  for (const panel of tabPanels) {
    panel.classList.toggle('hidden', panel.id !== targetId);
  }
  if (focus) nextBtn.focus();
}

tabButtons.forEach((btn, idx) => {
  btn.addEventListener('click', () => activateTab(btn));
  btn.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      const dir = e.key === 'ArrowRight' ? 1 : -1;
      const nextIdx = (idx + dir + tabButtons.length) % tabButtons.length;
      activateTab(tabButtons[nextIdx], true);
    }
  });
});

function syncCalibrationInputs(): void {
  const a = parseFloat(inputCalibA.value);
  const b = parseFloat(inputCalibB.value);
  if (!Number.isNaN(a)) processor.calibA = a;
  if (!Number.isNaN(b)) processor.calibB = b;
}

inputCalibA.addEventListener('change', syncCalibrationInputs);
inputCalibB.addEventListener('change', syncCalibrationInputs);
btnResetCalib.addEventListener('click', () => {
  inputCalibA.value = '100.0';
  inputCalibB.value = '5.5';
  inputMinLum.value = '80';
  inputMaxLum.value = '220';
  syncCalibrationInputs();
});

async function refreshCameraList(): Promise<void> {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cams = devices.filter((d) => d.kind === 'videoinput');
  if (cams.length === 0) return;
  const current = selectCamera.value;
  selectCamera.innerHTML = '';
  cams.forEach((cam, i) => {
    const opt = document.createElement('option');
    opt.value = cam.deviceId;
    opt.textContent = cam.label || `Camera ${i + 1}`;
    selectCamera.appendChild(opt);
  });
  if (current) selectCamera.value = current;
}

async function tryLockAutoWhiteBalance(videoTrack: MediaStreamTrack): Promise<boolean> {
  try {
    const caps = (videoTrack.getCapabilities?.() ?? {}) as Record<string, unknown>;
    const advanced: Record<string, unknown> = {};
    if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('manual')) {
      advanced.whiteBalanceMode = 'manual';
    }
    if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('manual')) {
      advanced.exposureMode = 'manual';
    }
    if (Object.keys(advanced).length > 0) {
      await videoTrack.applyConstraints({ advanced: [advanced as MediaTrackConstraintSet] });
      return true;
    }
  } catch {
    // Hardware/browser driver does not expose manual UVC controls
  }
  return false;
}

function showBanner(text: string | null, warn = false): void {
  if (!text) {
    statusBannerEl.classList.add('hidden');
    return;
  }
  statusBannerEl.textContent = text;
  statusBannerEl.classList.remove('hidden');
  statusBannerEl.classList.toggle('warn', warn);
}

function frameLoop(nowMs: number): void {
  if (!isRunning) return;

  if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
    if (overlayCanvas.width !== videoEl.videoWidth || overlayCanvas.height !== videoEl.videoHeight) {
      overlayCanvas.width = videoEl.videoWidth;
      overlayCanvas.height = videoEl.videoHeight;
    }

    if (prevFrameMs > 0) {
      const dt = Math.max(1, nowMs - prevFrameMs);
      fpsEma = 0.9 * fpsEma + 0.1 * (1000 / dt);
    }
    prevFrameMs = nowMs;

    const ext = extractor.processVideoFrame(videoEl, nowMs);
    const minLum = parseFloat(inputMinLum.value) || 80;
    const maxLum = parseFloat(inputMaxLum.value) || 220;
    const light = checkLightingQuality(
      ext.frameRgbMean[0],
      ext.frameRgbMean[1],
      ext.frameRgbMean[2],
      minLum,
      maxLum
    );

    if (!light.ok) {
      processor.reset();
      latestValidSample = null;
      btnSaveNow.disabled = true;
      drawFaceOverlay(overlayCanvas, { ...ext, detected: false }, false, false);
      showBanner(`Cảnh báo ánh sáng: ${light.reason ?? 'Điều chỉnh nguồn sáng trắng'}`, true);
      valQualityEl.textContent = light.reason ?? 'Ánh sáng không đạt';
      bufferBarEl.style.width = '0%';
    } else if (!ext.detected || !ext.roiRgbMean) {
      processor.reset();
      latestValidSample = null;
      btnSaveNow.disabled = true;
      drawFaceOverlay(overlayCanvas, ext, false, false);
      showBanner('Không phát hiện khuôn mặt — Hãy nhìn thẳng vào Camera', true);
      valQualityEl.textContent = 'Chưa thấy khuôn mặt';
      bufferBarEl.style.width = '0%';
    } else {
      drawFaceOverlay(overlayCanvas, ext, chkRoi.checked, chkLandmarks.checked);
      const nowSec = nowMs / 1000.0;
      processor.addSample(nowSec, ext.roiRgbMean);
      const vitals = processor.computeVitals();

      bufferBarEl.style.width = `${Math.round(vitals.bufferProgress * 100)}%`;
      drawPulseWaveform(waveformCanvas, vitals.waveform);
      rorReadoutEl.textContent = `RoR (Red/Blue): ${vitals.ror !== null ? vitals.ror.toFixed(3) : '--'}`;

      if (vitals.bpm === null || vitals.spo2 === null) {
        latestValidSample = null;
        btnSaveNow.disabled = true;
        const pct = Math.round(vitals.bufferProgress * 100);
        showBanner(`Calculating BPM & SpO2... (${pct}%)`, false);
        valQualityEl.textContent = pct < 100 ? `Đang nạp tín hiệu (${pct}%)` : 'Đang ổn định phổ SNR...';
      } else {
        showBanner(null);
        valBpmEl.textContent = vitals.bpm.toFixed(2);
        valSpo2El.textContent = `${vitals.spo2.toFixed(1)}%`;
        valQualityEl.textContent = 'Tín hiệu quang học ổn định';
        latestValidSample = {
          bpm: vitals.bpm,
          spo2: vitals.spo2,
          luminance: light.luminance,
          snr: vitals.snr,
        };
        btnSaveNow.disabled = false;

        if (historyStore.maybeAutoRecord(nowSec, latestValidSample)) {
          renderHistoryUI();
        }
      }

      subTelemetryEl.textContent = `Độ sáng Y: ${Math.round(light.luminance)} | SNR: ${(vitals.snr * 100).toFixed(0)}% | FPS: ${fpsEma.toFixed(1)}`;
    }
  }

  rafId = requestAnimationFrame(frameLoop);
}

async function startMonitoring(): Promise<void> {
  btnToggleCam.disabled = true;
  valQualityEl.textContent = 'Đang tải mô hình AI 68/478 điểm mốc...';
  try {
    await extractor.init();
    const deviceId = selectCamera.value;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        deviceId: deviceId ? { exact: deviceId } : undefined,
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, min: 24 },
        facingMode: 'user',
      },
    });

    videoEl.srcObject = stream;
    await videoEl.play();
    await refreshCameraList();

    const track = stream.getVideoTracks()[0];
    const locked = track ? await tryLockAutoWhiteBalance(track) : false;
    badgeAwbEl.textContent = locked ? 'AWB: LOCKED' : 'AWB: GIÁM SÁT Y/B';

    processor.reset();
    placeholderEl.classList.add('hidden');
    isRunning = true;
    prevFrameMs = 0;
    btnToggleCam.textContent = 'Dừng Camera';
    btnToggleCam.classList.remove('btn-primary');
    btnToggleCam.classList.add('btn-stop');
    rafId = requestAnimationFrame(frameLoop);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    valQualityEl.textContent = 'Không thể mở Camera';
    showBanner(`Lỗi truy cập Camera: ${msg}`, true);
  } finally {
    btnToggleCam.disabled = false;
  }
}

function stopMonitoring(): void {
  isRunning = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  videoEl.srcObject = null;
  processor.reset();
  latestValidSample = null;
  btnSaveNow.disabled = true;
  placeholderEl.classList.remove('hidden');
  showBanner(null);
  badgeAwbEl.textContent = 'AWB: CHỜ';
  valQualityEl.textContent = 'Đã dừng Camera';
  bufferBarEl.style.width = '0%';
  btnToggleCam.textContent = 'Bắt đầu đo Camera';
  btnToggleCam.classList.add('btn-primary');
  btnToggleCam.classList.remove('btn-stop');
}

btnToggleCam.addEventListener('click', () => {
  if (isRunning) stopMonitoring();
  else void startMonitoring();
});

selectCamera.addEventListener('change', () => {
  if (isRunning) {
    stopMonitoring();
    void startMonitoring();
  }
});

renderHistoryUI();
drawPulseWaveform(waveformCanvas, []);
void refreshCameraList();
