import { FaceLandmarker, FilesetResolver, NormalizedLandmark } from '@mediapipe/tasks-vision';

export interface Point2D {
  x: number;
  y: number;
}

export interface FaceFrameExtraction {
  detected: boolean;
  frameRgbMean: [number, number, number];
  roiRgbMean: [number, number, number] | null;
  landmarks68: Point2D[];
  rotatedBox: [Point2D, Point2D, Point2D, Point2D] | null;
  roiPolygons: Point2D[][];
  tiltDeg: number;
}

// Clean anatomical skin polygons on MediaPipe 478 FaceMesh (excluding eyes, eyebrows, mouth)
const FOREHEAD_INDICES = [109, 10, 338, 297, 332, 282, 295, 285, 8, 55, 65, 52, 103, 67];
const LEFT_CHEEK_INDICES = [117, 118, 101, 36, 205, 187, 123];
const RIGHT_CHEEK_INDICES = [346, 347, 330, 266, 425, 411, 352];

// 68 canonical landmark indices mapped from MediaPipe FaceMesh matching Dlib's 0..67 topology
const DLIB_68_FROM_MEDIAPIPE: number[] = [
  // Jawline 0..16
  234, 93, 132, 58, 172, 136, 150, 149, 152, 378, 379, 365, 397, 288, 361, 323, 454,
  // Left eyebrow 17..21
  70, 63, 105, 66, 107,
  // Right eyebrow 22..26
  336, 296, 334, 293, 300,
  // Nose bridge 27..30 & lower nose 31..35
  168, 197, 5, 4, 75, 97, 2, 326, 305,
  // Left eye 36..41
  33, 160, 158, 133, 153, 144,
  // Right eye 42..47
  362, 385, 387, 263, 373, 380,
  // Outer mouth 48..59
  61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
  // Inner mouth 60..67
  78, 81, 13, 311, 308, 402, 14, 178,
];

function computeOrientedBoundingBox(
  pts: Point2D[],
  leftEye: Point2D,
  rightEye: Point2D
): { box: [Point2D, Point2D, Point2D, Point2D]; tiltDeg: number } {
  const angle = Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x);
  const cos = Math.cos(-angle);
  const sin = Math.sin(-angle);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (const p of pts) {
    const rx = p.x * cos - p.y * sin;
    const ry = p.x * sin + p.y * cos;
    if (rx < minX) minX = rx;
    if (rx > maxX) maxX = rx;
    if (ry < minY) minY = ry;
    if (ry > maxY) maxY = ry;
  }

  const padX = (maxX - minX) * 0.05;
  const padY = (maxY - minY) * 0.08;
  minX -= padX;
  maxX += padX;
  minY -= padY * 1.4;
  maxY += padY * 0.6;

  const invCos = Math.cos(angle);
  const invSin = Math.sin(angle);
  const unrot = (rx: number, ry: number): Point2D => ({
    x: rx * invCos - ry * invSin,
    y: rx * invSin + ry * invCos,
  });

  return {
    box: [unrot(minX, minY), unrot(maxX, minY), unrot(maxX, maxY), unrot(minX, maxY)],
    tiltDeg: (angle * 180) / Math.PI,
  };
}

export class FaceRoiExtractor {
  private landmarker: FaceLandmarker | null = null;
  private sampleCanvas: HTMLCanvasElement;
  private sampleCtx: CanvasRenderingContext2D;
  private readonly sampleW = 192;
  private readonly sampleH = 144;

  constructor() {
    this.sampleCanvas = document.createElement('canvas');
    this.sampleCanvas.width = this.sampleW;
    this.sampleCanvas.height = this.sampleH;
    const ctx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Không thể khởi tạo Canvas 2D để trích xuất tín hiệu quang học.');
    this.sampleCtx = ctx;
  }

  public async init(): Promise<void> {
    if (this.landmarker) return;
    const vision = await FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
    );
    this.landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
        delegate: 'GPU',
      },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    });
  }

  public processVideoFrame(video: HTMLVideoElement, timestampMs: number): FaceFrameExtraction {
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;

    this.sampleCtx.clearRect(0, 0, this.sampleW, this.sampleH);
    this.sampleCtx.drawImage(video, 0, 0, this.sampleW, this.sampleH);
    const fullData = this.sampleCtx.getImageData(0, 0, this.sampleW, this.sampleH).data;

    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    const totalPixels = this.sampleW * this.sampleH;
    for (let i = 0; i < fullData.length; i += 4) {
      sumR += fullData[i];
      sumG += fullData[i + 1];
      sumB += fullData[i + 2];
    }
    const frameRgbMean: [number, number, number] = [
      sumR / totalPixels,
      sumG / totalPixels,
      sumB / totalPixels,
    ];

    if (!this.landmarker) {
      return {
        detected: false,
        frameRgbMean,
        roiRgbMean: null,
        landmarks68: [],
        rotatedBox: null,
        roiPolygons: [],
        tiltDeg: 0,
      };
    }

    const det = this.landmarker.detectForVideo(video, timestampMs);
    if (!det.faceLandmarks || det.faceLandmarks.length === 0) {
      return {
        detected: false,
        frameRgbMean,
        roiRgbMean: null,
        landmarks68: [],
        rotatedBox: null,
        roiPolygons: [],
        tiltDeg: 0,
      };
    }

    const mesh: NormalizedLandmark[] = det.faceLandmarks[0];
    const toPixel = (lm: NormalizedLandmark): Point2D => ({ x: lm.x * vw, y: lm.y * vh });
    const landmarks68 = DLIB_68_FROM_MEDIAPIPE.map((idx) => toPixel(mesh[idx] ?? mesh[0]));

    const foreheadPoly = FOREHEAD_INDICES.map((idx) => toPixel(mesh[idx]));
    const leftCheekPoly = LEFT_CHEEK_INDICES.map((idx) => toPixel(mesh[idx]));
    const rightCheekPoly = RIGHT_CHEEK_INDICES.map((idx) => toPixel(mesh[idx]));
    const roiPolygons = [foreheadPoly, leftCheekPoly, rightCheekPoly];

    const { box, tiltDeg } = computeOrientedBoundingBox(
      landmarks68,
      landmarks68[36],
      landmarks68[45]
    );

    // Build clean skin ROI mask on sample canvas to average exact skin pixels without white glare
    this.sampleCtx.clearRect(0, 0, this.sampleW, this.sampleH);
    this.sampleCtx.save();
    this.sampleCtx.beginPath();
    for (const poly of roiPolygons) {
      poly.forEach((pt, idx) => {
        const sx = (pt.x / vw) * this.sampleW;
        const sy = (pt.y / vh) * this.sampleH;
        if (idx === 0) this.sampleCtx.moveTo(sx, sy);
        else this.sampleCtx.lineTo(sx, sy);
      });
      this.sampleCtx.closePath();
    }
    this.sampleCtx.clip();
    this.sampleCtx.drawImage(video, 0, 0, this.sampleW, this.sampleH);
    this.sampleCtx.restore();

    const roiData = this.sampleCtx.getImageData(0, 0, this.sampleW, this.sampleH).data;
    let rAcc = 0;
    let gAcc = 0;
    let bAcc = 0;
    let count = 0;

    for (let i = 0; i < roiData.length; i += 4) {
      const alpha = roiData[i + 3];
      if (alpha < 200) continue;
      const r = roiData[i];
      const g = roiData[i + 1];
      const b = roiData[i + 2];
      // Reject specular white glare (>= 252 across all channels)
      if (r >= 252 && g >= 252 && b >= 252) continue;
      rAcc += r;
      gAcc += g;
      bAcc += b;
      count++;
    }

    const roiRgbMean: [number, number, number] | null =
      count >= 12 ? [rAcc / count, gAcc / count, bAcc / count] : null;

    return {
      detected: roiRgbMean !== null,
      frameRgbMean,
      roiRgbMean,
      landmarks68,
      rotatedBox: box,
      roiPolygons,
      tiltDeg,
    };
  }
}
