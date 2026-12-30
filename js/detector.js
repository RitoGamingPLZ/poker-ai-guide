/**
 * Client-side on-device playing card detector powered by YOLO11n ONNX + onnxruntime-web WASM.
 *
 * Pure helper functions (parseCardCode, iou, computeTop3Probabilities, decodeYoloOutput)
 * are kept free of DOM / ORT imports so they can be unit-tested directly in Node.
 */

import { normalizeCardCode } from './cardRenderer.js';

const DEFAULT_MODEL_URL = './model/cards-yolo11n.onnx';
const DEFAULT_CLASSES_URL = './model/classes.json';
const CONF_FLOOR = 0.08;
const NMS_IOU_THRESHOLD = 0.45;
const MAX_CLUSTERS = 10;

let ortPromise = null;
let sessionPromise = null;
let classesMeta = null;

export function parseCardCode(rawCode) {
  return normalizeCardCode(rawCode);
}

export function iou(boxA, boxB) {
  const ix1 = Math.max(boxA.x1, boxB.x1);
  const iy1 = Math.max(boxA.y1, boxB.y1);
  const ix2 = Math.min(boxA.x2, boxB.x2);
  const iy2 = Math.min(boxA.y2, boxB.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const areaA = Math.max(0, boxA.x2 - boxA.x1) * Math.max(0, boxA.y2 - boxA.y1);
  const areaB = Math.max(0, boxB.x2 - boxB.x1) * Math.max(0, boxB.y2 - boxB.y1);
  return inter / (areaA + areaB - inter + 1e-6);
}

/**
 * Convert raw 52-class confidence vector into Top-K integer probabilities summing to <= 100%.
 * Never fabricates cards: always uses real ranked neural network class scores.
 */
export function computeTopProbabilities(classScores, classes, topK = 3) {
  const ranked = [];
  for (let i = 0; i < classes.length; i++) {
    const score = Number(classScores[i]) || 0;
    ranked.push({ index: i, code: classes[i], rawScore: score });
  }
  ranked.sort((a, b) => b.rawScore - a.rawScore);

  const slice = ranked.slice(0, Math.min(topK, ranked.length));
  if (slice.length === 0) return [];

  // Use a gentle floor only for visual comparison when raw runner-ups are tiny positive values
  const scores = slice.map((item) => Math.max(0, item.rawScore));
  const sum = scores.reduce((acc, v) => acc + v, 0);

  let percents;
  if (sum <= 0) {
    percents = slice.map(() => 0);
  } else if (sum <= 1.0 && slice[0].rawScore <= 1.0 && scores.filter((s) => s > 0.01).length <= 1 && slice[0].rawScore >= 0.08) {
    // High-certainty single spike: preserve top-1's honest confidence while keeping sum <= 100
    const p0 = Math.min(99, Math.round(slice[0].rawScore * 100));
    const remBudget = 100 - p0;
    const tailSum = scores.slice(1).reduce((a, b) => a + b, 0);
    if (tailSum > 0) {
      percents = [p0];
      let used = p0;
      for (let i = 1; i < scores.length; i++) {
        const share = Math.round((scores[i] / tailSum) * remBudget);
        const clamped = Math.max(0, Math.min(100 - used, share));
        percents.push(clamped);
        used += clamped;
      }
    } else {
      percents = slice.map((_, idx) => (idx === 0 ? p0 : 0));
    }
  } else {
    // Proportional normalization across top-K so realistic partial-card ambiguity sums neatly to <= 100%
    const exact = scores.map((s) => (s / sum) * 100);
    percents = exact.map((e) => Math.floor(e));
    let remainder = 100 - percents.reduce((a, b) => a + b, 0);
    const byFrac = exact
      .map((e, i) => ({ i, frac: e - Math.floor(e) }))
      .sort((a, b) => b.frac - a.frac);
    for (let k = 0; k < byFrac.length && remainder > 0; k++) {
      percents[byFrac[k].i] += 1;
      remainder -= 1;
    }
  }

  return slice.map((item, idx) => {
    const norm = parseCardCode(item.code);
    return {
      code: norm.code,
      rank: norm.rank,
      suit: norm.suit,
      percent: percents[idx],
      rawScore: Number(item.rawScore.toFixed(5)),
    };
  });
}

export function computeTop3Probabilities(classScores, classes) {
  return computeTopProbabilities(classScores, classes, 3);
}

/**
 * Decode raw Ultralytics YOLO11n output tensor [1, 4+C, N] (or transposed [1, N, 4+C]).
 * Maps boxes back to original image pixel space using letterbox meta.
 */
export function decodeYoloOutput(outputData, dims, classes, meta = {}) {
  const numClasses = classes.length;
  const expectedChannels = 4 + numClasses;

  let channelsFirst = true;
  let numAnchors = 0;
  if (dims.length === 3) {
    if (dims[1] === expectedChannels) {
      channelsFirst = true;
      numAnchors = dims[2];
    } else if (dims[2] === expectedChannels) {
      channelsFirst = false;
      numAnchors = dims[1];
    } else {
      throw new Error(`Unexpected YOLO output dims: [${dims.join(', ')}] for ${numClasses} classes.`);
    }
  } else {
    throw new Error(`Unsupported YOLO output rank: ${dims.length}`);
  }

  const confFloor = meta.confFloor ?? CONF_FLOOR;
  const iouThresh = meta.iouThreshold ?? NMS_IOU_THRESHOLD;
  const scale = meta.scale ?? 1;
  const padX = meta.padX ?? 0;
  const padY = meta.padY ?? 0;
  const origW = meta.origW ?? meta.inputSize ?? 416;
  const origH = meta.origH ?? meta.inputSize ?? 416;
  const offsetX = meta.offsetX ?? 0;
  const offsetY = meta.offsetY ?? 0;

  const getVal = channelsFirst
    ? (c, a) => outputData[c * numAnchors + a]
    : (c, a) => outputData[a * expectedChannels + c];

  // Collect proposals passing confFloor
  const proposals = [];
  for (let a = 0; a < numAnchors; a++) {
    let bestScore = -1;
    let bestClass = 0;
    for (let c = 0; c < numClasses; c++) {
      const s = getVal(4 + c, a);
      if (s > bestScore) {
        bestScore = s;
        bestClass = c;
      }
    }
    if (bestScore >= confFloor) {
      const cx = getVal(0, a);
      const cy = getVal(1, a);
      const bw = getVal(2, a);
      const bh = getVal(3, a);
      proposals.push({
        anchorIdx: a,
        bestScore,
        bestClass,
        x1: cx - bw / 2,
        y1: cy - bh / 2,
        x2: cx + bw / 2,
        y2: cy + bh / 2,
      });
    }
  }

  if (proposals.length === 0) {
    return [];
  }

  proposals.sort((a, b) => b.bestScore - a.bestScore);

  // Class-agnostic spatial clustering (NMS) retaining element-wise max score across all 52 classes
  const clusters = [];
  for (const prop of proposals) {
    let matched = null;
    for (const cl of clusters) {
      if (iou(prop, cl.box) >= iouThresh) {
        matched = cl;
        break;
      }
    }
    if (matched) {
      for (let c = 0; c < numClasses; c++) {
        const s = getVal(4 + c, prop.anchorIdx);
        if (s > matched.classScores[c]) matched.classScores[c] = s;
      }
    } else if (clusters.length < MAX_CLUSTERS) {
      const classScores = new Float32Array(numClasses);
      for (let c = 0; c < numClasses; c++) {
        classScores[c] = getVal(4 + c, prop.anchorIdx);
      }
      clusters.push({
        box: { x1: prop.x1, y1: prop.y1, x2: prop.x2, y2: prop.y2 },
        maxScore: prop.bestScore,
        topClassIdx: prop.bestClass,
        classScores,
      });
    }
  }

  // Merge dual-corner detections of the same playing card (same top-1 class)
  const mergedByCard = new Map();
  for (const cl of clusters) {
    const norm = parseCardCode(classes[cl.topClassIdx]);
    const mappedBox = {
      x1: Math.max(0, Math.min(origW, offsetX + (cl.box.x1 - padX) / scale)),
      y1: Math.max(0, Math.min(origH, offsetY + (cl.box.y1 - padY) / scale)),
      x2: Math.max(0, Math.min(origW, offsetX + (cl.box.x2 - padX) / scale)),
      y2: Math.max(0, Math.min(origH, offsetY + (cl.box.y2 - padY) / scale)),
      score: Number(cl.maxScore.toFixed(4)),
    };

    const existing = mergedByCard.get(norm.code);
    if (existing) {
      for (let c = 0; c < numClasses; c++) {
        if (cl.classScores[c] > existing.classScores[c]) {
          existing.classScores[c] = cl.classScores[c];
        }
      }
      existing.maxScore = Math.max(existing.maxScore, cl.maxScore);
      existing.boxes.push(mappedBox);
    } else {
      mergedByCard.set(norm.code, {
        primaryCard: norm.code,
        maxScore: cl.maxScore,
        classScores: new Float32Array(cl.classScores),
        boxes: [mappedBox],
      });
    }
  }

  const cards = Array.from(mergedByCard.values())
    .sort((a, b) => b.maxScore - a.maxScore)
    .map((entry) => {
      const top5 = computeTopProbabilities(entry.classScores, classes, 5);
      const top3 = computeTopProbabilities(entry.classScores, classes, 3);
      return {
        primaryCard: entry.primaryCard,
        confidence: Number(entry.maxScore.toFixed(4)),
        top3,
        top5,
        boxes: entry.boxes,
      };
    });

  return cards;
}

/**
 * Ultralytics-style aspect-preserving letterbox preprocessing to NCHW Float32 [1, 3, S, S].
 */
function preprocessImage(imageSource, inputSize, cropRect = null) {
  const srcW = imageSource.naturalWidth || imageSource.videoWidth || imageSource.width;
  const srcH = imageSource.naturalHeight || imageSource.videoHeight || imageSource.height;

  const sx = cropRect ? cropRect.x : 0;
  const sy = cropRect ? cropRect.y : 0;
  const sw = cropRect ? cropRect.w : srcW;
  const sh = cropRect ? cropRect.h : srcH;

  const scale = Math.min(inputSize / sw, inputSize / sh);
  const nw = Math.round(sw * scale);
  const nh = Math.round(sh * scale);
  const padX = Math.floor((inputSize - nw) / 2);
  const padY = Math.floor((inputSize - nh) / 2);

  const canvas = document.createElement('canvas');
  canvas.width = inputSize;
  canvas.height = inputSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  // Fill Ultralytics gray letterbox pad RGB(114, 114, 114)
  ctx.fillStyle = 'rgb(114, 114, 114)';
  ctx.fillRect(0, 0, inputSize, inputSize);
  ctx.drawImage(imageSource, sx, sy, sw, sh, padX, padY, nw, nh);

  const imgData = ctx.getImageData(0, 0, inputSize, inputSize).data;
  const plane = inputSize * inputSize;
  const floatData = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    floatData[i] = imgData[p] / 255.0;
    floatData[plane + i] = imgData[p + 1] / 255.0;
    floatData[2 * plane + i] = imgData[p + 2] / 255.0;
  }

  return {
    data: floatData,
    scale,
    padX,
    padY,
    offsetX: sx,
    offsetY: sy,
    origW: srcW,
    origH: srcH,
    inputSize,
  };
}

export function isModelReady() {
  return Boolean(classesMeta && sessionPromise);
}

export async function getModelMetadata() {
  if (classesMeta) return classesMeta;
  const resp = await fetch(DEFAULT_CLASSES_URL);
  if (!resp.ok) {
    throw new Error(`Failed to load model metadata (${resp.status}).`);
  }
  classesMeta = await resp.json();
  return classesMeta;
}

export async function loadDetector(onProgress = () => {}) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      onProgress('LOADING METADATA...');
      const meta = await getModelMetadata();

      onProgress('LOADING WASM ENGINE...');
      if (!ortPromise) {
        ortPromise = import('../vendor/ort/ort.wasm.min.mjs');
      }
      const ort = await ortPromise;
      // Resolve wasmPaths to an absolute URL so ONNX Runtime never doubles './vendor/ort/' relative to import.meta.url
      ort.env.wasm.wasmPaths = new URL('./vendor/ort/', window.location.href).href;
      ort.env.wasm.numThreads = 1; // No SharedArrayBuffer / COOP-COEP required on static mobile hosts
      ort.env.wasm.simd = true;

      const sizeMb = meta.fileSizeBytes ? (meta.fileSizeBytes / (1024 * 1024)).toFixed(1) : '?';
      onProgress(`LOADING MODEL (${sizeMb} MB)...`);
      const modelUrl = meta.modelFile || DEFAULT_MODEL_URL;
      const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      onProgress('MODEL READY');
      return { ort, session, meta };
    })().catch((err) => {
      sessionPromise = null;
      throw err;
    });
  }
  return sessionPromise;
}

export async function analyzeCardImage(imageSource, onProgress = () => {}) {
  const tStart = performance.now();
  const { ort, session, meta } = await loadDetector(onProgress);
  const inputSize = meta.inputSize || 416;
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  const runPass = async (cropRect) => {
    const prep = preprocessImage(imageSource, inputSize, cropRect);
    const tensor = new ort.Tensor('float32', prep.data, [1, 3, inputSize, inputSize]);
    const outputs = await session.run({ [inputName]: tensor });
    const outTensor = outputs[outputName];
    const cards = decodeYoloOutput(outTensor.data, outTensor.dims, meta.classes, prep);
    return { cards, prep };
  };

  onProgress('ANALYZING FRAME...');
  let { cards, prep } = await runPass(null);
  let usedZoomFallback = false;

  // Automatic 2x center zoom pass if no card found on full image (helps distant mobile photos)
  if (cards.length === 0) {
    onProgress('ZOOMING CENTER 2X...');
    const cw = Math.round(prep.origW * 0.5);
    const ch = Math.round(prep.origH * 0.5);
    const cx = Math.floor((prep.origW - cw) / 2);
    const cy = Math.floor((prep.origH - ch) / 2);
    const second = await runPass({ x: cx, y: cy, w: cw, h: ch });
    if (second.cards.length > 0) {
      cards = second.cards;
      usedZoomFallback = true;
    }
  }

  const inferenceMs = Math.round(performance.now() - tStart);
  return {
    detected: cards.length > 0,
    inferenceMs,
    engine: `YOLO11n ONNX (${(meta.precision || 'fp32').toUpperCase()}, On-Device)`,
    origWidth: prep.origW,
    origHeight: prep.origH,
    usedZoomFallback,
    cards,
  };
}
