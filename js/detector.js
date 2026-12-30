/**
 * Client-side on-device playing card detector powered by YOLO11n ORT + custom minimal onnxruntime-web WASM.
 *
 * Pure helper functions (parseCardCode, iou, computeTop3Probabilities, decodeYoloOutput)
 * are kept free of DOM / ORT imports so they can be unit-tested directly in Node.
 */

import { normalizeCardCode } from './cardRenderer.js';

const DEFAULT_CLASSES_URL = './model/classes.json';
const CONF_FLOOR = 0.08;
const NMS_IOU_THRESHOLD = 0.45;
const SHRUNK_FILL = 0.4; // share of the model input a shrunk image takes up
const MAX_CLUSTERS = 40; // corners, not cards: each card can show up to four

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
 * Top-K cards with the model's own scores as percentages. Scores are independent per card,
 * so they are only scaled down when they add up to more than 100%. A weak 30% stays 30%.
 */
export function computeTopProbabilities(classScores, classes, topK = 3) {
  const top = classes
    .map((code, i) => ({ code, rawScore: Number(classScores[i]) || 0 }))
    .sort((a, b) => b.rawScore - a.rawScore)
    .slice(0, topK);
  const scale = 100 / Math.max(1, top.reduce((sum, t) => sum + t.rawScore, 0));
  let left = 100;
  return top.map(({ code, rawScore }) => {
    const percent = Math.min(left, Math.round(rawScore * scale));
    left -= percent;
    return { ...parseCardCode(code), percent, rawScore: Number(rawScore.toFixed(5)) };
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
 * fill < 1 shrinks the image further inside the gray frame.
 */
function preprocessImage(imageSource, inputSize, cropRect = null, fill = 1) {
  const srcW = imageSource.naturalWidth || imageSource.videoWidth || imageSource.width;
  const srcH = imageSource.naturalHeight || imageSource.videoHeight || imageSource.height;

  const sx = cropRect ? cropRect.x : 0;
  const sy = cropRect ? cropRect.y : 0;
  const sw = cropRect ? cropRect.w : srcW;
  const sh = cropRect ? cropRect.h : srcH;

  const scale = fill * Math.min(inputSize / sw, inputSize / sh);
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

export async function getModelMetadata() {
  if (classesMeta) return classesMeta;
  const resp = await fetch(DEFAULT_CLASSES_URL, { cache: 'no-cache' });
  if (!resp.ok) {
    throw new Error(`Failed to load model metadata (${resp.status}).`);
  }
  classesMeta = await resp.json();
  return classesMeta;
}

export async function loadDetector(onProgress = () => {}) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const meta = await getModelMetadata();

      onProgress('loading');
      if (!ortPromise) {
        ortPromise = import('../vendor/ort/ort.wasm.min.mjs');
      }
      const ort = await ortPromise;
      // Resolve wasmPaths to the versioned minimal WASM directory so ONNX Runtime never doubles the path
      // relative to import.meta.url, and returning visitors never mix stale immutable stock WASM with new JS.
      ort.env.wasm.wasmPaths = new URL('./vendor/ort/min-v1/', window.location.href).href;
      ort.env.wasm.numThreads = 1; // No SharedArrayBuffer / COOP-COEP required on static mobile hosts
      ort.env.wasm.simd = true;

      const modelUrl = meta.modelFile;
      const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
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

  const runPass = async (cropRect, fill) => {
    const prep = preprocessImage(imageSource, inputSize, cropRect, fill);
    const tensor = new ort.Tensor('float32', prep.data, [1, 3, inputSize, inputSize]);
    const outputs = await session.run({ [inputName]: tensor });
    const outTensor = outputs[outputName];
    const cards = decodeYoloOutput(outTensor.data, outTensor.dims, meta.classes, prep);
    return { cards, prep };
  };

  onProgress('reading');
  let { cards, prep } = await runPass(null);
  let usedZoomFallback = false;

  // Small images are mostly one card filling the frame, with corners far bigger than any the model
  // was trained on. Look again with the image shrunk and keep the surer reading.
  if (cards.length === 0 || Math.max(prep.origW, prep.origH) < inputSize) {
    const shrunk = await runPass(null, SHRUNK_FILL);
    if ((shrunk.cards[0]?.confidence ?? 0) > (cards[0]?.confidence ?? 0)) cards = shrunk.cards;
  }

  // Automatic 2x center zoom pass if still no card found (helps distant mobile photos)
  if (cards.length === 0) {
    onProgress('closer');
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
    origWidth: prep.origW,
    origHeight: prep.origH,
    usedZoomFallback,
    cards,
  };
}
