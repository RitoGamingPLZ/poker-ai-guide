/**
 * Optional BYOK Cloud Fallback (Gemini 2.5 Flash-Lite).
 * OFF by default — only used when the user explicitly enables it and supplies
 * their own API key in the Settings dialog (stored locally in localStorage).
 */

import { normalizeCardCode } from './cardRenderer.js';

const STORAGE_KEY_ENABLED = 'gogi_cloud_enabled';
const STORAGE_KEY_API_KEY = 'gogi_gemini_api_key';
const MODEL_ENDPOINT =
  'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent';

export function getCloudSettings() {
  try {
    return {
      enabled: localStorage.getItem(STORAGE_KEY_ENABLED) === '1',
      apiKey: localStorage.getItem(STORAGE_KEY_API_KEY) || '',
    };
  } catch {
    return { enabled: false, apiKey: '' };
  }
}

export function saveCloudSettings({ enabled, apiKey }) {
  try {
    localStorage.setItem(STORAGE_KEY_ENABLED, enabled ? '1' : '0');
    if (typeof apiKey === 'string') {
      const trimmed = apiKey.trim();
      if (trimmed) {
        localStorage.setItem(STORAGE_KEY_API_KEY, trimmed);
      } else {
        localStorage.removeItem(STORAGE_KEY_API_KEY);
      }
    }
  } catch {
    // Ignore storage errors in private browsing
  }
}

function downscaleToJpegBase64(imageSource, maxEdge = 512, quality = 0.78) {
  const srcW = imageSource.naturalWidth || imageSource.videoWidth || imageSource.width;
  const srcH = imageSource.naturalHeight || imageSource.videoHeight || imageSource.height;
  const scale = Math.min(1, maxEdge / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * scale));
  const h = Math.max(1, Math.round(srcH * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imageSource, 0, 0, w, h);
  const dataUrl = canvas.toDataURL('image/jpeg', quality);
  return {
    base64: dataUrl.split(',')[1],
    width: srcW,
    height: srcH,
  };
}

export async function analyzeCardWithGemini(imageSource, apiKey) {
  const cleanKey = (apiKey || '').trim();
  if (!cleanKey) {
    throw new Error('Missing Gemini API key. Open Settings to enter your key or switch to On-Device YOLO11n.');
  }

  const t0 = performance.now();
  const { base64, width, height } = downscaleToJpegBase64(imageSource, 512, 0.78);

  const prompt = [
    'Identify the standard French playing card shown in this photo (even if only a corner is peeking out).',
    'Return ONLY valid JSON matching this schema:',
    '{"detected": boolean, "top3": [{"code": "AS", "percent": 78}, {"code": "4S", "percent": 17}, {"code": "10S", "percent": 5}]}',
    'Use rank A,2,3,4,5,6,7,8,9,10,J,Q,K + suit S,H,D,C (e.g. AS, 4S, 10S, KH, QD, JC).',
    'Always provide 3 distinct plausible candidate cards ordered highest to lowest percent, summing to at most 100.',
    'If no playing card is visible at all, set detected=false and top3=[].',
  ].join(' ');

  const body = {
    contents: [
      {
        parts: [
          { text: prompt },
          { inlineData: { mimeType: 'image/jpeg', data: base64 } },
        ],
      },
    ],
    generationConfig: {
      temperature: 0.1,
      responseMimeType: 'application/json',
    },
  };

  const resp = await fetch(`${MODEL_ENDPOINT}?key=${encodeURIComponent(cleanKey)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  if (!resp.ok) {
    const errText = await resp.text().catch(() => '');
    throw new Error(`Gemini API error (${resp.status}): ${errText.slice(0, 180) || resp.statusText}`);
  }

  const payload = await resp.json();
  const rawText = payload?.candidates?.[0]?.content?.parts?.[0]?.text || '{}';
  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    throw new Error('Gemini returned malformed JSON.');
  }

  const inferenceMs = Math.round(performance.now() - t0);
  if (!parsed?.detected || !Array.isArray(parsed.top3) || parsed.top3.length === 0) {
    return {
      detected: false,
      inferenceMs,
      engine: 'Gemini 2.5 Flash-Lite (BYOK)',
      origWidth: width,
      origHeight: height,
      usedZoomFallback: false,
      cards: [],
    };
  }

  const seen = new Set();
  const top3 = [];
  for (const item of parsed.top3) {
    const norm = normalizeCardCode(item?.code);
    if (seen.has(norm.code)) continue;
    seen.add(norm.code);
    const pct = Math.max(0, Math.min(100, Math.round(Number(item?.percent) || 0)));
    top3.push({
      code: norm.code,
      rank: norm.rank,
      suit: norm.suit,
      percent: pct,
      rawScore: pct / 100,
    });
    if (top3.length === 3) break;
  }

  // Clamp sum to <= 100
  let sum = top3.reduce((acc, item) => acc + item.percent, 0);
  if (sum > 100 && sum > 0) {
    let rem = 100;
    for (let i = 0; i < top3.length; i++) {
      if (i === top3.length - 1) {
        top3[i].percent = Math.max(0, rem);
      } else {
        const scaled = Math.round((top3[i].percent / sum) * 100);
        top3[i].percent = scaled;
        rem -= scaled;
      }
    }
  }

  return {
    detected: top3.length > 0,
    inferenceMs,
    engine: 'Gemini 2.5 Flash-Lite (BYOK)',
    origWidth: width,
    origHeight: height,
    usedZoomFallback: false,
    cards: top3.length
      ? [
          {
            primaryCard: top3[0].code,
            confidence: top3[0].rawScore,
            top3,
            top5: top3,
            boxes: [],
          },
        ]
      : [],
  };
}
