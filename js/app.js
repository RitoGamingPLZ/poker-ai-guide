/**
 * App router, state manager, Settings modal, Detection Inspector modal,
 * and PWA Service Worker registration.
 */

import { analyzeCardImage, loadDetector } from './detector.js';
import { analyzeCardWithGemini, getCloudSettings, saveCloudSettings } from './cloudFallback.js';
import { createScanView } from './scanView.js';
import { createResultView } from './resultView.js';
import { createGuideView } from './guideView.js';
import { playAnalyzeSequence } from './audio.js';

const STORAGE_SOUND = 'gogi_sound_enabled';

const state = {
  soundEnabled: (() => {
    try {
      return localStorage.getItem(STORAGE_SOUND) === '1';
    } catch {
      return false;
    }
  })(),
  cloud: getCloudSettings(),
  lastResult: null,
  lastImageUrl: null,
};

const viewScanEl = document.querySelector('#view-scan');
const viewResultEl = document.querySelector('#view-result');
const viewGuideEl = document.querySelector('#view-guide');

// Settings modal elements
const settingsModal = document.querySelector('#settings-modal');
const settingsClose = document.querySelector('#settings-close');
const settingsSave = document.querySelector('#settings-save');
const geminiKeyGroup = document.querySelector('#gemini-key-group');
const geminiApiKeyInput = document.querySelector('#gemini-api-key');
const settingSoundInput = document.querySelector('#setting-sound');
const engineRadios = Array.from(document.querySelectorAll('input[name="engine"]'));

// Inspect modal elements
const inspectModal = document.querySelector('#inspect-modal');
const inspectClose = document.querySelector('#inspect-close');
const inspectBody = document.querySelector('#inspect-body');

function setSoundEnabled(val) {
  state.soundEnabled = Boolean(val);
  try {
    localStorage.setItem(STORAGE_SOUND, state.soundEnabled ? '1' : '0');
  } catch {
    // ignore
  }
  resultView.syncSound();
}

function openSettings() {
  state.cloud = getCloudSettings();
  const activeEngine = state.cloud.enabled ? 'gemini' : 'local';
  engineRadios.forEach((r) => {
    r.checked = r.value === activeEngine;
  });
  geminiKeyGroup.hidden = activeEngine !== 'gemini';
  geminiApiKeyInput.value = state.cloud.apiKey;
  settingSoundInput.checked = state.soundEnabled;
  settingsModal.hidden = false;
}

function closeSettings() {
  settingsModal.hidden = true;
}

function openInspector(result, activeCard, imageUrl) {
  const engine = result?.engine || 'Unknown';
  const ms = result?.inferenceMs ?? 0;
  const dims = result?.origWidth && result?.origHeight ? `${result.origWidth}×${result.origHeight}` : 'N/A';
  const zoomTag = result?.usedZoomFallback ? 'YES (2x)' : 'NO';
  const top5 = activeCard?.top5 || activeCard?.top3 || [];

  inspectBody.innerHTML = `
    <div class="inspect-canvas-wrap">
      <canvas id="inspect-canvas"></canvas>
    </div>
    <div class="inspect-meta">
      <div class="inspect-stat">
        <div class="inspect-stat-label">ENGINE</div>
        <div class="inspect-stat-val">${engine}</div>
      </div>
      <div class="inspect-stat">
        <div class="inspect-stat-label">LATENCY</div>
        <div class="inspect-stat-val">${ms} ms</div>
      </div>
      <div class="inspect-stat">
        <div class="inspect-stat-label">IMAGE SIZE</div>
        <div class="inspect-stat-val">${dims}</div>
      </div>
      <div class="inspect-stat">
        <div class="inspect-stat-label">CENTER ZOOM</div>
        <div class="inspect-stat-val">${zoomTag}</div>
      </div>
    </div>
    ${
      top5.length
        ? `<table class="inspect-top5">
             <thead><tr><th>CARD</th><th>RAW SCORE</th><th>SHARE</th><th style="width:42%">WEIGHT</th></tr></thead>
             <tbody>
               ${top5
                 .map(
                   (row) => `
                   <tr>
                     <td><strong>${row.code}</strong></td>
                     <td>${(Number(row.rawScore) * 100).toFixed(1)}%</td>
                     <td>${row.percent}%</td>
                     <td><div class="inspect-bar" style="width:${Math.max(2, row.percent)}%"></div></td>
                   </tr>`
                 )
                 .join('')}
             </tbody>
           </table>`
        : `<p class="setting-note">No cards met the detection threshold (0.08).</p>`
    }
  `;

  inspectModal.hidden = false;

  const canvas = inspectBody.querySelector('#inspect-canvas');
  if (imageUrl && canvas) {
    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0);

      // Draw all detected boxes across cards
      const cards = result?.cards || [];
      cards.forEach((card, cardIdx) => {
        const isCurrent = activeCard && card.primaryCard === activeCard.primaryCard;
        const color = isCurrent ? '#6fd3dd' : '#ddd068';
        (card.boxes || []).forEach((b) => {
          const lw = Math.max(2, Math.round(canvas.width / 220));
          ctx.strokeStyle = color;
          ctx.lineWidth = lw;
          ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);

          const label = `${card.primaryCard} ${(b.score * 100).toFixed(0)}%`;
          const fontSize = Math.max(12, Math.round(canvas.width / 32));
          ctx.font = `bold ${fontSize}px ui-monospace, monospace`;
          const tw = ctx.measureText(label).width;
          const lh = fontSize + 8;
          const ly = Math.max(0, b.y1 - lh);
          ctx.fillStyle = isCurrent ? 'rgba(11, 22, 30, 0.88)' : 'rgba(30, 26, 10, 0.88)';
          ctx.fillRect(b.x1, ly, tw + 10, lh);
          ctx.fillStyle = color;
          ctx.fillText(label, b.x1 + 5, ly + fontSize + 1);
        });
      });
    };
    img.src = imageUrl;
  }
}

async function handleAnalyze(imageSource, snapshotDataUrl, onProgress) {
  state.cloud = getCloudSettings();
  let result;
  if (state.cloud.enabled && state.cloud.apiKey) {
    onProgress('QUERYING GEMINI FLASH-LITE...');
    result = await analyzeCardWithGemini(imageSource, state.cloud.apiKey);
  } else {
    result = await analyzeCardImage(imageSource, onProgress);
  }

  state.lastResult = result;
  state.lastImageUrl = snapshotDataUrl;

  if (state.soundEnabled) {
    playAnalyzeSequence();
  }

  navigateTo('#/result');
}

const scanView = createScanView(viewScanEl, {
  onAnalyze: handleAnalyze,
  onOpenSettings: openSettings,
});

const resultView = createResultView(viewResultEl, {
  onScanAgain: () => navigateTo('#/scan'),
  onInspect: openInspector,
  isSoundEnabled: () => state.soundEnabled,
  setSoundEnabled,
});

const guideView = createGuideView(viewGuideEl, {
  onTestSample: (src) => {
    navigateTo('#/scan');
    setTimeout(() => scanView.runSampleBySrc(src), 60);
  },
});

function syncRoute() {
  const hash = location.hash || '#/scan';
  if (hash === '#/result' && state.lastResult) {
    scanView.deactivate();
    viewScanEl.hidden = true;
    viewGuideEl.hidden = true;
    viewResultEl.hidden = false;
    resultView.show(state.lastResult, state.lastImageUrl);
  } else if (hash.startsWith('#/guide') || hash.startsWith('#ch-')) {
    scanView.deactivate();
    resultView.deactivate();
    viewScanEl.hidden = true;
    viewResultEl.hidden = true;
    viewGuideEl.hidden = false;
    guideView.activate();
    if (hash.startsWith('#ch-')) {
      setTimeout(() => {
        document.querySelector(hash)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 60);
    }
  } else {
    if (hash === '#/result' && !state.lastResult) {
      history.replaceState(null, '', '#/scan');
    }
    resultView.deactivate();
    viewResultEl.hidden = true;
    viewGuideEl.hidden = true;
    viewScanEl.hidden = false;
    scanView.activate();
  }
}

function navigateTo(hash) {
  if (location.hash === hash) {
    syncRoute();
  } else {
    location.hash = hash;
  }
}

// Settings bindings
engineRadios.forEach((radio) => {
  radio.addEventListener('change', () => {
    geminiKeyGroup.hidden = radio.value !== 'gemini' || !radio.checked;
  });
});

settingsClose.addEventListener('click', closeSettings);
settingsModal.addEventListener('click', (e) => {
  if (e.target === settingsModal) closeSettings();
});

settingsSave.addEventListener('click', () => {
  const chosen = engineRadios.find((r) => r.checked)?.value || 'local';
  const apiKey = geminiApiKeyInput.value.trim();
  const useCloud = chosen === 'gemini' && apiKey.length > 0;
  saveCloudSettings({ enabled: useCloud, apiKey });
  state.cloud = { enabled: useCloud, apiKey };
  setSoundEnabled(settingSoundInput.checked);
  scanView.updateEngineBadge(useCloud);
  closeSettings();
});

inspectClose.addEventListener('click', () => {
  inspectModal.hidden = true;
});
inspectModal.addEventListener('click', (e) => {
  if (e.target === inspectModal) inspectModal.hidden = true;
});

window.addEventListener('hashchange', syncRoute);

// Initialize
scanView.updateEngineBadge(state.cloud.enabled && Boolean(state.cloud.apiKey));
syncRoute();

// Warm up ONNX model silently in the background when using on-device engine
if (!(state.cloud.enabled && state.cloud.apiKey)) {
  const scheduleWarmup = window.requestIdleCallback || ((fn) => setTimeout(fn, 600));
  scheduleWarmup(() => {
    loadDetector((msg) => {
      if (msg === 'MODEL READY') {
        scanView.updateEngineBadge(false, 'LOCAL-TRAINED READY • $0/SCAN');
      }
    }).catch(() => {
      // Errors will surface cleanly when the user triggers a scan
    });
  });
}

// Register offline PWA service worker (only over http/https)
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.protocol === 'http:')) {
  navigator.serviceWorker.register('./sw.js').catch(() => {});
}
