/** Routing between the two screens, and startup. */
import { analyzeCardImage, loadDetector } from './detector.js';
import { createScanView } from './scanView.js';
import { createResultView } from './resultView.js';
import { createCrt } from './crt.js';
import { lang, t } from './i18n.js';
import { bgm } from './bgm.js';
import { voice } from './voice.js';

const scanEl = document.querySelector('#view-scan');
const resultEl = document.querySelector('#view-result');

document.documentElement.lang = lang === 'zh' ? 'zh-HK' : 'en';
document.title = t.title;

let last = null;

const resultView = createResultView(resultEl, {
  onScanAgain: () => navigate('#/scan'),
});

createScanView(scanEl, {
  async onAnalyze(image, onProgress) {
    last = await analyzeCardImage(image, onProgress);
    navigate('#/result');
  },
});

function syncRoute() {
  const showResult = location.hash === '#/result' && last;
  scanEl.hidden = Boolean(showResult);
  resultEl.hidden = !showResult;
  if (showResult) {
    resultView.show(last);
  } else {
    resultView.stop();
  }
  scrollTo(0, 0);
}

function navigate(hash) {
  if (location.hash === hash) syncRoute();
  else location.hash = hash;
}

const sound = document.querySelector('#sound');
sound.setAttribute('aria-label', t.sound);
sound.setAttribute('aria-pressed', voice.enabled);
sound.addEventListener('click', () => {
  voice.setEnabled(!voice.enabled);
  sound.setAttribute('aria-pressed', voice.enabled);
});
bgm.setEnabled(voice.enabled);

addEventListener('hashchange', syncRoute);
createCrt(document.querySelector('#crt'));
syncRoute();

// The settings screen is gone; do not leave an API key it stored behind.
try {
  for (const key of ['gogi_gemini_api_key', 'gogi_cloud_enabled', 'gogi_sound_enabled']) localStorage.removeItem(key);
} catch {
  // Storage unavailable
}

// Fetch the result screen's lettering early too, so its rows do not shift part way through.
for (const font of ['1em Film', '1em "Film Subtitle"']) document.fonts.load(font, 'A巴').catch(() => {});

// Load the model early; a failure shows up when a photo is chosen.
(window.requestIdleCallback || setTimeout)(() => {
  loadDetector().catch(() => {});
  voice.preload();
});

// Count visits to the GitHub Pages copy. Cloudflare adds the same script to poker.alanchiu.net by itself.
if (location.hostname === 'ritogamingplz.github.io') {
  const beacon = document.createElement('script');
  beacon.type = 'module';
  beacon.src = 'https://static.cloudflareinsights.com/beacon.min.js';
  beacon.dataset.cfBeacon = '{"token": "91bf82dd0571479291693012d95e6bee"}'; // public, not a secret
  document.body.append(beacon);
}

if ('serviceWorker' in navigator) navigator.serviceWorker.register('./sw.js').catch(() => {});
