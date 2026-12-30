const CACHE_NAME = 'gogi-card-ai-v20';

const APP_SHELL = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icons/icon-48.png',
  './icons/icon-180.png',
  './icons/icon-192.png',
  './icons/icon-512.png',
  './icons/icon-maskable-512.png',
  './css/base.css',
  './css/scan.css',
  './css/result.css',
  './js/app.js',
  './js/scanView.js',
  './js/resultView.js',
  './js/detector.js',
  './js/crt.js',
  './js/bgm.js',
  './js/voice.js',
  './js/pixelFont.js',
  './js/i18n.js',
  './audio/bgm.mp3',
  './audio/voice-sprite.json',
  './audio/voice-sprite.mp3',
  './fonts/crimson-text-semibold.woff',
  './fonts/chiron-sung-hk.woff',
  './fonts/chocolate-classical-sans.woff',
  './js/cardRenderer.js',
  './js/pieRenderer.js',
  './js/subtitle.js',
  './model/classes.json',
  './model/cards-yolo11n-v2.ort',
  './vendor/ort/ort.wasm.min.mjs',
  './vendor/ort/min-v1/ort-wasm-simd-threaded.mjs',
  './vendor/ort/min-v1/ort-wasm-simd-threaded.wasm',
  './samples/manifest.json',
  './samples/film/peek.jpg',
  './samples/film/reveal-7d.jpg',
  './samples/film/fan-jd.jpg',
  './samples/film/table-jd.jpg',
  './samples/sample-ace-spades.jpg',
  './samples/sample-peek-corner.jpg',
  './samples/sample-king-hearts.jpg',
  ...['A', 2, 3, 4, 5, 6, 7, 8, 9, 10, 'J', 'Q', 'K'].flatMap((rank) => [...'SHDC'].map((suit) => `./cards/${rank}${suit}.png`)),
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL.map((url) => new Request(url, { cache: 'reload' })))).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('gogi-card-ai-') && k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  const isHeavyAsset =
    url.pathname.includes('/audio/') ||
    url.pathname.includes('/model/') ||
    url.pathname.includes('/vendor/ort/') ||
    url.pathname.includes('/samples/');

  if (isHeavyAsset) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((resp) => {
          if (resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return resp;
        });
      })
    );
    return;
  }

  event.respondWith(
    caches.match(req).then((cached) => {
      const networkFetch = fetch(req)
        .then((resp) => {
          if (resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return resp;
        })
        .catch(() => cached);
      return cached || networkFetch;
    })
  );
});
