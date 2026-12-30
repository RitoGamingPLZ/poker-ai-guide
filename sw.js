const CACHE_NAME = 'gogi-card-ai-v2';

const APP_SHELL = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icon.svg',
  './css/base.css',
  './css/scan.css',
  './css/result.css',
  './css/guide.css',
  './js/app.js',
  './js/scanView.js',
  './js/resultView.js',
  './js/guideView.js',
  './js/detector.js',
  './js/cloudFallback.js',
  './js/cardRenderer.js',
  './js/pieRenderer.js',
  './js/subtitle.js',
  './js/audio.js',
  './data/training-metrics.json',
  './model/classes.json',
  './model/cards-yolo11n.onnx',
  './vendor/ort/ort.wasm.min.mjs',
  './vendor/ort/ort-wasm-simd-threaded.mjs',
  './vendor/ort/ort-wasm-simd-threaded.wasm',
  './samples/manifest.json',
  './samples/sample-ace-spades.jpg',
  './samples/sample-peek-corner.jpg',
  './samples/sample-king-hearts.jpg',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Cache-first for heavy immutable ML model & WASM runtime, stale-while-revalidate for app shell
  const isHeavyAsset =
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
