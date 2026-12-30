import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const ROOT = path.dirname(__filename);
const PORT = Number(process.env.PORT || process.argv[2] || 4173);
const HOST = process.env.HOST || '0.0.0.0';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.woff': 'font/woff',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
  '.mp3': 'audio/mpeg',
  '.m4a': 'audio/mp4',
  '.ogg': 'audio/ogg',
  '.wav': 'audio/wav',
};

/**
 * Hot reload, added by this local server only: the files on disk and the deployed site are
 * untouched. CSS is swapped in place; anything else reloads the page. HOT=0 turns it off,
 * for testing the real service worker and offline mode.
 */
const HOT = process.env.HOT !== '0';
const WATCHED = /^(index\.html|manifest\.webmanifest|(audio|css|js|cards|icons|fonts|model|samples|vendor)\/.+)$/;
/** Everything this server may hand out: the same files the deployed site has. */
const isPublic = (file) => file === 'sw.js' || file === 'robots.txt' || WATCHED.test(file);
const listeners = new Set();

const HOT_CLIENT = `<script>
  new EventSource('/__hot').onmessage = ({ data }) => {
    const files = JSON.parse(data);
    if (!files.every((f) => f.endsWith('.css'))) return location.reload();
    for (const link of document.querySelectorAll('link[rel=stylesheet]')) {
      const url = new URL(link.href);
      if (!files.includes(url.pathname.slice(1))) continue;
      url.searchParams.set('v', Date.now());
      const fresh = link.cloneNode();
      fresh.href = url;
      fresh.onload = () => link.remove();
      link.after(fresh);
    }
  };
</script>`;

// Replaces sw.js while developing: clears what an earlier visit cached, then removes itself.
const HOT_WORKER = `
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil((async () => {
  const names = await caches.keys();
  await Promise.all(names.map((name) => caches.delete(name)));
  await self.registration.unregister();
  if (names.length) for (const client of await self.clients.matchAll({ type: 'window', includeUncontrolled: true })) client.navigate(client.url).catch(() => {});
})()));`;

function sendText(res, type, body) {
  res.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' });
  res.end(body);
}

/** Handles the hot reload addresses; returns false for everything else. */
function serveHot(req, res) {
  const url = req.url.split('?')[0];
  if (url === '/__hot') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' });
    res.write('retry: 500\n\n');
    listeners.add(res);
    res.on('close', () => listeners.delete(res));
    return true;
  }
  if (url === '/sw.js') {
    sendText(res, MIME_TYPES['.js'], HOT_WORKER);
    return true;
  }
  if (url === '/' || url === '/index.html') {
    const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
    sendText(res, MIME_TYPES['.html'], html.replace('</head>', () => `${HOT_CLIENT}\n</head>`));
    return true;
  }
  return false;
}

if (HOT) {
  const changed = new Set();
  let timer;
  fs.watch(ROOT, { recursive: true }, (_event, name) => {
    const file = String(name ?? '').replaceAll('\\', '/');
    if (!WATCHED.test(file) || fs.statSync(path.join(ROOT, file), { throwIfNoEntry: false })?.isDirectory()) return;
    changed.add(file);
    clearTimeout(timer);
    timer = setTimeout(() => {
      const message = `data: ${JSON.stringify([...changed])}\n\n`;
      changed.clear();
      for (const res of listeners) res.write(message);
    }, 120);
  });
}

function resolveSafePath(urlPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPath.split('?')[0].split('#')[0]);
  } catch {
    return null;
  }
  const relative = decoded === '/' ? 'index.html' : decoded.replace(/^\/+/, '');
  const full = path.resolve(ROOT, relative);
  // The server is reachable from the local network, so only the site's own files are served. A list of
  // forbidden names is not enough: Windows also opens .git as GIT~1.
  if (!isPublic(path.relative(ROOT, full).replaceAll('\\', '/'))) return null;
  return full;
}

const server = http.createServer((req, res) => {
  if (!req.url || (req.method !== 'GET' && req.method !== 'HEAD')) {
    res.writeHead(405, { 'Content-Type': 'text/plain' });
    res.end('Method Not Allowed');
    return;
  }

  if (HOT && req.method === 'GET' && serveHot(req, res)) return;

  let filePath = resolveSafePath(req.url);
  if (!filePath) {
    res.writeHead(403, { 'Content-Type': 'text/plain' });
    res.end('Forbidden');
    return;
  }

  if (fs.existsSync(filePath) && fs.statSync(filePath).isDirectory()) {
    filePath = path.join(filePath, 'index.html');
  }

  if (!fs.existsSync(filePath)) {
    res.writeHead(404, { 'Content-Type': 'text/plain' });
    res.end('Not Found');
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_TYPES[ext] || 'application/octet-stream';
  const stat = fs.statSync(filePath);

  res.writeHead(200, {
    'Content-Type': contentType,
    'Content-Length': stat.size,
    'Cache-Control': ext === '.onnx' || ext === '.wasm' ? 'public, max-age=86400' : 'no-cache',
  });

  if (req.method === 'HEAD') {
    res.end();
    return;
  }

  fs.createReadStream(filePath).pipe(res);
});

function getLanIps() {
  const nets = os.networkInterfaces();
  const ips = [];
  for (const name of Object.keys(nets)) {
    for (const net of nets[name] || []) {
      if (net.family === 'IPv4' && !net.internal) {
        ips.push(net.address);
      }
    }
  }
  return ips;
}

server.listen(PORT, HOST, () => {
  console.log(`\n賭俠 AI 牌面分析儀 server running:`);
  console.log(`  Local:   http://localhost:${PORT}/`);
  for (const ip of getLanIps()) {
    console.log(`  Network: http://${ip}:${PORT}/`);
  }
  if (HOT) console.log('  Hot reload is on: saved changes appear by themselves');
  console.log(`  (Press Ctrl+C to stop)\n`);
});
