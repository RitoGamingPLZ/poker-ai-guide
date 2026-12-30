import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const DIST = path.join(ROOT, 'dist');
const MAX_FILE_BYTES = 25 * 1024 * 1024; // Cloudflare Workers Static Assets limit (25 MiB)

const INCLUDE_FILES = [
  'index.html',
  'manifest.webmanifest',
  'sw.js',
  '_headers',
  'robots.txt',
];

const INCLUDE_DIRS = [
  'audio',
  'cards',
  'css',
  'fonts',
  'icons',
  'js',
  'model',
  'vendor/ort',
  'samples',
];

function copyRecursive(src, dst) {
  const stat = fs.statSync(src);
  if (stat.isDirectory()) {
    fs.mkdirSync(dst, { recursive: true });
    for (const entry of fs.readdirSync(src)) {
      copyRecursive(path.join(src, entry), path.join(dst, entry));
    }
  } else {
    fs.mkdirSync(path.dirname(dst), { recursive: true });
    fs.copyFileSync(src, dst);
  }
}

function collectFiles(dir, out = []) {
  for (const entry of fs.readdirSync(dir)) {
    const full = path.join(dir, entry);
    const stat = fs.statSync(full);
    if (stat.isDirectory()) {
      collectFiles(full, out);
    } else {
      out.push({ path: full, size: stat.size });
    }
  }
  return out;
}

if (fs.existsSync(DIST)) {
  fs.rmSync(DIST, { recursive: true, force: true });
}
fs.mkdirSync(DIST, { recursive: true });

for (const file of INCLUDE_FILES) {
  const src = path.join(ROOT, file);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, path.join(DIST, file));
  }
}

for (const relDir of INCLUDE_DIRS) {
  const src = path.join(ROOT, relDir);
  if (fs.existsSync(src)) {
    copyRecursive(src, path.join(DIST, relDir));
  }
}

const files = collectFiles(DIST);
let totalBytes = 0;
let oversized = [];

for (const f of files) {
  totalBytes += f.size;
  if (f.size >= MAX_FILE_BYTES) {
    oversized.push(f);
  }
}

const largest = [...files].sort((a, b) => b.size - a.size).slice(0, 6);
console.log(`Built ./dist: ${files.length} files, ${(totalBytes / (1024 * 1024)).toFixed(2)} MiB total`);
console.log('Largest assets (limit: 25.00 MiB/file):');
for (const f of largest) {
  console.log(`  ${(f.size / (1024 * 1024)).toFixed(2).padStart(5)} MiB  ${path.relative(DIST, f.path)}`);
}

if (oversized.length > 0) {
  console.error('ERROR: Files exceeding Cloudflare 25 MiB limit:', oversized.map((f) => f.path));
  process.exit(1);
}
console.log('Cloudflare 25 MiB/file check: PASS');
