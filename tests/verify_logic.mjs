import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { renderCard, normalizeCardCode } from '../js/cardRenderer.js';
import { renderPieSvg } from '../js/pieRenderer.js';
import {
  computeTop3Probabilities,
  decodeYoloOutput,
  iou,
} from '../js/detector.js';
import { pickLanguage } from '../js/i18n.js';
import { BGM_LOOP_DURATION, BGM_LOOP_PAD, computeLoopBounds } from '../js/bgm.js';
import { englishSubtitle, formatMovieSubtitle, numberToChinese } from '../js/subtitle.js';
import { planVoiceClips, voice } from '../js/voice.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

const RANKS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
const SUITS = ['S', 'H', 'D', 'C'];

console.log('1) Testing cardRenderer for all 52 standard playing cards...');
let cardCount = 0;
for (const r of RANKS) {
  for (const s of SUITS) {
    const code = `${r}${s}`;
    const src = renderCard(code).match(/src="([^"]+)"/)[1];
    const png = fs.readFileSync(path.join(ROOT, src));
    assert.equal(png.toString('latin1', 1, 4), 'PNG', `Not a PNG: ${src}`);
    assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [71, 96], `Wrong size: ${src}`);
    cardCount += 1;
  }
}
// Normalization edge cases
assert.equal(normalizeCardCode('10c').code, '10C');
assert.equal(normalizeCardCode(' 0S ').code, '10S');
assert.equal(normalizeCardCode('TS').code, '10S');
assert.throws(() => normalizeCardCode('invalid'), /Unknown card code/);
console.log(`   PASS: ${cardCount}/52 cards + normalization edge cases OK`);

console.log('2) Testing pieRenderer across percentages & all 3 row styles...');
const testPercents = [0, 1, 5, 20, 50, 78, 99, 100];
for (let row = 0; row < 3; row++) {
  for (const pct of testPercents) {
    const svg = renderPieSvg(pct, row, { className: 'movie-pie-svg' });
    assert.ok(svg.startsWith('<svg') && svg.endsWith('</svg>'), `Invalid SVG for row=${row} pct=${pct}`);
    assert.ok(svg.includes(`data-percent="${pct}"`), `Missing data-percent for ${pct}`);
    assert.ok(svg.includes('shape-rendering="crispEdges"'), 'Missing crispEdges pixel text group');
    assert.ok(!svg.includes('NaN'), `NaN found in pie SVG row=${row} pct=${pct}`);
    assert.ok(!svg.includes('Infinity'), `Infinity found in pie SVG row=${row} pct=${pct}`);
    if (pct === 0) assert.ok(svg.includes('fill="#bf302f"'));
    if (pct === 100) assert.ok(svg.includes('fill="#2450c4"'));
  }
}
console.log(`   PASS: ${testPercents.length * 3} pie chart combinations OK`);

console.log('3) Testing subtitle formatter...');
assert.equal(
  englishSubtitle([{ rank: 'A', suit: 'S', percent: 78 }, { rank: '10', suit: 'D', percent: 5 }, { rank: 'K', suit: 'H', percent: 0 }]),
  "78% it's the Ace of Spades, 5% it's the 10 of Diamonds"
);
assert.equal(englishSubtitle([]), "Can't see the card. Please take another photo.");
assert.equal(numberToChinese(78), '七十八');
assert.equal(numberToChinese(20), '二十');
assert.equal(numberToChinese(5), '五');
assert.equal(numberToChinese(100), '一百');
const sub = formatMovieSubtitle([
  { code: 'AS', rank: 'A', suit: 'S', percent: 78 },
  { code: '4S', rank: '4', suit: 'S', percent: 20 },
  { code: '10S', rank: '10', suit: 'S', percent: 5 },
]);
assert.equal(sub, '七十八巴仙係黑桃煙士，二十巴仙係黑桃四，五巴仙係黑桃十');
console.log(`   PASS: "${sub}"`);

assert.equal(formatMovieSubtitle([{ rank: 'A', suit: 'S', percent: 99 }, { rank: '7', suit: 'S', percent: 0 }]), '九十九巴仙係黑桃煙士');

console.log('4) Testing detector pure helpers (computeTop3Probabilities & decodeYoloOutput)...');
const classesMeta = JSON.parse(fs.readFileSync(path.join(ROOT, 'model', 'classes.json'), 'utf8'));
const classes = classesMeta.classes;
assert.equal(classes.length, 52, `Expected 52 classes, got ${classes.length}`);

const idxAS = classes.indexOf('AS');
const idx4S = classes.indexOf('4S');
const idx10S = classes.indexOf('10S');
const idxKH = classes.indexOf('KH');
assert.ok(idxAS >= 0 && idx4S >= 0 && idx10S >= 0 && idxKH >= 0, 'Core classes must exist in model/classes.json');

// Case A: Ambiguous partial card scores [0.78, 0.20, 0.05]
const ambigScores = new Float32Array(52);
ambigScores[idxAS] = 0.78;
ambigScores[idx4S] = 0.20;
ambigScores[idx10S] = 0.05;
const top3Ambig = computeTop3Probabilities(ambigScores, classes);
assert.equal(top3Ambig.length, 3);
assert.equal(top3Ambig[0].code, 'AS');
assert.equal(top3Ambig[1].code, '4S');
assert.equal(top3Ambig[2].code, '10S');
const sumAmbig = top3Ambig.reduce((a, b) => a + b.percent, 0);
assert.ok(sumAmbig <= 100 && sumAmbig >= 99, `Unexpected sum=${sumAmbig}`);

// Case B: High-certainty single spike
const sharpScores = new Float32Array(52);
sharpScores[idxKH] = 0.94;
const top3Sharp = computeTop3Probabilities(sharpScores, classes);
assert.equal(top3Sharp[0].code, 'KH');
assert.equal(top3Sharp[0].percent, 94);
assert.ok(top3Sharp.reduce((a, b) => a + b.percent, 0) <= 100);

// A weak read stays weak: runner-ups must never be inflated to fill up to 100%
const weak = new Float32Array(52);
weak[idxKH] = 0.3;
weak[idxAS] = 0.012;
assert.deepEqual(computeTop3Probabilities(weak, classes).map((t) => t.percent), [30, 1, 0]);

// Case C: Synthetic YOLO tensor [1, 56, 4] with:
//   anchor 0: top-left AS corner
//   anchor 1: overlapping noisy box (should merge via NMS & preserve 4S confusion score!)
//   anchor 2: bottom-right AS corner (dual-corner merge into same AS card!)
//   anchor 3: separate KH card
const numAnchors = 4;
const channels = 4 + 52;
const data = new Float32Array(channels * numAnchors);
const setAnchor = (a, cx, cy, w, h, clsMap) => {
  data[0 * numAnchors + a] = cx;
  data[1 * numAnchors + a] = cy;
  data[2 * numAnchors + a] = w;
  data[3 * numAnchors + a] = h;
  for (const [ci, val] of Object.entries(clsMap)) {
    data[(4 + Number(ci)) * numAnchors + a] = val;
  }
};
setAnchor(0, 100, 100, 60, 80, { [idxAS]: 0.78, [idx10S]: 0.05 });
setAnchor(1, 102, 102, 60, 80, { [idxAS]: 0.62, [idx4S]: 0.24 });
setAnchor(2, 310, 310, 58, 78, { [idxAS]: 0.81 });
setAnchor(3, 250, 120, 60, 80, { [idxKH]: 0.66 });

const decoded = decodeYoloOutput(data, [1, channels, numAnchors], classes, {
  scale: 1,
  padX: 0,
  padY: 0,
  origW: 416,
  origH: 416,
});
assert.equal(decoded.length, 2, `Expected 2 distinct merged cards (AS & KH), got ${decoded.length}`);
assert.equal(decoded[0].primaryCard, 'AS');
assert.equal(decoded[0].boxes.length, 2, 'Expected dual-corner AS boxes to merge');
assert.equal(decoded[0].top3[1].code, '4S', 'NMS cluster should preserve runner-up 4S score');
assert.equal(decoded[0].top3[2].code, '10S', 'NMS cluster should preserve runner-up 10S score');
assert.equal(decoded[1].primaryCard, 'KH');

// Case D: Empty frame below confFloor
const emptyData = new Float32Array(channels * 5);
const emptyRes = decodeYoloOutput(emptyData, [1, channels, 5], classes, { origW: 416, origH: 416 });
assert.equal(emptyRes.length, 0);

// Case E: IoU sanity
assert.equal(Math.round(iou({ x1: 0, y1: 0, x2: 10, y2: 10 }, { x1: 0, y1: 0, x2: 10, y2: 10 }) * 100), 100);
assert.equal(Math.round(iou({ x1: 0, y1: 0, x2: 10, y2: 10 }, { x1: 20, y1: 20, x2: 30, y2: 30 }) * 100), 0);

console.log('   PASS: All detector decoding, NMS clustering, and dual-corner merge checks OK');

console.log('5) Verifying samples manifest and saved training metrics...');
const manifestPath = path.join(ROOT, 'samples', 'manifest.json');
assert.ok(fs.existsSync(manifestPath), 'Missing samples/manifest.json');
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
assert.equal(manifest.length, 12, `Expected 12 curated samples in manifest, got ${manifest.length}`);
for (const item of manifest) {
  const full = path.join(ROOT, item.src.replace(/^\.\//, ''));
  assert.ok(fs.existsSync(full), `Sample image missing: ${item.src}`);
  assert.ok(fs.statSync(full).size > 4000, `Sample image too small: ${item.src}`);
}

const metricsPath = path.join(ROOT, 'data', 'training-metrics.json');
if (fs.existsSync(metricsPath)) {
  const metrics = JSON.parse(fs.readFileSync(metricsPath, 'utf8'));
  assert.ok(Array.isArray(metrics.epochHistory) && metrics.epochHistory.length > 0, 'epochHistory must be non-empty');
  assert.ok(Array.isArray(metrics.onnxFormats) && metrics.onnxFormats.length === 3, 'Expected FP32/FP16/INT8 rows');
  assert.ok(metrics.deployedModel?.sizeMB > 0 && metrics.deployedModel.sizeMB < 25, 'Deployed model must fit under 25 MiB');
  console.log(`   PASS: ${manifest.length} samples + training-metrics.json (${metrics.epochHistory.length} epochs, ${metrics.deployedModel.sizeMB} MB) OK`);
} else {
  console.log(`   PASS: ${manifest.length} samples OK`);
}

console.log('5b) Language choice and font coverage...');
assert.equal(pickLanguage(['zh-HK', 'en']), 'zh');
assert.equal(pickLanguage(['en-US', 'zh-TW']), 'zh', 'Chinese anywhere in the list wins');
assert.equal(pickLanguage(['en-US', 'en']), 'en');
assert.equal(pickLanguage(['fr-FR']), 'zh');
const charset = new Set(fs.readFileSync(path.join(ROOT, 'fonts', 'charset.txt'), 'utf8'));
const shown = ['i18n.js', 'subtitle.js'].map((f) => fs.readFileSync(path.join(ROOT, 'js', f), 'utf8')).join('');
const uncovered = [...new Set(shown.match(/[\u3000-\u9fff\uff00-\uffef]/g))].filter((c) => !charset.has(c));
assert.deepEqual(uncovered, [], 'Run scripts/build_fonts.py: characters missing from the web fonts');
console.log('   PASS');

console.log('6) Checking deployed files and benchmark...');
assert.ok(fs.existsSync(path.join(ROOT, classesMeta.modelFile)), 'classes.json points at a missing model');
const minWasmPath = path.join(ROOT, 'vendor', 'ort', 'min-v1', 'ort-wasm-simd-threaded.wasm');
assert.ok(fs.existsSync(minWasmPath), 'Missing custom minimal WASM binary');
const minWasmBytes = fs.statSync(minWasmPath).size;
assert.ok(minWasmBytes < 2 * 1024 * 1024, `Minimal WASM unexpectedly large: ${minWasmBytes} bytes`);
const sw = fs.readFileSync(path.join(ROOT, 'sw.js'), 'utf8');
assert.ok(sw.includes(classesMeta.modelFile), 'sw.js does not cache the current model');
for (const [, file] of sw.matchAll(/'(\.\/[^']+\.\w+)'/g)) {
  assert.ok(fs.existsSync(path.join(ROOT, file)), `sw.js lists a missing file: ${file}`);
}
const bench = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'benchmark.json'), 'utf8'));
for (const [rank, r] of Object.entries(bench.recallByRank)) {
  assert.ok(r.recall > 0.5, `Model misses most cards of rank ${rank}: ${r.found}/${r.total}`);
}
console.log('   PASS');

console.log('7) Checking loopable background music asset and loop bounds...');
const bgmPath = path.join(ROOT, 'audio', 'bgm.mp3');
assert.ok(fs.existsSync(bgmPath), 'Missing audio/bgm.mp3');
const bgmBytes = fs.readFileSync(bgmPath);
assert.ok(bgmBytes.length >= 20_000 && bgmBytes.length <= 2 * 1024 * 1024, `Unexpected audio/bgm.mp3 size: ${bgmBytes.length}`);
const isId3 = bgmBytes.toString('latin1', 0, 3) === 'ID3';
const isFrameSync = bgmBytes[0] === 0xff && (bgmBytes[1] & 0xe0) === 0xe0;
assert.ok(isId3 || isFrameSync, 'audio/bgm.mp3 does not start with a valid MP3 header');
const exactBounds = computeLoopBounds(BGM_LOOP_DURATION + 2 * BGM_LOOP_PAD);
assert.deepEqual(exactBounds, { loopStart: BGM_LOOP_PAD, loopEnd: BGM_LOOP_PAD + BGM_LOOP_DURATION });
const safariPaddedBounds = computeLoopBounds(BGM_LOOP_DURATION + 2 * BGM_LOOP_PAD + 0.048);
assert.deepEqual(safariPaddedBounds, { loopStart: BGM_LOOP_PAD, loopEnd: BGM_LOOP_PAD + BGM_LOOP_DURATION });
const shortDur = Math.max(0.5, BGM_LOOP_DURATION * 0.5);
assert.deepEqual(computeLoopBounds(shortDur), { loopStart: 0, loopEnd: shortDur });
assert.ok(sw.includes("'./audio/bgm.mp3'"), 'sw.js does not cache ./audio/bgm.mp3');
assert.ok(sw.includes("'./js/bgm.js'"), 'sw.js does not cache ./js/bgm.js');
console.log(`   PASS: audio/bgm.mp3 (${bgmBytes.length} bytes), loop=[${BGM_LOOP_PAD}, ${BGM_LOOP_PAD + BGM_LOOP_DURATION}]s OK`);

console.log('8) Checking voice sprite integrity, planVoiceClips, and voice API...');
const spriteMetaPath = path.join(ROOT, 'audio', 'voice-sprite.json');
const spriteMp3Path = path.join(ROOT, 'audio', 'voice-sprite.mp3');
assert.ok(fs.existsSync(spriteMetaPath), 'Missing audio/voice-sprite.json');
assert.ok(fs.existsSync(spriteMp3Path), 'Missing audio/voice-sprite.mp3');
const spriteBytes = fs.statSync(spriteMp3Path).size;
assert.ok(spriteBytes > 50_000 && spriteBytes < 5 * 1024 * 1024, `Unexpected voice-sprite.mp3 size: ${spriteBytes} bytes`);
const spriteMeta = JSON.parse(fs.readFileSync(spriteMetaPath, 'utf8'));
assert.equal(spriteMeta.src, './audio/voice-sprite.mp3');
const expectedVoiceKeys = [
  ...Array.from({ length: 100 }, (_, i) => `p${i + 1}`),
  ...RANKS.flatMap((r) => SUITS.map((s) => `${r}${s}`)),
  'none',
];
assert.equal(Object.keys(spriteMeta.clips).length, 153, `Expected 153 voice clips, got ${Object.keys(spriteMeta.clips).length}`);
const intervals = [];
for (const k of expectedVoiceKeys) {
  const span = spriteMeta.clips[k];
  assert.ok(Array.isArray(span) && span.length === 2, `Missing or invalid span for ${k}`);
  const [start, dur] = span;
  assert.ok(Number.isFinite(start) && start >= 0, `Bad start for ${k}: ${start}`);
  assert.ok(Number.isFinite(dur) && dur >= 0.2 && dur <= 5.0, `Bad duration for ${k}: ${dur}`);
  intervals.push([k, start, start + dur]);
}
intervals.sort((a, b) => a[1] - b[1]);
for (let i = 1; i < intervals.length; i++) {
  assert.ok(intervals[i][1] >= intervals[i - 1][2] - 0.001, `Overlapping voice clips: ${intervals[i - 1][0]} and ${intervals[i][0]}`);
}
assert.deepEqual(
  planVoiceClips([
    { rank: 'A', suit: 'S', percent: 78 },
    { rank: '4', suit: 'S', percent: 20 },
    { rank: '10', suit: 'S', percent: 5 },
  ]),
  [['p78', 'AS'], ['p20', '4S'], ['p5', '10S']]
);
assert.deepEqual(planVoiceClips([{ rank: 'K', suit: 'D', percent: 140 }, { rank: '2', suit: 'C', percent: 0 }]), [['p100', 'KD']]);
assert.deepEqual(planVoiceClips([]), [['none']]);
assert.ok(sw.includes("'./audio/voice-sprite.json'"), 'sw.js does not cache ./audio/voice-sprite.json');
assert.ok(sw.includes("'./audio/voice-sprite.mp3'"), 'sw.js does not cache ./audio/voice-sprite.mp3');
assert.ok('onSpeaking' in voice, 'voice.onSpeaking must exist');
assert.equal(typeof voice.speakResult, 'function', 'voice.speakResult must be a function');
assert.equal(typeof voice.preload, 'function', 'voice.preload must be a function');
assert.doesNotThrow(() => voice.stop());
console.log(`   PASS: 153/153 clips valid, non-overlapping, ${(spriteBytes / 1024).toFixed(1)} KiB MP3, voice API OK`);

console.log('\nALL LOGIC TESTS PASSED!');
