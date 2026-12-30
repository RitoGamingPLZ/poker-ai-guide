/**
 * Exact God of Gamblers II (賭俠) 2-color pie chart SVG renderer
 * with chunky 1990s 8-bit yellow pixel bitmap digits (#ddd068).
 *
 * Colors taken directly from the movie CRT frame:
 *   Blue slice (probability): #1f4cc9
 *   Red slice (remainder):    #ba332b
 *   Pixel text:               #ddd068
 */

const BLUE = '#1f4cc9';
const RED = '#ba332b';
const PIXEL_YELLOW = '#ddd068';
const PIXEL_SHADOW = '#10243d';

// 5x7 crisp bitmap glyphs for 0-9 and %
const GLYPHS = {
  '0': [
    '01110',
    '10001',
    '10011',
    '10101',
    '11001',
    '10001',
    '01110',
  ],
  '1': [
    '00100',
    '01100',
    '00100',
    '00100',
    '00100',
    '00100',
    '01110',
  ],
  '2': [
    '01110',
    '10001',
    '00001',
    '00110',
    '01000',
    '10000',
    '11111',
  ],
  '3': [
    '01110',
    '10001',
    '00001',
    '00110',
    '00001',
    '10001',
    '01110',
  ],
  '4': [
    '00010',
    '00110',
    '01010',
    '10010',
    '11111',
    '00010',
    '00010',
  ],
  '5': [
    '11111',
    '10000',
    '11110',
    '00001',
    '00001',
    '10001',
    '01110',
  ],
  '6': [
    '01110',
    '10000',
    '11110',
    '10001',
    '10001',
    '10001',
    '01110',
  ],
  '7': [
    '11111',
    '00001',
    '00010',
    '00100',
    '01000',
    '01000',
    '01000',
  ],
  '8': [
    '01110',
    '10001',
    '10001',
    '01110',
    '10001',
    '10001',
    '01110',
  ],
  '9': [
    '01110',
    '10001',
    '10001',
    '01111',
    '00001',
    '00010',
    '01100',
  ],
  '%': [
    '11001',
    '11010',
    '00010',
    '00100',
    '01000',
    '01011',
    '10011',
  ],
};

function clampPercent(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(100, Math.round(n)));
}

function polarToCartesian(cx, cy, r, angleDeg) {
  // 0 deg = 12 o'clock, positive clockwise
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: cx + r * Math.cos(rad),
    y: cy + r * Math.sin(rad),
  };
}

function wedgePath(cx, cy, r, startDeg, sweepDeg) {
  if (sweepDeg <= 0) return '';
  if (sweepDeg >= 360) {
    return `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx} ${cy + r} A ${r} ${r} 0 1 1 ${cx} ${cy - r} Z`;
  }
  const endDeg = startDeg + sweepDeg;
  const start = polarToCartesian(cx, cy, r, startDeg);
  const end = polarToCartesian(cx, cy, r, endDeg);
  const largeArc = sweepDeg > 180 ? 1 : 0;
  return `M ${cx.toFixed(2)} ${cy.toFixed(2)} L ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${r} ${r} 0 ${largeArc} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)} Z`;
}

function renderPixelText(text, centerX, centerY, pixelSize) {
  const chars = text.split('');
  const charW = 5;
  const gap = 1;
  const totalCols = chars.length * charW + Math.max(0, chars.length - 1) * gap;
  const totalW = totalCols * pixelSize;
  const totalH = 7 * pixelSize;
  const originX = centerX - totalW / 2;
  const originY = centerY - totalH / 2;

  let shadowRects = '';
  let fgRects = '';
  let colCursor = 0;

  for (const ch of chars) {
    const bitmap = GLYPHS[ch];
    if (!bitmap) {
      colCursor += charW + gap;
      continue;
    }
    for (let row = 0; row < 7; row++) {
      const line = bitmap[row];
      for (let col = 0; col < 5; col++) {
        if (line[col] === '1') {
          const x = originX + (colCursor + col) * pixelSize;
          const y = originY + row * pixelSize;
          shadowRects += `<rect x="${(x + pixelSize * 0.35).toFixed(1)}" y="${(y + pixelSize * 0.35).toFixed(1)}" width="${pixelSize.toFixed(1)}" height="${pixelSize.toFixed(1)}" fill="${PIXEL_SHADOW}" opacity="0.28"/>`;
          fgRects += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${pixelSize.toFixed(1)}" height="${pixelSize.toFixed(1)}" fill="${PIXEL_YELLOW}"/>`;
        }
      }
    }
    colCursor += charW + gap;
  }

  return `<g shape-rendering="crispEdges">${shadowRects}${fgRects}</g>`;
}

/**
 * Render one movie-accurate pie chart.
 * @param {number} percent 0..100 integer probability
 * @param {number} rowIndex 0 (top/78%), 1 (mid/20%), 2 (bot/5%) for exact slice orientations
 * @param {object} options { className?: string }
 */
export function renderPieSvg(percent, rowIndex = 0, options = {}) {
  const pct = clampPercent(percent);
  const cx = 80;
  const cy = 80;
  const r = 76;
  const cls = options.className ? ` class="${options.className}"` : '';

  let sliceMarkup = '';
  if (pct === 0) {
    sliceMarkup = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${RED}" />`;
  } else if (pct === 100) {
    sliceMarkup = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${BLUE}" />`;
  } else if (rowIndex === 0) {
    // Movie Row 1 (78%): Red remainder wedge centered around 12 o'clock, Blue fills the bottom & sides
    const remSweep = ((100 - pct) / 100) * 360;
    const redStart = -remSweep / 2;
    sliceMarkup = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${BLUE}" />`
      + `<path d="${wedgePath(cx, cy, r, redStart, remSweep)}" fill="${RED}" />`;
  } else if (rowIndex === 1) {
    // Movie Row 2 (20%): Blue wedge sweeps CCW from 12 o'clock into upper-left quadrant
    const blueSweep = (pct / 100) * 360;
    const blueStart = -blueSweep;
    sliceMarkup = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${RED}" />`
      + `<path d="${wedgePath(cx, cy, r, blueStart, blueSweep)}" fill="${BLUE}" />`;
  } else {
    // Movie Row 3 (5%): Blue sliver near bottom-left (~200 deg)
    const blueSweep = (pct / 100) * 360;
    const blueStart = 196;
    sliceMarkup = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${RED}" />`
      + `<path d="${wedgePath(cx, cy, r, blueStart, blueSweep)}" fill="${BLUE}" />`;
  }

  // Authentic vertical placement from the movie screenshot
  const label = `${pct}%`;
  const textY = rowIndex === 0 ? 110 : rowIndex === 1 ? 56 : 122;
  const textX = rowIndex === 2 && label.length <= 2 ? 96 : 80;
  const pxSize = label.length >= 4 ? 4.4 : 5.3;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160"${cls} role="img" aria-label="${pct} percent" data-percent="${pct}">
  ${sliceMarkup}
  ${renderPixelText(label, textX, textY, pxSize)}
</svg>`;
}
