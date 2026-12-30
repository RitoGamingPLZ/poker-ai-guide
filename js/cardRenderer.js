/**
 * Vintage 1990s God of Gamblers II (賭俠) playing card SVG renderer.
 * Supports all 52 standard French playing cards with ornate Ace of Spades,
 * classic pip layouts (including 4♠ and condensed-10 10♠ matching the film),
 * and retro framed court cards (J, Q, K).
 */

const SUIT_META = {
  S: { name: 'spade', symbol: '♠', color: '#182132', isRed: false },
  C: { name: 'club', symbol: '♣', color: '#182132', isRed: false },
  H: { name: 'heart', symbol: '♥', color: '#c22929', isRed: true },
  D: { name: 'diamond', symbol: '♦', color: '#c22929', isRed: true },
};

const VALID_RANKS = new Set(['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']);

// Standard French deck pip coordinates [xPct, yPct, invert180]
// Matches classic movie 4♠ (wide upper/lower pairs) and 10♠ (2-1-2 / 2-1-2)
const PIP_LAYOUTS = {
  2: [[50, 26, false], [50, 74, true]],
  3: [[50, 23, false], [50, 50, false], [50, 77, true]],
  4: [[32, 24, false], [68, 24, false], [32, 76, true], [68, 76, true]],
  5: [[32, 24, false], [68, 24, false], [50, 50, false], [32, 76, true], [68, 76, true]],
  6: [
    [32, 23, false], [68, 23, false],
    [32, 50, false], [68, 50, false],
    [32, 77, true], [68, 77, true],
  ],
  7: [
    [32, 21, false], [68, 21, false],
    [50, 35, false],
    [32, 50, false], [68, 50, false],
    [32, 79, true], [68, 79, true],
  ],
  8: [
    [32, 20, false], [68, 20, false],
    [50, 34, false],
    [32, 50, false], [68, 50, false],
    [50, 66, true],
    [32, 80, true], [68, 80, true],
  ],
  9: [
    [32, 19, false], [68, 19, false],
    [32, 39, false], [68, 39, false],
    [50, 50, false],
    [32, 61, true], [68, 61, true],
    [32, 81, true], [68, 81, true],
  ],
  10: [
    [32, 19, false], [68, 19, false],
    [50, 30, false],
    [32, 41, false], [68, 41, false],
    [32, 59, true], [68, 59, true],
    [50, 70, true],
    [32, 81, true], [68, 81, true],
  ],
};

export function normalizeCardCode(rawCode) {
  if (!rawCode || typeof rawCode !== 'string') {
    return { code: 'AS', rank: 'A', suit: 'S' };
  }
  const s = rawCode.trim().toUpperCase().replace(/\s+/g, '');
  // Handle common alternative labels like "10_of_spades" or "ACE_SPADES"
  let rank = '';
  let suit = '';
  if (s.length === 2) {
    rank = s[0] === '0' || s[0] === 'T' ? '10' : s[0];
    suit = s[1];
  } else if (s.length === 3 && s.startsWith('10')) {
    rank = '10';
    suit = s[2];
  } else {
    const match = s.match(/^(10|[2-9]|[AJQK])([SHDC])$/);
    if (match) {
      rank = match[1];
      suit = match[2];
    }
  }
  if (!VALID_RANKS.has(rank) || !SUIT_META[suit]) {
    return { code: 'AS', rank: 'A', suit: 'S' };
  }
  return { code: `${rank}${suit}`, rank, suit };
}

function suitPath(suit) {
  // Normalized inside [-10, -10, 20, 20] box centered at (0,0)
  switch (suit) {
    case 'S':
      return 'M 0 -9.5 C 2.2 -5.5 8.5 -2.2 8.5 2.4 C 8.5 5.6 5.9 7.6 3.2 7.2 C 2.1 7.0 1.3 6.3 0.9 5.5 C 1.0 7.6 1.8 8.8 3.2 9.6 L -3.2 9.6 C -1.8 8.8 -1.0 7.6 -0.9 5.5 C -1.3 6.3 -2.1 7.0 -3.2 7.2 C -5.9 7.6 -8.5 5.6 -8.5 2.4 C -8.5 -2.2 -2.2 -5.5 0 -9.5 Z';
    case 'H':
      return 'M 0 9.0 C -1.6 7.4 -8.8 2.2 -8.8 -2.8 C -8.8 -6.4 -5.9 -8.6 -3.0 -8.6 C -1.4 -8.6 -0.4 -7.7 0 -6.4 C 0.4 -7.7 1.4 -8.6 3.0 -8.6 C 5.9 -8.6 8.8 -6.4 8.8 -2.8 C 8.8 2.2 1.6 7.4 0 9.0 Z';
    case 'D':
      return 'M 0 -9.5 L 7.4 0 L 0 9.5 L -7.4 0 Z';
    case 'C':
    default:
      return 'M 0 -9.2 C 2.7 -9.2 4.6 -7.2 4.6 -4.6 C 4.6 -3.2 4.0 -2.0 3.0 -1.2 C 3.8 -1.8 4.8 -2.1 5.9 -2.1 C 8.2 -2.1 9.6 -0.2 9.6 2.1 C 9.6 4.5 7.9 6.3 5.5 6.3 C 3.7 6.3 2.2 5.4 1.3 4.0 C 1.3 6.9 2.0 8.5 3.6 9.5 L -3.6 9.5 C -2.0 8.5 -1.3 6.9 -1.3 4.0 C -2.2 5.4 -3.7 6.3 -5.5 6.3 C -7.9 6.3 -9.6 4.5 -9.6 2.1 C -9.6 -0.2 -8.2 -2.1 -5.9 -2.1 C -4.8 -2.1 -3.8 -1.8 -3.0 -1.2 C -4.0 -2.0 -4.6 -3.2 -4.6 -4.6 C -4.6 -7.2 -2.7 -9.2 0 -9.2 Z';
  }
}

function renderPip(suit, x, y, scale, color, invert = false) {
  const rot = invert ? ' rotate(180)' : '';
  return `<path d="${suitPath(suit)}" fill="${color}" transform="translate(${x.toFixed(1)}, ${y.toFixed(1)}) scale(${scale.toFixed(3)})${rot}" />`;
}

function renderOrnateAceSpade(color) {
  // Inspired directly by the intricate filigree Ace of Spades in God of Gamblers II
  return `
    <g transform="translate(50, 69)">
      <path d="M 0 -31 C 7 -18 26 -8 26 7 C 26 17 18 23 10 22 C 6.5 21.5 4 19.3 2.5 16.5 C 3.0 23.5 5.8 28.0 10.5 31.2 L -10.5 31.2 C -5.8 28.0 -3.0 23.5 -2.5 16.5 C -4 19.3 -6.5 21.5 -10 22 C -18 23 -26 17 -26 7 C -26 -8 -7 -18 0 -31 Z" fill="${color}" />
      <path d="M 0 -24 C 5.5 -14 20.5 -5.8 20.5 6.2 C 20.5 13.4 14.8 17.5 9.2 16.8 C 5.5 16.4 2.4 14.2 0 11.2 C -2.4 14.2 -5.5 16.4 -9.2 16.8 C -14.8 17.5 -20.5 13.4 -20.5 6.2 C -20.5 -5.8 -5.5 -14 0 -24 Z" fill="none" stroke="#e6ecef" stroke-width="1.6" />
      <circle cx="0" cy="-2" r="9.6" fill="none" stroke="#e6ecef" stroke-width="1.3" stroke-dasharray="2.1 1.4" />
      <path d="M 0 -18 C 3.2 -10 13.5 -3.6 13.5 5.2 C 13.5 10.5 8.8 12.6 5.2 11.5 C 2.8 10.8 1.2 9.2 0 7.2 C -1.2 9.2 -2.8 10.8 -5.2 11.5 C -8.8 12.6 -13.5 10.5 -13.5 5.2 C -13.5 -3.6 -3.2 -10 0 -18 Z" fill="none" stroke="#e6ecef" stroke-width="1.2" />
      <path d="M 0 -10.5 L 3.4 -4.5 L 9.8 -2 L 4.5 2.4 L 6.0 8.8 L 0 5.4 L -6.0 8.8 L -4.5 2.4 L -9.8 -2 L -3.4 -4.5 Z" fill="#e6ecef" />
      <circle cx="0" cy="-1" r="3.4" fill="${color}" />
      <circle cx="0" cy="-1" r="1.4" fill="#e6ecef" />
      <path d="M -14 2 C -17 7 -14 13 -8.5 13.2" fill="none" stroke="#e6ecef" stroke-width="1.1" stroke-linecap="round" />
      <path d="M 14 2 C 17 7 14 13 8.5 13.2" fill="none" stroke="#e6ecef" stroke-width="1.1" stroke-linecap="round" />
      <path d="M -5 25 L 0 18 L 5 25" fill="none" stroke="#e6ecef" stroke-width="1.2" />
    </g>
  `;
}

function renderCourtCard(rank, suit, color) {
  const accent = suit === 'H' || suit === 'D' ? '#1f4cc9' : '#ba332b';
  const gold = '#c8a33a';
  const crown =
    rank === 'K'
      ? `<path d="M -12 3 L -15 -8 L -6 -2 L 0 -11 L 6 -2 L 15 -8 L 12 3 Z" fill="${gold}" stroke="#182132" stroke-width="1.2" />`
      : rank === 'Q'
        ? `<path d="M -11 3 L -13 -6 L -5 -1 L 0 -10 L 5 -1 L 13 -6 L 11 3 Z" fill="${gold}" stroke="#182132" stroke-width="1.2" /><circle cx="0" cy="-11" r="2" fill="${accent}" />`
        : `<path d="M -11 3 L -9 -7 L 9 -7 L 11 3 Z" fill="${accent}" stroke="#182132" stroke-width="1.2" /><path d="M -13 -3 L 13 -3" stroke="${gold}" stroke-width="2" />`;

  return `
    <g>
      <rect x="21" y="21" width="58" height="98" rx="2" fill="#dce5e9" stroke="#243542" stroke-width="1.6" />
      <rect x="24" y="24" width="52" height="92" fill="none" stroke="${accent}" stroke-width="1" stroke-dasharray="3 2" />
      <line x1="24" y1="70" x2="76" y2="70" stroke="${gold}" stroke-width="1.4" />
      <!-- Upper figure -->
      <g transform="translate(50, 50)">
        ${crown}
        <rect x="-11" y="4" width="22" height="12" rx="1" fill="${color}" />
        <rect x="-6" y="7" width="12" height="6" fill="${gold}" opacity="0.85" />
        <circle cx="-4" cy="10" r="1.1" fill="#e6ecef" />
        <circle cx="4" cy="10" r="1.1" fill="#e6ecef" />
      </g>
      <!-- Lower inverted figure -->
      <g transform="translate(50, 90) rotate(180)">
        ${crown}
        <rect x="-11" y="4" width="22" height="12" rx="1" fill="${accent}" />
        <rect x="-6" y="7" width="12" height="6" fill="${gold}" opacity="0.85" />
      </g>
      <!-- Center badge -->
      <rect x="35" y="61" width="30" height="18" rx="2" fill="#e6ecef" stroke="#243542" stroke-width="1.2" />
      <text x="50" y="74.8" text-anchor="middle" font-family="Times New Roman, Times, Georgia, serif" font-weight="700" font-size="14" fill="${color}">${rank}</text>
      ${renderPip(suit, 31, 31, 0.56, color, false)}
      ${renderPip(suit, 69, 109, 0.56, color, true)}
    </g>
  `;
}

function renderCornerIndex(rank, suit, color, isBottom = false) {
  const rankEl =
    rank === '10'
      ? `<text x="11.5" y="21" text-anchor="middle" font-family="Times New Roman, Times, Georgia, serif" font-weight="700" font-size="16" letter-spacing="-1.6" textLength="13" lengthAdjust="spacingAndGlyphs" fill="${color}">10</text>`
      : `<text x="11.5" y="21.5" text-anchor="middle" font-family="Times New Roman, Times, Georgia, serif" font-weight="700" font-size="18.5" fill="${color}">${rank}</text>`;
  const pip = renderPip(suit, 11.5, 31.5, 0.54, color, false);
  if (isBottom) {
    return `<g transform="rotate(180 50 70)">${rankEl}${pip}</g>`;
  }
  return `<g>${rankEl}${pip}</g>`;
}

export function renderCardSvg(rawCode, options = {}) {
  const { code, rank, suit } = normalizeCardCode(rawCode);
  const meta = SUIT_META[suit];
  const cls = options.className ? ` class="${options.className}"` : '';
  const aria = `${rank} of ${meta.name}s (${code})`;

  let centerArtwork = '';
  if (code === 'AS') {
    centerArtwork = renderOrnateAceSpade(meta.color);
  } else if (rank === 'A') {
    centerArtwork = renderPip(suit, 50, 70, 2.35, meta.color, false);
  } else if (rank === 'J' || rank === 'Q' || rank === 'K') {
    centerArtwork = renderCourtCard(rank, suit, meta.color);
  } else {
    const layout = PIP_LAYOUTS[Number(rank)] || [];
    const pipScale = Number(rank) >= 9 ? 0.96 : Number(rank) >= 7 ? 1.04 : 1.15;
    centerArtwork = layout
      .map(([px, py, inv]) => renderPip(suit, px, py, pipScale, meta.color, inv))
      .join('');
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 140"${cls} role="img" aria-label="${aria}" data-card="${code}">
  <rect x="1.5" y="1.5" width="97" height="137" rx="5.5" ry="5.5" fill="#e6ecef" stroke="#243542" stroke-width="2" />
  ${renderCornerIndex(rank, suit, meta.color, false)}
  ${renderCornerIndex(rank, suit, meta.color, true)}
  ${centerArtwork}
</svg>`;
}
