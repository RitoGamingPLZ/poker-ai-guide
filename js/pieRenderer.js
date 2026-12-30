/**
 * Two-colour pie from the film's screen: blue slice = this card, red = the rest,
 * pale halo around the disc, chunky yellow digits. Each row starts its slice elsewhere.
 */
import { pixelTextPath } from './pixelFont.js';

const BLUE = '#2450c4';
const RED = '#bf302f';
const YELLOW = '#e3d36c';
const HALO = '#cfe6ea';
const C = 80;
const R = 74;

function wedge(startDeg, sweepDeg) {
  const point = (deg) => {
    const rad = ((deg - 90) * Math.PI) / 180;
    return `${(C + R * Math.cos(rad)).toFixed(2)} ${(C + R * Math.sin(rad)).toFixed(2)}`;
  };
  return `M${C} ${C}L${point(startDeg)}A${R} ${R} 0 ${sweepDeg > 180 ? 1 : 0} 1 ${point(startDeg + sweepDeg)}Z`;
}

export function renderPieSvg(percent, rowIndex = 0, { className = '' } = {}) {
  const pct = Math.max(0, Math.min(100, Math.round(Number(percent) || 0)));
  const sweep = pct * 3.6;
  // Row 1: red gap centred near the top. Row 2: slice ends just before 12. Row 3: slice at lower left.
  const start = [(360 - sweep) / 2 - 5, -4 - sweep, 190][rowIndex] ?? 0;
  const disc = `<circle cx="${C}" cy="${C}" r="${R}" fill="${pct === 100 ? BLUE : RED}"/>`;
  const slice = pct > 0 && pct < 100 ? `<path d="${wedge(start, sweep)}" fill="${BLUE}"/>` : '';
  const label = `${pct}%`;
  const [tx, ty] = [[84, 112], [78, 53], [92, 119]][rowIndex] ?? [80, 80];
  const px = label.length > 3 ? 2.7 : 3.2;

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160" class="${className}" role="img" aria-label="${pct} percent" data-percent="${pct}"><circle cx="${C}" cy="${C}" r="78" fill="${HALO}"/>${disc}${slice}<path shape-rendering="crispEdges" fill="${YELLOW}" d="${pixelTextPath(label, label.length > 3 ? 80 : tx, ty, px, 3.7)}"/></svg>`;
}
