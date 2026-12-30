/** Bitmaps as SVG paths, and the EGA screen digits the film uses on its pie charts. */

/** One path covering every cell of `rows` that equals `ink`, top-left at (x, y). */
export function bitmapPath(rows, x, y, ink = '#', w = 1, h = 1) {
  let d = '';
  rows.forEach((row, r) => {
    for (let c = 0; c < row.length; c++) {
      if (row[c] !== ink) continue;
      const from = c;
      while (row[c + 1] === ink) c++;
      const run = +((c - from + 1) * w).toFixed(2);
      d += `M${+(x + from * w).toFixed(2)} ${+(y + r * h).toFixed(2)}h${run}v${h}h${-run}z`;
    }
  });
  return d;
}

const hex = (s) => s.match(/../g).map((b) => parseInt(b, 16).toString(2).padStart(8, '0').replace(/1/g, '#').slice(0, 7));

const DIGITS = {
  0: hex('7CC6C6C6C6C6C6C67C'),
  1: hex('18387818181818187E'),
  2: hex('7CC606060C183060FE'),
  3: hex('7CC606063C0606C67C'),
  4: hex('0C1C3C6CCCFE0C0C1E'),
  5: hex('FEC0C0C0FC0606C67C'),
  6: hex('3860C0C0FCC6C6C67C'),
  7: hex('FE06060C1818303030'),
  8: hex('7CC6C6C67CC6C6C67C'),
  9: hex('7CC6C6C67E06060C78'),
  '?': hex('7CC6C60C1818001818'),
  '%': [
    '.###......##',
    '##.##....##.',
    '##.##...##..',
    '##.##.##....',
    '.###.##.###.',
    '...##..##.##',
    '..##...##.##',
    '.##....##.##',
    '##......###.',
  ],
};
const ROWS = 9;
const GAP = 1.6;

/** `text` centred on (cx, cy), each pixel `w` by `h`. */
export function pixelTextPath(text, cx, cy, w, h = w) {
  const glyphs = [...String(text)].map((ch) => DIGITS[ch]);
  const width = glyphs.reduce((sum, g) => sum + g[0].length + GAP, -GAP);
  let x = cx - (width * w) / 2;
  let d = '';
  for (const g of glyphs) {
    d += bitmapPath(g, x, cy - (ROWS * h) / 2, '#', w, h);
    x += (g[0].length + GAP) * w;
  }
  return d;
}
