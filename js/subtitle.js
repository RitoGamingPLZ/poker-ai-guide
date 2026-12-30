/**
 * Dynamic Hong Kong movie subtitle formatter (God of Gamblers II / 賭俠 style).
 * Example: 七十八巴仙係黑桃煙士，二十巴仙係黑桃四，五巴仙係黑桃十
 */

const SUIT_HK = {
  S: '黑桃',
  H: '紅心',
  D: '階磚',
  C: '梅花',
};

const RANK_HK = {
  A: '煙士',
  2: '二',
  3: '三',
  4: '四',
  5: '五',
  6: '六',
  7: '七',
  8: '八',
  9: '九',
  10: '十',
  J: '積',
  Q: '女皇',
  K: '傾',
};

const SUIT_EN = { S: 'Spades', H: 'Hearts', D: 'Diamonds', C: 'Clubs' };
const RANK_EN = { A: 'Ace', J: 'Jack', Q: 'Queen', K: 'King' };

const DIGITS_ZH = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

export function numberToChinese(n) {
  const v = Math.max(0, Math.min(100, Math.round(Number(n) || 0)));
  if (v === 100) return '一百';
  if (v < 10) return DIGITS_ZH[v];
  if (v === 10) return '十';
  if (v < 20) return `十${DIGITS_ZH[v % 10]}`;
  const tens = Math.floor(v / 10);
  const ones = v % 10;
  return ones === 0 ? `${DIGITS_ZH[tens]}十` : `${DIGITS_ZH[tens]}十${DIGITS_ZH[ones]}`;
}

/** One phrase per card, e.g. ['七十八巴仙係黑桃煙士', '二十巴仙係黑桃四']. Cards at 0% are left out. */
export function moviePhrases(top3) {
  const shown = (top3 || []).slice(0, 3).filter((item) => item.percent > 0);
  if (shown.length === 0) return ['睇唔到張牌', '請再影過'];
  return shown.map((item) => `${numberToChinese(item.percent)}巴仙係${SUIT_HK[item.suit]}${RANK_HK[item.rank]}`);
}

/** The same line in English, for users whose browser is set to English. */
export function englishSubtitle(top3) {
  const shown = (top3 || []).slice(0, 3).filter((item) => item.percent > 0);
  if (shown.length === 0) return "Can't see the card. Please take another photo.";
  return shown
    .map((item) => `${Math.round(item.percent)}% it's the ${RANK_EN[item.rank] || item.rank} of ${SUIT_EN[item.suit]}`)
    .join(', ');
}

export function formatMovieSubtitle(top3) {
  return moviePhrases(top3).join('，');
}
