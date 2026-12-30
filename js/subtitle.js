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

export function formatMovieSubtitle(top3) {
  if (!Array.isArray(top3) || top3.length === 0) {
    return '電腦偵測唔到啤牌，請調校角度再試';
  }
  const phrases = top3.slice(0, 3).map((item, idx) => {
    const pctText = numberToChinese(item.percent);
    const cardText = `${SUIT_HK[item.suit] || ''}${RANK_HK[item.rank] || item.rank}`;
    const verb = idx === 0 ? '係' : '係';
    return `${pctText}巴仙${verb}${cardText}`;
  });
  return phrases.join('，');
}
