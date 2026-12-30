/** Traditional Chinese first. English only for browsers that list English and no Chinese. */
const STRINGS = {
  zh: {
    title: '賭俠 AI：這張是什麼牌？',
    ask: '這張是什麼牌？',
    hint: '整張牌，或只露一角也可以。',
    samples: '或試試這些',
    sampleAlt: '示範相片',
    add: '影相或選相片',
    loading: '準備中',
    reading: '辨識中',
    closer: '放大再看',
    badImage: '打不開這張相片，請改用 JPG 或 PNG。',
    failed: '出了點問題，請再試一次。',
    again: '◀ 再看一張',
    sound: '聲音',
    none: '找不到牌',
    noneHint: '請靠近一點，或加點光。',
  },
  en: {
    title: '賭俠 AI: what is this card?',
    ask: 'What is this card?',
    hint: 'The whole card, or just a corner.',
    samples: 'Or try one of these',
    sampleAlt: 'Sample photo',
    add: 'Take or choose a photo',
    loading: 'Warming up',
    reading: 'Reading the card',
    closer: 'Looking closer',
    badImage: 'That photo could not be opened. Try a JPG or PNG.',
    failed: 'Something went wrong. Try again.',
    again: '◀ Another card',
    sound: 'Sound',
    none: 'No card found',
    noneHint: 'Move closer, or use more light.',
  },
};

export function pickLanguage(browserLanguages = []) {
  const langs = browserLanguages.map((l) => l.toLowerCase());
  if (langs.some((l) => /^(zh|yue)/.test(l))) return 'zh';
  return langs.some((l) => l.startsWith('en')) ? 'en' : 'zh';
}

export const lang = pickLanguage(globalThis.navigator?.languages);
export const t = STRINGS[lang];
