/** The film's cards: 71 x 96 pixel-art images in cards/, one per card. */
const SUITS = { S: 'spades', C: 'clubs', H: 'hearts', D: 'diamonds' };

export function normalizeCardCode(rawCode) {
  const match = String(rawCode ?? '').trim().toUpperCase().match(/^(10|[02-9TAJQK])([SHDC])$/);
  if (!match) throw new Error(`Unknown card code: ${rawCode}`);
  const rank = /^[0T]$/.test(match[1]) ? '10' : match[1];
  return { code: rank + match[2], rank, suit: match[2] };
}

export function renderCard(rawCode) {
  const { code, rank, suit } = normalizeCardCode(rawCode);
  return `<img class="row-card" src="./cards/${code}.png" width="71" height="96" alt="${rank} of ${SUITS[suit]}">`;
}
