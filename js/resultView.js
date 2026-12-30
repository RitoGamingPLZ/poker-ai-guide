/** Screen 2: the film's probability screen. Three rows of card, caption and pie. */
import { renderCard } from './cardRenderer.js';
import { renderPieSvg } from './pieRenderer.js';
import { moviePhrases } from './subtitle.js';
import { t } from './i18n.js';
import { voice } from './voice.js';

const COUNT_UP_MS = 540;

export function createResultView(container, { onScanAgain }) {
  let raf = 0;

  container.innerHTML = `
    <div class="result">
      <div class="rows" id="rows"></div>
      <p class="subtitle" id="subtitle" lang="zh-HK"></p>
      <button type="button" class="link again" id="again">${t.again}</button>
    </div>`;

  const $ = (sel) => container.querySelector(sel);

  function render(top3) {
    cancelAnimationFrame(raf);
    $('#rows').innerHTML = top3.length
      ? top3
          .map(
            (item, i) => `
        <div class="row">
          ${renderCard(item.code)}
          <p class="row-caption" lang="en">The percentage of this card</p>
          <div class="row-pie">${renderPieSvg(0, i)}</div>
        </div>`
          )
          .join('')
      : `<div class="none"><h1>${t.none}</h1><p>${t.noneHint}</p></div>`;

    const phrases = moviePhrases(top3);
    $('#subtitle').innerHTML = phrases
      .map((phrase, i, all) => `<span>${phrase}${i < all.length - 1 ? '，' : ''}</span>`)
      .join('<wbr>');

    voice.speak(phrases.join('，'));

    const pies = [...container.querySelectorAll('.row-pie')];
    const start = performance.now();
    const tick = (now) => {
      const t = Math.min(1, Math.max(0, (now - start) / COUNT_UP_MS));
      const eased = 1 - (1 - t) ** 3;
      pies.forEach((el, i) => (el.innerHTML = renderPieSvg(top3[i].percent * eased, i)));
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    if (pies.length) tick(matchMedia('(prefers-reduced-motion: reduce)').matches ? Infinity : start);
  }

  $('#again').addEventListener('click', onScanAgain);
  return {
    show(result) {
      render(result.cards[0]?.top3 || []); // strongest card first
    },
    stop() {
      cancelAnimationFrame(raf);
      voice.stop();
    },
  };
}
