/** Screen 2: the film's probability screen. Three rows of card, caption and pie. */
import { renderCard } from './cardRenderer.js';
import { renderPieSvg } from './pieRenderer.js';
import { moviePhrases } from './subtitle.js';
import { t } from './i18n.js';
import { voice } from './voice.js';

export function createResultView(container, { onScanAgain }) {
  let reveal = null; // the reveal being played; null once the screen is complete
  let closing = null;

  container.innerHTML = `
    <div class="result">
      <div class="rows" id="rows"></div>
      <p class="subtitle" id="subtitle" lang="zh-HK"></p>
      <button type="button" class="link again" id="again">${t.again}</button>
    </div>
    <div class="deal" aria-hidden="true"><img src="./cards/back.png" width="79" height="96" alt=""></div>`;

  const $ = (sel) => container.querySelector(sel);

  /** The film's order: card back, wipe, then each row in turn. All timing is in css/result.css. */
  async function render(top3) {
    $('#rows').innerHTML = top3.length
      ? top3
          .map(
            (item, i) => `
        <div class="row" style="--row: ${i}">
          <div class="row-card-box">${renderCard(item.code)}</div>
          <p class="row-caption" lang="en">The percentage of this card</p>
          <div class="row-pie">${renderPieSvg(item.percent, i)}</div>
        </div>`
          )
          .join('')
      : `<div class="none"><h1>${t.none}</h1><p>${t.noneHint}</p></div>`;

    const phrases = moviePhrases(top3);
    const subtitle = $('#subtitle');
    subtitle.innerHTML = phrases
      .map((phrase, i, all) => `<span>${phrase}${i < all.length - 1 ? '，' : ''}</span>`)
      .join('<wbr>');
    container.style.setProperty('--rows', top3.length);

    // Read the line out once the screen is complete, as the film does
    const playing = container.getAnimations({ subtree: true });
    reveal = playing;
    try {
      await Promise.all(playing.map((a) => a.finished));
    } catch {
      return; // left the screen part way through
    }
    if (reveal !== playing) return;
    reveal = null;
    voice.speak(phrases.join('，'));
  }

  /** The same box wipe, closing over the result on the way back. */
  async function close() {
    if (closing) return;
    reveal = null;
    voice.stop();
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
      closing = $('.result').animate(
        { clipPath: ['inset(0)', 'inset(40% 50%)'] },
        { duration: 700, easing: 'cubic-bezier(.33, .1, .67, .54)', fill: 'forwards' }
      );
      try {
        await closing.finished;
      } catch {
        return; // the browser's back button got there first
      }
    }
    onScanAgain();
  }

  $('#again').addEventListener('click', close);
  // A tap anywhere else skips to the finished screen
  container.addEventListener('click', (e) => {
    if (!e.target.closest('#again')) reveal?.forEach((a) => a.finish());
  });

  return {
    show(result) {
      render(result.cards[0]?.top3 || []); // strongest card first
    },
    stop() {
      reveal = null;
      closing?.cancel();
      closing = null;
      voice.stop();
    },
  };
}
