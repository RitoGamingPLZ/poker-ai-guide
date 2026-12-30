/** Screen 2: the film's probability screen. Three rows of card, caption and pie. */
import { renderCard } from './cardRenderer.js';
import { renderPieSvg } from './pieRenderer.js';
import { englishSubtitle, moviePhrases } from './subtitle.js';
import { lang, t } from './i18n.js';
import { voice } from './voice.js';

export function createResultView(container, { onScanAgain }) {
  let reveal = null; // the reveal being played; null once the screen is complete

  container.innerHTML = `
    <div class="result">
      <div class="rows" id="rows"></div>
      <p class="subtitle" id="subtitle" lang="${lang === 'en' ? 'en' : 'zh-HK'}"></p>
      <button type="button" class="link again" id="again">${t.again}</button>
    </div>`;

  const $ = (sel) => container.querySelector(sel);

  // The line leaves the screen 1 s after it has been read out. With no voice it stays, to be read.
  let leaving = 0;
  function showLine(stay) {
    clearTimeout(leaving);
    if (stay) $('#subtitle').classList.remove('is-said');
    else leaving = setTimeout(() => $('#subtitle').classList.add('is-said'), 1000);
  }
  voice.onSpeaking = showLine;

  /** The film's order: each row in turn, then the spoken line. All timing is in css/result.css. */
  // "precentage" on the second and third rows is the film's own typo, kept on purpose.
  async function render(top3) {
    $('#rows').innerHTML = top3.length
      ? top3
          .map(
            (item, i) => `
        <div class="row" style="--row: ${i}">
          <div class="row-card-box">${renderCard(item.code)}</div>
          <p class="row-caption" lang="en">The ${i ? 'precentage' : 'percentage'} of this card</p>
          <div class="row-pie">${renderPieSvg(item.percent, i)}</div>
        </div>`
          )
          .join('')
      : `<div class="none"><h1>${t.none}</h1><p>${t.noneHint}</p></div>`;

    const phrases = moviePhrases(top3);
    const subtitle = $('#subtitle');
    showLine(true);
    // One language on screen, the user's. The voice stays Cantonese either way.
    if (lang === 'en') subtitle.textContent = englishSubtitle(top3);
    else subtitle.innerHTML = phrases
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
    voice.speakResult(top3, phrases.join('，'));
  }

  $('#again').addEventListener('click', onScanAgain);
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
      voice.stop();
    },
  };
}
