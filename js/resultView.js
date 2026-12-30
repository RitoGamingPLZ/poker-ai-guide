/**
 * Page 2 — Exact God of Gamblers II (賭俠) CRT Outcome Screen.
 */

import { renderCardSvg } from './cardRenderer.js';
import { renderPieSvg } from './pieRenderer.js';
import { formatMovieSubtitle } from './subtitle.js';
import { playBeep, playLockTone } from './audio.js';

export function createResultView(container, callbacks) {
  let lastResult = null;
  let lastImageUrl = null;
  let activeCardIndex = 0;
  let showSubtitles = true;
  let filmTypo = true; // Authentic 1990 movie prop typo ("precentage" on rows 2 & 3)
  let animRaf = null;

  container.innerHTML = `
    <div class="crt-bezel">
      <div class="crt-screen" id="crt-screen">
        <div class="movie-rows" id="movie-rows"></div>
        <div class="crt-empty" id="crt-empty" hidden>
          <h2>No Card Detected</h2>
          <p>The surveillance camera could not locate a clear poker card or peeking corner. Move closer, improve lighting, or zoom in.</p>
          <button type="button" class="btn-crt" id="empty-retry-btn">◀ SCAN AGAIN</button>
        </div>
        <div class="movie-subtitle" id="movie-subtitle"></div>
      </div>
    </div>

    <div class="control-dock" aria-label="Analyzer controls">
      <div class="dock-group">
        <button id="dock-scan-again" type="button" class="dock-btn dock-btn--primary">◀ SCAN AGAIN</button>
        <a href="#/guide" class="dock-btn" style="text-decoration:none;display:inline-flex;align-items:center;">📖 GUIDE</a>
        <div id="dock-card-switcher" class="dock-group"></div>
      </div>
      <div class="dock-group">
        <button id="dock-inspect" type="button" class="dock-btn">INSPECT</button>
        <button id="dock-subtitles" type="button" class="dock-btn is-on">SUBTITLES: ON</button>
        <button id="dock-typo" type="button" class="dock-btn is-on">FILM TYPO: ON</button>
        <button id="dock-sound" type="button" class="dock-btn">SOUND: OFF</button>
      </div>
    </div>
  `;

  const elRows = container.querySelector('#movie-rows');
  const elEmpty = container.querySelector('#crt-empty');
  const elSubtitle = container.querySelector('#movie-subtitle');
  const elRetryBtn = container.querySelector('#empty-retry-btn');
  const elScanAgain = container.querySelector('#dock-scan-again');
  const elSwitcher = container.querySelector('#dock-card-switcher');
  const elInspect = container.querySelector('#dock-inspect');
  const elSubToggle = container.querySelector('#dock-subtitles');
  const elTypoToggle = container.querySelector('#dock-typo');
  const elSoundToggle = container.querySelector('#dock-sound');

  function getRowLabel(rowIndex) {
    if (filmTypo && rowIndex > 0) {
      return 'The precentage of this card';
    }
    return 'The percentage of this card';
  }

  function renderSwitcher() {
    elSwitcher.innerHTML = '';
    const cards = lastResult?.cards || [];
    if (cards.length <= 1) return;
    cards.forEach((card, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `dock-chip${idx === activeCardIndex ? ' is-active' : ''}`;
      btn.textContent = `CARD ${idx + 1}: ${card.primaryCard}`;
      btn.addEventListener('click', () => {
        activeCardIndex = idx;
        renderSwitcher();
        renderActiveCard(true);
      });
      elSwitcher.appendChild(btn);
    });
  }

  function cancelAnim() {
    if (animRaf !== null) {
      cancelAnimationFrame(animRaf);
      animRaf = null;
    }
  }

  function renderActiveCard(animate = true) {
    cancelAnim();
    const cards = lastResult?.cards || [];
    if (!lastResult || !lastResult.detected || cards.length === 0) {
      elRows.hidden = true;
      elEmpty.hidden = false;
      elSubtitle.textContent = formatMovieSubtitle([]);
      elSubtitle.hidden = !showSubtitles;
      elInspect.disabled = !lastImageUrl;
      return;
    }

    elRows.hidden = false;
    elEmpty.hidden = true;
    elInspect.disabled = false;

    const card = cards[Math.min(activeCardIndex, cards.length - 1)];
    const top3 = card.top3 || [];

    // Ensure exactly 3 visual rows in the classic movie format
    elRows.innerHTML = top3
      .slice(0, 3)
      .map(
        (item, idx) => `
          <div class="movie-row" data-row="${idx}">
            <div class="movie-card-slot">${renderCardSvg(item.code, { className: 'movie-card-svg' })}</div>
            <div class="movie-caption">${getRowLabel(idx)}</div>
            <div class="movie-pie-slot" id="pie-slot-${idx}">${renderPieSvg(animate ? 0 : item.percent, idx, { className: 'movie-pie-svg' })}</div>
          </div>
        `
      )
      .join('');

    elSubtitle.textContent = formatMovieSubtitle(top3);
    elSubtitle.hidden = !showSubtitles;

    if (!animate) return;

    const durationMs = 540;
    const startTs = performance.now();
    let lastBeepBucket = -1;

    const tick = (now) => {
      const t = Math.min(1, (now - startTs) / durationMs);
      // Ease-out cubic so the numbers lock dramatically
      const eased = 1 - Math.pow(1 - t, 3);
      top3.slice(0, 3).forEach((item, idx) => {
        const slot = elRows.querySelector(`#pie-slot-${idx}`);
        if (slot) {
          const currentPct = Math.round(item.percent * eased);
          slot.innerHTML = renderPieSvg(currentPct, idx, { className: 'movie-pie-svg' });
        }
      });

      if (callbacks.isSoundEnabled()) {
        const bucket = Math.floor(t * 5);
        if (bucket !== lastBeepBucket && t < 1) {
          lastBeepBucket = bucket;
          playBeep(620 + bucket * 95, 28, 0.02);
        }
      }

      if (t < 1) {
        animRaf = requestAnimationFrame(tick);
      } else {
        animRaf = null;
        if (callbacks.isSoundEnabled()) {
          playLockTone();
        }
      }
    };

    animRaf = requestAnimationFrame(tick);
  }

  function syncDockLabels() {
    const soundOn = callbacks.isSoundEnabled();
    elSubToggle.textContent = `SUBTITLES: ${showSubtitles ? 'ON' : 'OFF'}`;
    elSubToggle.classList.toggle('is-on', showSubtitles);

    elTypoToggle.textContent = `FILM TYPO: ${filmTypo ? 'ON' : 'OFF'}`;
    elTypoToggle.classList.toggle('is-on', filmTypo);

    elSoundToggle.textContent = `SOUND: ${soundOn ? 'ON' : 'OFF'}`;
    elSoundToggle.classList.toggle('is-on', soundOn);
  }

  elRetryBtn.addEventListener('click', () => callbacks.onScanAgain());
  elScanAgain.addEventListener('click', () => callbacks.onScanAgain());

  elInspect.addEventListener('click', () => {
    if (!lastResult) return;
    const cards = lastResult.cards || [];
    const active = cards[Math.min(activeCardIndex, Math.max(0, cards.length - 1))] || null;
    callbacks.onInspect(lastResult, active, lastImageUrl);
  });

  elSubToggle.addEventListener('click', () => {
    showSubtitles = !showSubtitles;
    elSubtitle.hidden = !showSubtitles;
    syncDockLabels();
  });

  elTypoToggle.addEventListener('click', () => {
    filmTypo = !filmTypo;
    Array.from(elRows.querySelectorAll('.movie-row')).forEach((row, idx) => {
      const cap = row.querySelector('.movie-caption');
      if (cap) cap.textContent = getRowLabel(idx);
    });
    syncDockLabels();
  });

  elSoundToggle.addEventListener('click', () => {
    const next = !callbacks.isSoundEnabled();
    callbacks.setSoundEnabled(next);
    if (next) playBeep(980, 45, 0.03);
    syncDockLabels();
  });

  syncDockLabels();

  return {
    show(result, snapshotDataUrl) {
      lastResult = result;
      lastImageUrl = snapshotDataUrl;
      activeCardIndex = 0;
      syncDockLabels();
      renderSwitcher();
      renderActiveCard(true);
    },
    syncSound() {
      syncDockLabels();
    },
    deactivate() {
      cancelAnim();
    },
  };
}
