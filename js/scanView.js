/**
 * Screen 1: one button to add a photo. A plain file input, so the phone offers its own
 * camera or photo library and there is no permission prompt.
 */
import { t } from './i18n.js';
import { voice } from './voice.js';

// Android 14+ opens the gallery, with no camera, when only images are accepted. A made-up extra type
// brings back the chooser with both. iPhones already offer both.
const ACCEPT = /Android/i.test(navigator.userAgent) ? 'image/*,android/allowCamera' : 'image/*';

export function createScanView(container, { onAnalyze }) {
  let busy = false;
  let photoUrl = null;

  container.innerHTML = `
    <div class="scan">
      <label class="slot" for="photo">
        <img id="preview" src="./samples/film/peek.jpg" alt="" />
      </label>

      <section class="ask">
        <h1>${t.ask}</h1>
        <p id="status" role="status">${t.hint}</p>
        <label class="add"><input id="photo" type="file" accept="${ACCEPT}" />${t.add}</label>
      </section>

      <section class="samples" aria-label="${t.sampleAlt}">
        <h2>${t.samples}</h2>
        <div class="samples-grid" id="samples"></div>
      </section>
    </div>`;

  const $ = (sel) => container.querySelector(sel);
  const status = $('#status');
  const preview = $('#preview');
  const photo = $('#photo');

  function setBusy(value) {
    busy = value;
    container.classList.toggle('is-busy', value);
    container.querySelectorAll('input, button').forEach((el) => (el.disabled = value));
  }

  function setStatus(text, isError = false) {
    status.textContent = text;
    status.classList.toggle('is-error', isError);
  }

  async function analyze(url) {
    if (busy) return;
    setBusy(true);
    setStatus(t.reading);
    try {
      const img = new Image();
      img.src = url;
      await img.decode().catch(() => {
        throw Object.assign(new Error('decode'), { userMessage: t.badImage });
      });
      preview.src = url;
      await onAnalyze(img, (step) => setStatus(t[step]));
      setStatus(t.hint);
    } catch (err) {
      console.error(err);
      setStatus(err.userMessage || t.failed, true);
    } finally {
      setBusy(false);
    }
  }

  function analyzeFile(file) {
    if (!file || busy) return;
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    photoUrl = URL.createObjectURL(file);
    analyze(photoUrl);
  }

  photo.addEventListener('click', () => voice.unlock());
  photo.addEventListener('change', () => {
    analyzeFile(photo.files[0]);
    photo.value = '';
  });

  container.addEventListener('dragover', (e) => e.preventDefault());
  container.addEventListener('drop', (e) => {
    e.preventDefault();
    analyzeFile(e.dataTransfer.files[0]);
  });

  $('#samples').addEventListener('click', (e) => {
    const src = e.target.closest('button')?.dataset.src;
    if (!src) return;
    voice.unlock();
    analyze(src);
  });

  fetch('./samples/manifest.json')
    .then((r) => r.json())
    .then((items) => {
      $('#samples').innerHTML = items
        .filter((s) => s.featured)
        .map((s, i) => `<button type="button" data-src="${s.src}"><img src="${s.src}" alt="${t.sampleAlt} ${i + 1}" loading="lazy" /></button>`)
        .join('');
      if (busy) setBusy(true);
    })
    .catch(() => ($('.samples').hidden = true));
}
