/**
 * Page 1 — Mobile Media Capture & Upload view (1990s Casino Surveillance Monitor theme).
 *
 * Uses native HTML5 file/media capture inputs (<input type="file" capture="environment">
 * and <input type="file">) instead of getUserMedia(), so mobile users NEVER hit
 * browser camera permission prompts and get their phone's native autofocus/macro camera.
 */

const FALLBACK_SAMPLES = [
  { id: 'peek-corner', label: 'Peeking Corner (A♠)', src: './samples/sample-peek-corner.jpg', category: 'peeking' },
  { id: 'ace-spades', label: 'A♠ Full Card', src: './samples/sample-ace-spades.jpg', category: 'studio' },
  { id: 'king-hearts', label: 'K♥ Full Card', src: './samples/sample-king-hearts.jpg', category: 'studio' },
];

export function createScanView(container, callbacks) {
  let uploadedImageUrl = null;
  let uploadedImageEl = null;
  let isBusy = false;

  container.innerHTML = `
    <div class="scan-shell">
      <header class="scan-header">
        <div class="brand-block">
          <h1 class="brand-title"><span class="rec-dot" aria-hidden="true"></span>賭俠 AI 牌面分析儀</h1>
          <div id="engine-status-pill" class="status-pill">LOCAL-TRAINED YOLO11n • $0/SCAN</div>
        </div>
        <button id="open-settings-btn" type="button" class="icon-btn" aria-label="Open settings" title="Settings">⚙</button>
      </header>

      <div class="monitor-frame">
        <div class="monitor-stage" id="monitor-stage">
          <div id="upload-pane" class="dropzone" role="button" tabindex="0" aria-label="Choose or drop a playing card photo">
            <div id="dropzone-empty" class="dropzone-empty">
              <div class="dropzone-icon" aria-hidden="true">🃏</div>
              <strong>Take or Upload a Poker Card Photo</strong>
              <small>Works with full cards or a peeking corner (JPG, PNG, WebP)</small>
            </div>
            <img id="upload-preview" class="monitor-preview-img" alt="Selected card preview" hidden />
          </div>

          <div id="cctv-overlay" class="cctv-overlay">
            <div class="cctv-hud-top">
              <span class="cctv-rec">● CAM-01</span>
              <span id="hud-mode-label">STANDBY</span>
            </div>
            <div class="cctv-reticle">
              <span class="cctv-corner cctv-corner--tl"></span>
              <span class="cctv-corner cctv-corner--tr"></span>
              <span class="cctv-corner cctv-corner--bl"></span>
              <span class="cctv-corner cctv-corner--br"></span>
            </div>
            <div class="cctv-hint" id="cctv-hint">Frame card or peeking corner</div>
          </div>

          <div id="scan-progress" class="scan-progress" hidden>
            <div class="scan-sweep-line"></div>
            <div id="scan-progress-text" class="scan-progress-text">INITIALIZING AI...</div>
          </div>
        </div>
      </div>

      <div id="scan-error" class="error-banner" hidden role="alert"></div>

      <!-- Native Mobile Media Capture inputs (no getUserMedia permission prompt!) -->
      <input id="camera-capture-input" type="file" accept="image/*" capture="environment" hidden />
      <input id="upload-file-input" type="file" accept="image/*" hidden />

      <div class="media-actions">
        <label for="camera-capture-input" class="media-btn media-btn--camera" id="take-photo-btn">
          <span>📷</span>
          <span>TAKE PHOTO</span>
        </label>
        <label for="upload-file-input" class="media-btn media-btn--upload" id="upload-photo-btn">
          <span>🖼</span>
          <span>UPLOAD PHOTO</span>
        </label>
      </div>

      <button id="analyze-upload-btn" type="button" class="btn-primary" hidden disabled>ANALYZE CARD</button>

      <!-- Curated 3x3 Demo & Real Web Sample Cards -->
      <section class="samples-section" aria-label="Demo sample cards">
        <div class="samples-heading">TRY DEMO &amp; REAL WEB SAMPLES (RUNS ON-DEVICE AI)</div>
        <div class="samples-grid" id="samples-grid"></div>
      </section>

      <p class="privacy-foot">
        100% on-device AI (YOLO11n FP16 ONNX WASM • $0 server cost).<br />
        Photos stay private on your device and never leave your browser.
      </p>
    </div>
  `;

  const elStatusPill = container.querySelector('#engine-status-pill');
  const elOpenSettings = container.querySelector('#open-settings-btn');
  const elCameraInput = container.querySelector('#camera-capture-input');
  const elUploadInput = container.querySelector('#upload-file-input');
  const elUploadPane = container.querySelector('#upload-pane');
  const elDropzoneEmpty = container.querySelector('#dropzone-empty');
  const elUploadPreview = container.querySelector('#upload-preview');
  const elHudModeLabel = container.querySelector('#hud-mode-label');
  const elCctvHint = container.querySelector('#cctv-hint');
  const elProgress = container.querySelector('#scan-progress');
  const elProgressText = container.querySelector('#scan-progress-text');
  const elError = container.querySelector('#scan-error');
  const elAnalyzeBtn = container.querySelector('#analyze-upload-btn');
  const elSamplesGrid = container.querySelector('#samples-grid');

  let sampleButtons = [];

  function setError(msg) {
    if (!msg) {
      elError.hidden = true;
      elError.textContent = '';
    } else {
      elError.hidden = false;
      elError.textContent = msg;
    }
  }

  function setBusy(busy, message = 'ANALYZING...') {
    isBusy = busy;
    elProgress.hidden = !busy;
    elProgressText.textContent = message;
    elAnalyzeBtn.disabled = busy || !uploadedImageEl;
    elCameraInput.disabled = busy;
    elUploadInput.disabled = busy;
    sampleButtons.forEach((b) => {
      b.disabled = busy;
    });
  }

  function renderSampleButtons(items) {
    elSamplesGrid.innerHTML = items
      .map(
        (s) => `
          <button type="button" class="sample-card" data-sample-src="${s.src}">
            <img src="${s.src}" alt="${s.label}" loading="lazy" />
            <span>${s.label}</span>
          </button>
        `
      )
      .join('');
    sampleButtons = Array.from(elSamplesGrid.querySelectorAll('.sample-card'));
    sampleButtons.forEach((btn) => {
      btn.disabled = isBusy;
      btn.addEventListener('click', () => {
        runSampleBySrc(btn.dataset.sampleSrc);
      });
    });
  }

  async function loadSamplesManifest() {
    try {
      const resp = await fetch('./samples/manifest.json');
      if (resp.ok) {
        const items = await resp.json();
        if (Array.isArray(items) && items.length > 0) {
          renderSampleButtons(items);
          return;
        }
      }
    } catch {
      // Fallback below
    }
    renderSampleButtons(FALLBACK_SAMPLES);
  }

  async function runAnalysis(source, snapshotDataUrl, initialMsg = 'ANALYZING FRAME...') {
    if (isBusy) return;
    setError('');
    setBusy(true, initialMsg);
    try {
      await callbacks.onAnalyze(source, snapshotDataUrl, (msg) => {
        elProgressText.textContent = msg;
      });
    } catch (err) {
      setError(err?.message || 'Analysis failed. Please try again.');
    } finally {
      setBusy(false);
    }
  }

  function loadImageFromFile(file, autoAnalyze = false) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please select a valid image file (JPG, PNG, or WebP).');
      return;
    }
    setError('');
    if (uploadedImageUrl) URL.revokeObjectURL(uploadedImageUrl);
    uploadedImageUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      uploadedImageEl = img;
      elUploadPreview.src = uploadedImageUrl;
      elUploadPreview.hidden = false;
      elDropzoneEmpty.hidden = true;
      elHudModeLabel.textContent = 'PHOTO LOADED';
      elCctvHint.textContent = 'Ready to analyze card';
      elAnalyzeBtn.hidden = false;
      elAnalyzeBtn.disabled = isBusy;
      if (autoAnalyze) {
        runAnalysis(img, uploadedImageUrl, 'ANALYZING PHOTO...');
      }
    };
    img.onerror = () => {
      setError('Could not decode that image. Please try another photo.');
    };
    img.src = uploadedImageUrl;
  }

  function runSampleBySrc(src) {
    if (!src || isBusy) return;
    setError('');
    const img = new Image();
    img.onload = () => {
      runAnalysis(img, src, 'ANALYZING SAMPLE...');
    };
    img.onerror = () => setError(`Failed to load sample image (${src}).`);
    img.src = src;
  }

  function updateEngineBadge(isCloud, labelText) {
    elStatusPill.textContent = labelText || (isCloud ? 'GEMINI FLASH-LITE (BYOK)' : 'LOCAL-TRAINED YOLO11n • $0/SCAN');
    elStatusPill.classList.toggle('is-cloud', Boolean(isCloud));
  }

  elOpenSettings.addEventListener('click', () => callbacks.onOpenSettings());

  // Native rear camera capture -> auto-analyze immediately for 1-tap mobile UX
  elCameraInput.addEventListener('change', (e) => {
    loadImageFromFile(e.target.files?.[0], true);
    e.target.value = '';
  });

  // Photo library / file picker upload -> preview cleanly & enable ANALYZE CARD
  elUploadInput.addEventListener('change', (e) => {
    loadImageFromFile(e.target.files?.[0], false);
    e.target.value = '';
  });

  elUploadPane.addEventListener('click', () => elUploadInput.click());
  elUploadPane.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      elUploadInput.click();
    }
  });

  elUploadPane.addEventListener('dragover', (e) => {
    e.preventDefault();
    elUploadPane.classList.add('is-dragover');
  });
  elUploadPane.addEventListener('dragleave', () => elUploadPane.classList.remove('is-dragover'));
  elUploadPane.addEventListener('drop', (e) => {
    e.preventDefault();
    elUploadPane.classList.remove('is-dragover');
    loadImageFromFile(e.dataTransfer?.files?.[0], false);
  });

  elAnalyzeBtn.addEventListener('click', () => {
    if (!uploadedImageEl) return;
    runAnalysis(uploadedImageEl, uploadedImageUrl, 'ANALYZING CARD...');
  });

  renderSampleButtons(FALLBACK_SAMPLES);
  loadSamplesManifest();

  return {
    activate() {},
    deactivate() {},
    updateEngineBadge,
    setBusy,
    setError,
  };
}
