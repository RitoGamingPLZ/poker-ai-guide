/**
 * Page 1 — Capture & Upload view (1990s Casino Surveillance Monitor theme).
 * Loads demo + real downloaded web sample cards dynamically from ./samples/manifest.json.
 */

const FALLBACK_SAMPLES = [
  { id: 'peek-corner', label: 'Peeking Corner (A♠)', src: './samples/sample-peek-corner.jpg', category: 'peeking' },
  { id: 'ace-spades', label: 'A♠ Full Card', src: './samples/sample-ace-spades.jpg', category: 'studio' },
  { id: 'king-hearts', label: 'K♥ Full Card', src: './samples/sample-king-hearts.jpg', category: 'studio' },
];

export function createScanView(container, callbacks) {
  let mode = 'camera'; // 'camera' | 'upload'
  let facingMode = 'environment';
  let stream = null;
  let uploadedImageUrl = null;
  let uploadedImageEl = null;
  let isBusy = false;

  container.innerHTML = `
    <div class="scan-shell">
      <nav class="app-nav" aria-label="Primary navigation">
        <div class="app-nav-links">
          <a href="#/scan" class="nav-pill is-active">📷 SCANNER</a>
          <a href="#/guide" class="nav-pill">📖 GUIDE</a>
        </div>
        <button id="open-settings-btn" type="button" class="icon-btn" aria-label="Open settings" title="Settings">⚙</button>
      </nav>

      <header class="scan-header">
        <div class="brand-block">
          <h1 class="brand-title"><span class="rec-dot" aria-hidden="true"></span>賭俠 AI 牌面分析儀</h1>
          <div id="engine-status-pill" class="status-pill">ON-DEVICE YOLO11n • $0/SCAN</div>
        </div>
      </header>

      <div class="mode-tabs" role="tablist" aria-label="Input mode">
        <button id="tab-camera" type="button" class="mode-tab is-active" role="tab" aria-selected="true">📷 CAMERA</button>
        <button id="tab-upload" type="button" class="mode-tab" role="tab" aria-selected="false">🖼 UPLOAD</button>
      </div>

      <div class="monitor-frame">
        <div class="monitor-stage" id="monitor-stage">
          <!-- Camera Mode -->
          <video id="camera-video" class="monitor-video" autoplay playsinline muted></video>
          <div id="camera-fallback" class="camera-placeholder" hidden>
            <strong>Camera feed unavailable</strong>
            <p id="camera-fallback-msg">Use your phone's native camera shutter below or switch to Upload.</p>
            <label class="btn-primary" style="display:inline-flex;align-items:center;justify-content:center;max-width:240px;cursor:pointer;">
              OPEN NATIVE CAMERA
              <input id="native-camera-input" type="file" accept="image/*" capture="environment" hidden />
            </label>
          </div>

          <!-- Upload Mode -->
          <div id="upload-pane" class="dropzone" hidden>
            <input id="upload-file-input" type="file" accept="image/*" hidden />
            <div id="dropzone-empty">
              <div class="dropzone-icon">🃏</div>
              <div><strong>Tap to Upload or Drop Card Photo</strong></div>
              <small>Supports full cards or a peeking corner (JPG, PNG, WebP)</small>
            </div>
            <img id="upload-preview" class="monitor-preview-img" alt="Uploaded card preview" hidden />
          </div>

          <!-- Surveillance HUD Overlay -->
          <div id="cctv-overlay" class="cctv-overlay">
            <div class="cctv-hud-top">
              <span class="cctv-rec">● REC CAM-01</span>
              <span id="hud-mode-label">LIVE FEED</span>
            </div>
            <div class="cctv-reticle">
              <span class="cctv-corner cctv-corner--tl"></span>
              <span class="cctv-corner cctv-corner--tr"></span>
              <span class="cctv-corner cctv-corner--bl"></span>
              <span class="cctv-corner cctv-corner--br"></span>
            </div>
            <div class="cctv-hint" id="cctv-hint">Aim at card or peeking corner</div>
          </div>

          <!-- Analyzing Overlay -->
          <div id="scan-progress" class="scan-progress" hidden>
            <div class="scan-sweep-line"></div>
            <div id="scan-progress-text" class="scan-progress-text">INITIALIZING AI...</div>
          </div>
        </div>
      </div>

      <div id="scan-error" class="error-banner" hidden role="alert"></div>

      <!-- Actions for Camera Mode -->
      <div id="camera-actions" class="scan-actions">
        <button id="flip-camera-btn" type="button" class="btn-secondary" title="Switch front/back camera">🔄 FLIP</button>
        <button id="capture-btn" type="button" class="btn-primary">CAPTURE &amp; ANALYZE</button>
      </div>

      <!-- Actions for Upload Mode -->
      <div id="upload-actions" class="scan-actions" hidden>
        <button id="choose-another-btn" type="button" class="btn-secondary">CHOOSE FILE</button>
        <button id="analyze-upload-btn" type="button" class="btn-primary" disabled>ANALYZE CARD</button>
      </div>

      <!-- Bundled & Real Web Sample Cards -->
      <section class="samples-section" aria-label="Demo sample cards">
        <div class="samples-heading">TRY DEMO &amp; REAL WEB SAMPLES (RUNS ON-DEVICE AI)</div>
        <div class="samples-grid" id="samples-grid"></div>
      </section>

      <p class="privacy-foot">
        Images stay on your device by default (local-trained YOLO11n ONNX WASM • $0 server cost).<br />
        Want to learn how this model was trained &amp; hosted? Open the <a href="#/guide" style="color:var(--cyan-crt);">Training &amp; Hosting Guide</a>.
      </p>
    </div>
  `;

  const elStatusPill = container.querySelector('#engine-status-pill');
  const elOpenSettings = container.querySelector('#open-settings-btn');
  const elTabCamera = container.querySelector('#tab-camera');
  const elTabUpload = container.querySelector('#tab-upload');
  const elVideo = container.querySelector('#camera-video');
  const elCameraFallback = container.querySelector('#camera-fallback');
  const elCameraFallbackMsg = container.querySelector('#camera-fallback-msg');
  const elNativeCameraInput = container.querySelector('#native-camera-input');
  const elUploadPane = container.querySelector('#upload-pane');
  const elUploadInput = container.querySelector('#upload-file-input');
  const elDropzoneEmpty = container.querySelector('#dropzone-empty');
  const elUploadPreview = container.querySelector('#upload-preview');
  const elCctvOverlay = container.querySelector('#cctv-overlay');
  const elHudModeLabel = container.querySelector('#hud-mode-label');
  const elCctvHint = container.querySelector('#cctv-hint');
  const elProgress = container.querySelector('#scan-progress');
  const elProgressText = container.querySelector('#scan-progress-text');
  const elError = container.querySelector('#scan-error');
  const elCameraActions = container.querySelector('#camera-actions');
  const elFlipBtn = container.querySelector('#flip-camera-btn');
  const elCaptureBtn = container.querySelector('#capture-btn');
  const elUploadActions = container.querySelector('#upload-actions');
  const elChooseAnother = container.querySelector('#choose-another-btn');
  const elAnalyzeUpload = container.querySelector('#analyze-upload-btn');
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
    elCaptureBtn.disabled = busy || !stream;
    elAnalyzeUpload.disabled = busy || !uploadedImageEl;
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

  function runSampleBySrc(src) {
    if (!src) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = async () => {
      setBusy(true, 'LOADING SAMPLE...');
      await runAnalysis(img, src);
    };
    img.onerror = () => setError(`Failed to load sample image (${src}).`);
    img.src = src;
  }

  function updateEngineBadge(isCloud, labelText) {
    elStatusPill.textContent = labelText || (isCloud ? 'GEMINI FLASH-LITE (BYOK)' : 'LOCAL-TRAINED YOLO11n • $0/SCAN');
    elStatusPill.classList.toggle('is-cloud', Boolean(isCloud));
  }

  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    elVideo.srcObject = null;
  }

  async function startCamera() {
    stopCamera();
    setError('');
    elCameraFallback.hidden = true;
    elVideo.hidden = false;
    elCctvOverlay.hidden = false;
    elCaptureBtn.disabled = true;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      elVideo.hidden = true;
      elCctvOverlay.hidden = true;
      elCameraFallback.hidden = false;
      elCameraFallbackMsg.textContent =
        'Live camera preview requires HTTPS or localhost. Tap below to open your native camera or switch to Upload.';
      return;
    }

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
      elVideo.srcObject = stream;
      await elVideo.play().catch(() => {});
      elCaptureBtn.disabled = isBusy;
    } catch (err) {
      elVideo.hidden = true;
      elCctvOverlay.hidden = true;
      elCameraFallback.hidden = false;
      elCameraFallbackMsg.textContent =
        err?.name === 'NotAllowedError'
          ? 'Camera permission denied. Allow camera access or use the native camera button below.'
          : 'Could not start live camera preview. Use the native camera button or switch to Upload.';
    }
  }

  function setMode(nextMode) {
    mode = nextMode;
    setError('');
    const isCam = mode === 'camera';
    elTabCamera.classList.toggle('is-active', isCam);
    elTabCamera.setAttribute('aria-selected', String(isCam));
    elTabUpload.classList.toggle('is-active', !isCam);
    elTabUpload.setAttribute('aria-selected', String(!isCam));

    elCameraActions.hidden = !isCam;
    elUploadActions.hidden = isCam;
    elUploadPane.hidden = isCam;

    if (isCam) {
      elHudModeLabel.textContent = 'LIVE FEED';
      elCctvHint.textContent = 'Aim at card or peeking corner';
      startCamera();
    } else {
      stopCamera();
      elVideo.hidden = true;
      elCameraFallback.hidden = true;
      elCctvOverlay.hidden = !uploadedImageEl;
      elHudModeLabel.textContent = 'STILL FRAME';
      elCctvHint.textContent = 'Ready to analyze card';
    }
  }

  function loadImageFromFile(file) {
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
      elAnalyzeUpload.disabled = isBusy;
      if (mode === 'upload') {
        elCctvOverlay.hidden = false;
      }
    };
    img.onerror = () => {
      setError('Could not decode that image. Please try another photo.');
    };
    img.src = uploadedImageUrl;
  }

  function snapshotImageFromVideo() {
    const w = elVideo.videoWidth;
    const h = elVideo.videoHeight;
    if (!w || !h) return null;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(elVideo, 0, 0, w, h);
    return canvas;
  }

  async function runAnalysis(source, snapshotDataUrl) {
    if (isBusy) return;
    setError('');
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

  elOpenSettings.addEventListener('click', () => callbacks.onOpenSettings());
  elTabCamera.addEventListener('click', () => setMode('camera'));
  elTabUpload.addEventListener('click', () => setMode('upload'));

  elFlipBtn.addEventListener('click', () => {
    facingMode = facingMode === 'environment' ? 'user' : 'environment';
    startCamera();
  });

  elCaptureBtn.addEventListener('click', async () => {
    const canvas = snapshotImageFromVideo();
    if (!canvas) {
      setError('Camera frame is not ready yet. Please wait a moment and try again.');
      return;
    }
    setBusy(true, 'CAPTURING FRAME...');
    const snapUrl = canvas.toDataURL('image/jpeg', 0.88);
    await runAnalysis(canvas, snapUrl);
  });

  elNativeCameraInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const readerUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      setBusy(true, 'LOADING PHOTO...');
      await runAnalysis(img, readerUrl);
    };
    img.onerror = () => setError('Could not load photo from camera.');
    img.src = readerUrl;
    e.target.value = '';
  });

  elUploadPane.addEventListener('click', () => elUploadInput.click());
  elChooseAnother.addEventListener('click', () => elUploadInput.click());
  elUploadInput.addEventListener('change', (e) => {
    loadImageFromFile(e.target.files?.[0]);
    e.target.value = '';
  });

  elUploadPane.addEventListener('dragover', (e) => {
    e.preventDefault();
    elUploadPane.classList.add('is-dragover');
  });
  elUploadPane.addEventListener('dragleave', () => elUploadPane.classList.remove('is-dragover'));
  elUploadPane.addEventListener('drop', (e) => {
    e.preventDefault();
    elUploadPane.classList.remove('is-dragover');
    loadImageFromFile(e.dataTransfer?.files?.[0]);
  });

  elAnalyzeUpload.addEventListener('click', async () => {
    if (!uploadedImageEl) return;
    setBusy(true, 'INITIALIZING AI...');
    await runAnalysis(uploadedImageEl, uploadedImageUrl);
  });

  renderSampleButtons(FALLBACK_SAMPLES);
  loadSamplesManifest();

  return {
    activate() {
      if (mode === 'camera') {
        startCamera();
      }
    },
    deactivate() {
      stopCamera();
    },
    updateEngineBadge,
    setBusy,
    setError,
    runSampleBySrc,
  };
}
