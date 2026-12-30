/**
 * Interactive 6-Chapter Educational Guide (#/guide).
 * Loads real metrics from ./data/training-metrics.json and real sample photos from ./samples/manifest.json.
 */

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function renderLineChartSvg(history, series, { yMin = 0, yMax = 1, yFormat = (v) => v.toFixed(2) } = {}) {
  if (!Array.isArray(history) || history.length === 0) {
    return '<div style="font-size:12px;color:var(--text-muted);padding:12px 0;">Training history will appear after running train_local.py.</div>';
  }
  const W = 420;
  const H = 200;
  const padL = 42;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxEp = Math.max(1, history.length - 1);

  const mapX = (idx) => (history.length === 1 ? padL + plotW / 2 : padL + (idx / maxEp) * plotW);
  const mapY = (val) => {
    const clamped = Math.max(yMin, Math.min(yMax, Number(val) || 0));
    return padT + (1 - (clamped - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;
  };

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const v = yMin + ((yMax - yMin) * i) / 4;
    const y = mapY(v);
    grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#1e2a36" stroke-width="1"/>`;
    grid += `<text x="${padL - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#7c92a0" font-size="10" font-family="ui-monospace,monospace">${yFormat(v)}</text>`;
  }

  let xLabels = '';
  const step = Math.max(1, Math.ceil(history.length / 6));
  history.forEach((row, idx) => {
    if (idx === 0 || idx === history.length - 1 || idx % step === 0) {
      xLabels += `<text x="${mapX(idx).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#7c92a0" font-size="10" font-family="ui-monospace,monospace">E${row.epoch}</text>`;
    }
  });

  let paths = '';
  for (const s of series) {
    const pts = history.map((row, idx) => `${mapX(idx).toFixed(1)},${mapY(row[s.key]).toFixed(1)}`).join(' ');
    paths += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" points="${pts}"/>`;
    const lastIdx = history.length - 1;
    const lx = mapX(lastIdx).toFixed(1);
    const ly = mapY(history[lastIdx][s.key]).toFixed(1);
    paths += `<circle cx="${lx}" cy="${ly}" r="3.4" fill="${s.color}"/>`;
  }

  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Training chart">${grid}${xLabels}${paths}</svg>`;
}

function renderCodeBlock(title, code) {
  const safeTitle = escapeHtml(title);
  const safeCode = escapeHtml(code);
  return `
    <div class="code-block">
      <div class="code-block-head">
        <span>${safeTitle}</span>
        <button type="button" class="copy-btn" data-copy="${escapeHtml(code)}">COPY</button>
      </div>
      <pre><code>${safeCode}</code></pre>
    </div>
  `;
}

function renderArchitectureSvg() {
  return `
    <div class="arch-svg-wrap">
      <svg viewBox="0 0 760 155" role="img" aria-label="System architecture from local training to Cloudflare hosting to mobile WASM">
        <defs>
          <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill="#6fd3dd"/>
          </marker>
        </defs>
        <rect x="8" y="18" width="215" height="118" rx="8" fill="#131c26" stroke="#2f4858" stroke-width="1.5"/>
        <text x="115" y="42" text-anchor="middle" fill="#6fd3dd" font-family="ui-monospace,monospace" font-size="11" font-weight="700">1. LOCALHOST TRAINING ($0)</text>
        <text x="115" y="66" text-anchor="middle" fill="#e6eef2" font-size="12">Francesco Real Photos</text>
        <text x="115" y="85" text-anchor="middle" fill="#e6eef2" font-size="12">+ Synthetic Peeking Corners</text>
        <text x="115" y="109" text-anchor="middle" fill="#8ea3b0" font-family="ui-monospace,monospace" font-size="10">YOLO11n -> FP16 ONNX (~5 MB)</text>

        <line x1="226" y1="77" x2="266" y2="77" stroke="#6fd3dd" stroke-width="2" marker-end="url(#arrow)"/>

        <rect x="272" y="18" width="216" height="118" rx="8" fill="#131c26" stroke="#2f4858" stroke-width="1.5"/>
        <text x="380" y="42" text-anchor="middle" fill="#ddd068" font-family="ui-monospace,monospace" font-size="11" font-weight="700">2. CLOUDFLARE ASSETS ($0/MO)</text>
        <text x="380" y="66" text-anchor="middle" fill="#e6eef2" font-size="12">poker.alanchiu.net</text>
        <text x="380" y="85" text-anchor="middle" fill="#e6eef2" font-size="12">Auto DNS + Global HTTPS</text>
        <text x="380" y="109" text-anchor="middle" fill="#8ea3b0" font-family="ui-monospace,monospace" font-size="10">Static ONNX + WASM (&lt;25 MiB/file)</text>

        <line x1="491" y1="77" x2="531" y2="77" stroke="#6fd3dd" stroke-width="2" marker-end="url(#arrow)"/>

        <rect x="537" y="18" width="215" height="118" rx="8" fill="#131c26" stroke="#6fd3dd" stroke-width="1.5"/>
        <text x="644" y="42" text-anchor="middle" fill="#6fd3dd" font-family="ui-monospace,monospace" font-size="11" font-weight="700">3. PHONE BROWSER ($0/SCAN)</text>
        <text x="644" y="66" text-anchor="middle" fill="#e6eef2" font-size="12">onnxruntime-web SIMD WASM</text>
        <text x="644" y="85" text-anchor="middle" fill="#e6eef2" font-size="12">100% On-Device &amp; Offline PWA</text>
        <text x="644" y="109" text-anchor="middle" fill="#8ea3b0" font-family="ui-monospace,monospace" font-size="10">Exact God of Gamblers II UI</text>
      </svg>
    </div>
  `;
}

export function createGuideView(container, callbacks) {
  let loaded = false;

  async function renderGuide() {
    let metrics = null;
    let samples = [];
    try {
      const [mResp, sResp] = await Promise.all([
        fetch('./data/training-metrics.json').catch(() => null),
        fetch('./samples/manifest.json').catch(() => null),
      ]);
      if (mResp && mResp.ok) metrics = await mResp.json();
      if (sResp && sResp.ok) samples = await sResp.json();
    } catch {
      // Fallback cleanly to empty state
    }

    const history = metrics?.epochHistory || [];
    const bestEpoch = history.length
      ? history.reduce((best, row) => (row.mAP50 > best.mAP50 ? row : best), history[0])
      : null;
    const maxLoss = history.length
      ? Math.max(1.5, ...history.map((r) => Math.max(r.boxLoss || 0, r.clsLoss || 0)))
      : 2.0;

    const modelSizeMB = metrics?.deployedModel?.sizeMB ?? 5.05;
    const epochsCount = metrics?.hyperparams?.epochs ?? '—';
    const trainMin = metrics?.totalTrainTimeSec ? `${(metrics.totalTrainTimeSec / 60).toFixed(1)} min` : '—';
    const realTrainCount = (metrics?.dataset?.realImages?.train ?? 0) + (metrics?.dataset?.realImages?.val ?? 0);
    const synthCount = (metrics?.dataset?.synthImages?.train ?? 0) + (metrics?.dataset?.synthImages?.val ?? 0);

    const frBase = metrics?.comparison?.francescoTest?.base;
    const frLocal = metrics?.comparison?.francescoTest?.localTrained;
    const galBase = metrics?.comparison?.gallerySamples?.base;
    const galLocal = metrics?.comparison?.gallerySamples?.localTrained;
    const webBase = metrics?.comparison?.webEvalSamples?.base;
    const webLocal = metrics?.comparison?.webEvalSamples?.localTrained;

    const onnxRows = metrics?.onnxFormats || [];

    const wranglerSnippet = `{
  "name": "poker-ai-guide",
  "compatibility_date": "2025-12-01",
  "routes": [{ "pattern": "poker.alanchiu.net", "custom_domain": true }],
  "workers_dev": true,
  "assets": {
    "directory": "./dist",
    "not_found_handling": "single-page-application"
  }
}`;

    container.innerHTML = `
      <div class="guide-shell">
        <nav class="app-nav" aria-label="Primary navigation">
          <div class="app-nav-links">
            <a href="#/scan" class="nav-pill">📷 SCANNER</a>
            <a href="#/guide" class="nav-pill is-active">📖 GUIDE</a>
          </div>
          <a href="#/scan" class="nav-pill" style="color:var(--pixel-yellow);">LIVE DEMO →</a>
        </nav>

        <header class="guide-hero">
          <div class="guide-kicker">EDUCATIONAL BUILD GUIDE • POKER.ALANCHIU.NET</div>
          <h1>Train, Pack &amp; Host a Mobile Poker Card AI for $0/Month</h1>
          <p>
            A complete, reproducible walkthrough inspired by <em>God of Gamblers II</em> (賭俠): collect real playing card photos, fine-tune a nano detector on <strong>localhost</strong>, pack it into a ~${modelSizeMB} MB ONNX model for mobile browsers, and deploy globally on Cloudflare.
          </p>
          <div class="hero-stats">
            <div class="hero-stat">
              <div class="hero-stat-label">MODEL SIZE (FP16)</div>
              <div class="hero-stat-val">${modelSizeMB} MB</div>
            </div>
            <div class="hero-stat">
              <div class="hero-stat-label">VAL mAP@50</div>
              <div class="hero-stat-val">${bestEpoch ? `${(bestEpoch.mAP50 * 100).toFixed(1)}%` : '—'}</div>
            </div>
            <div class="hero-stat">
              <div class="hero-stat-label">LOCAL TRAIN TIME</div>
              <div class="hero-stat-val">${trainMin}</div>
            </div>
            <div class="hero-stat">
              <div class="hero-stat-label">INFERENCE / HOST</div>
              <div class="hero-stat-val">$0 / mo</div>
            </div>
          </div>
        </header>

        <div class="chapter-toc" aria-label="Chapters">
          <a href="#ch-1" class="toc-chip">01 Architecture</a>
          <a href="#ch-2" class="toc-chip">02 Data &amp; Web Photos</a>
          <a href="#ch-3" class="toc-chip">03 Local Training</a>
          <a href="#ch-4" class="toc-chip">04 ONNX Packing</a>
          <a href="#ch-5" class="toc-chip">05 Mobile PWA</a>
          <a href="#ch-6" class="toc-chip">06 Cloudflare Host</a>
        </div>

        <!-- Chapter 1 -->
        <section id="ch-1" class="guide-chapter">
          <div class="chapter-head">
            <span class="chapter-num">CH 01</span>
            <h2>How It Works (The Movie Analogy)</h2>
          </div>
          <p>
            Just like the 1990 casino computer estimating probabilities from a tiny peeking corner, <strong>YOLO11n</strong> inspects a single <code>416×416</code> frame and scores <strong>3,549</strong> candidate boxes across <strong>52 card classes</strong> simultaneously — producing output tensor shape <code>[1, 56, 3549]</code>.
          </p>
          ${renderArchitectureSvg()}
          <div class="guide-callout">
            <strong>Zero server bills:</strong> Because inference runs directly inside the user's phone via WebAssembly (<code>onnxruntime-web</code>), 1 user or 100,000 users cost the exact same <strong>$0/month</strong> in AI compute.
          </div>
        </section>

        <!-- Chapter 2 -->
        <section id="ch-2" class="guide-chapter">
          <div class="chapter-head">
            <span class="chapter-num">CH 02</span>
            <h2>Data Collection &amp; Real Web Card Gallery</h2>
          </div>
          <p>
            Our localhost training set blends <strong>${realTrainCount} real photographed poker cards</strong> (from HuggingFace <code>Francesco/poker-cards-cxcvz</code> with teacher-verified corner labels) plus <strong>${synthCount} synthetic peeking-corner occlusions</strong> across all 52 cards. For live QA, we also fetched open-license real web photos via Wikimedia Commons / Openverse APIs (avoiding CAPTCHA-gated scraping).
          </p>
          ${renderCodeBlock('Download diverse real web card photos', 'python scripts/download_web_samples.py\npython scripts/prepare_dataset.py')}
          <div class="guide-samples-grid">
            ${samples
              .map(
                (s) => `
                  <article class="guide-sample-card">
                    <img src="${escapeHtml(s.src)}" alt="${escapeHtml(s.label)}" loading="lazy" />
                    <div class="guide-sample-body">
                      <div class="guide-sample-title">${escapeHtml(s.label)}</div>
                      <div class="guide-sample-meta">${escapeHtml(s.license || '')} · ${escapeHtml((s.source || '').slice(0, 52))}</div>
                      <button type="button" class="guide-sample-btn" data-test-src="${escapeHtml(s.src)}">TEST IN SCANNER →</button>
                    </div>
                  </article>
                `
              )
              .join('')}
          </div>
        </section>

        <!-- Chapter 3 -->
        <section id="ch-3" class="guide-chapter">
          <div class="chapter-head">
            <span class="chapter-num">CH 03</span>
            <h2>Training Locally on Localhost</h2>
          </div>
          <p>
            Fine-tuning ran locally on <strong>${escapeHtml(metrics?.hardware?.accelLabel || metrics?.hardware?.gpuName || metrics?.hardware?.processor || 'Local GPU/CPU')}</strong> for <strong>${epochsCount} epochs</strong> (${trainMin}) at <code>imgsz=416</code> using AdamW (<code>lr0=0.0008</code>, cosine decay). Every epoch below is plotted live from <code>data/training-metrics.json</code>:
          </p>
          <div class="charts-grid">
            <div class="chart-card">
              <div class="chart-title">VALIDATION ACCURACY (mAP@50, P, R)</div>
              ${renderLineChartSvg(
                history,
                [
                  { key: 'mAP50', color: '#6fd3dd' },
                  { key: 'precision', color: '#ddd068' },
                  { key: 'recall', color: '#7ee081' },
                ],
                { yMin: 0.4, yMax: 1.0, yFormat: (v) => `${Math.round(v * 100)}%` }
              )}
              <div class="chart-legend">
                <span><i class="legend-dot" style="background:#6fd3dd"></i>mAP@50</span>
                <span><i class="legend-dot" style="background:#ddd068"></i>Precision</span>
                <span><i class="legend-dot" style="background:#7ee081"></i>Recall</span>
              </div>
            </div>
            <div class="chart-card">
              <div class="chart-title">TRAINING LOSS (BOX &amp; CLASS)</div>
              ${renderLineChartSvg(
                history,
                [
                  { key: 'boxLoss', color: '#6fd3dd' },
                  { key: 'clsLoss', color: '#e06c65' },
                ],
                { yMin: 0, yMax: maxLoss, yFormat: (v) => v.toFixed(1) }
              )}
              <div class="chart-legend">
                <span><i class="legend-dot" style="background:#6fd3dd"></i>Box Loss</span>
                <span><i class="legend-dot" style="background:#e06c65"></i>Class Loss</span>
              </div>
            </div>
          </div>

          ${
            frBase && frLocal
              ? `<div class="compare-grid">
                  <div class="compare-card">
                    <div class="compare-label">193 HELD-OUT REAL PHOTOS (RECALL)</div>
                    <div class="compare-vals">
                      <span class="compare-trained">${(frLocal.cardRecall * 100).toFixed(1)}%</span>
                      <span class="compare-base">base ${(frBase.cardRecall * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                  <div class="compare-card">
                    <div class="compare-label">193 HELD-OUT REAL PHOTOS (PRECISION)</div>
                    <div class="compare-vals">
                      <span class="compare-trained">${(frLocal.cardPrecision * 100).toFixed(1)}%</span>
                      <span class="compare-base">base ${(frBase.cardPrecision * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                  <div class="compare-card">
                    <div class="compare-label">CURATED GALLERY SAMPLES</div>
                    <div class="compare-vals">
                      <span class="compare-trained">${galLocal.hits}/${galLocal.total}</span>
                      <span class="compare-base">base ${galBase.hits}/${galBase.total}</span>
                    </div>
                  </div>
                  ${
                    webLocal && webBase
                      ? `<div class="compare-card">
                          <div class="compare-label">INDEPENDENT WEB EVAL</div>
                          <div class="compare-vals">
                            <span class="compare-trained">${webLocal.hits}/${webLocal.total}</span>
                            <span class="compare-base">base ${webBase.hits}/${webBase.total}</span>
                          </div>
                        </div>`
                      : ''
                  }
                </div>`
              : ''
          }
          ${renderCodeBlock('Run full localhost training pipeline', 'powershell -ExecutionPolicy Bypass -File scripts/run_train.ps1')}
        </section>

        <!-- Chapter 4 -->
        <section id="ch-4" class="guide-chapter">
          <div class="chapter-head">
            <span class="chapter-num">CH 04</span>
            <h2>Packing for Mobile: FP32 vs FP16 vs INT8 ONNX</h2>
          </div>
          <p>
            After local training, <code>scripts/pack_model.py</code> exports three ONNX variants (<code>opset=17</code>, simplified). We ship <strong>FP16</strong> because it cuts download size in half while keeping 100% standard WASM-compatible operators.
          </p>
          <div class="table-scroll">
            <table class="guide-table">
              <thead>
                <tr>
                  <th>FORMAT</th>
                  <th>SIZE</th>
                  <th>AVG CPU</th>
                  <th>SAMPLE MATCH</th>
                  <th>WASM STATUS</th>
                </tr>
              </thead>
              <tbody>
                ${onnxRows
                  .map(
                    (row) => `
                    <tr class="${row.selected ? 'is-selected' : ''}">
                      <td><strong>${escapeHtml(row.variant)}</strong>${row.selected ? ' <span class="badge-ok">DEPLOYED</span>' : ''}</td>
                      <td>${row.sizeMB.toFixed(2)} MB</td>
                      <td>${row.avgCpuMs} ms</td>
                      <td>${escapeHtml(row.sampleMatch)}</td>
                      <td>${
                        row.wasmReady
                          ? '<span class="badge-ok">SAFE OPS</span>'
                          : `<span class="badge-warn">${escapeHtml(row.unsafeWasmOps.join(', '))}</span>`
                      }</td>
                    </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
          ${renderCodeBlock('Export & pack ONNX model', 'python scripts/pack_model.py')}
        </section>

        <!-- Chapter 5 -->
        <section id="ch-5" class="guide-chapter">
          <div class="chapter-head">
            <span class="chapter-num">CH 05</span>
            <h2>Zero-Build Mobile PWA &amp; Offline Caching</h2>
          </div>
          <ul>
            <li><strong>No COOP/COEP headers needed:</strong> Setting <code>ort.env.wasm.numThreads = 1</code> and <code>simd = true</code> avoids <code>SharedArrayBuffer</code> restrictions on mobile Safari and static hosts.</li>
            <li><strong>Peeking-corner NMS clustering:</strong> Instead of discarding overlapping class guesses, <code>js/detector.js</code> keeps the max score for every card inside each spatial cluster so the movie pie charts reflect genuine neural uncertainty.</li>
            <li><strong>Dual-corner merge + 2× zoom fallback:</strong> Opposite diagonal corner indices merge into one card; distant photos automatically trigger a second center-zoom pass.</li>
            <li><strong>Offline Service Worker:</strong> <code>sw.js</code> caches the WASM engine and ONNX weights locally after the first visit for instant repeat scans.</li>
          </ul>
          ${renderCodeBlock('Run locally & run automated verification', '.\\serve.ps1\npowershell -ExecutionPolicy Bypass -File scripts/run_tests.ps1')}
        </section>

        <!-- Chapter 6 -->
        <section id="ch-6" class="guide-chapter">
          <div class="chapter-head">
            <span class="chapter-num">CH 06</span>
            <h2>Hosting on Cloudflare (<code>poker.alanchiu.net</code>)</h2>
          </div>
          <p>
            Cloudflare <strong>Workers Static Assets</strong> serves the entire app globally over HTTPS for <strong>$0/month</strong>. Every file fits comfortably beneath the <strong>25 MiB per-file limit</strong> (<code>ort-wasm-simd-threaded.wasm</code> is 12.1 MiB; our FP16 model is ${modelSizeMB} MiB).
          </p>
          ${renderCodeBlock('wrangler.jsonc', wranglerSnippet)}
          ${renderCodeBlock('Build dist/ & deploy to poker.alanchiu.net', 'node scripts/build_dist.mjs\nnpx --yes wrangler@4 deploy')}
          <div class="guide-callout">
            <strong>Tip for extreme corner peeks:</strong> Open <strong>⚙ Settings</strong> on the scanner page to optionally enable a BYOK Gemini 2.5 Flash-Lite fallback, or wire a Cloudflare Worker route to <strong>Workers AI</strong> (10,000 free Neurons/day).
          </div>
        </section>
      </div>
    `;

    // Wire Copy buttons
    container.querySelectorAll('.copy-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const text = btn.getAttribute('data-copy') || '';
        try {
          await navigator.clipboard.writeText(text);
          const orig = btn.textContent;
          btn.textContent = 'COPIED!';
          setTimeout(() => {
            btn.textContent = orig;
          }, 1200);
        } catch {
          btn.textContent = 'SELECT';
        }
      });
    });

    // Wire "TEST IN SCANNER" sample buttons
    container.querySelectorAll('[data-test-src]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const src = btn.getAttribute('data-test-src');
        if (src) callbacks.onTestSample(src);
      });
    });
  }

  return {
    async activate(forceRefresh = false) {
      if (!loaded || forceRefresh) {
        loaded = true;
        await renderGuide();
      }
    },
    refresh() {
      loaded = false;
    },
  };
}
