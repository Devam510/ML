// frontend/js/app.js
// Router, application state, event wiring

import { Theme } from './theme.js';
import { API }   from './api.js';
import {
  renderValBadge, renderSkeleton, renderResult,
  renderGradcam, renderInsights, renderAbout, renderReport,
  Toast, Loader,
} from './ui.js';

// ── State ──────────────────────────────────────────────────────────────────
const state = {
  currentTab:  'detect',
  file:        null,
  modelKey:    'phase2',
  result:      null,
  pdfBlob:     null,
};

// ── Router ──────────────────────────────────────────────────────────────────
function navigate(tab) {
  state.currentTab = tab;

  // Hero visibility — only on Detect
  const hero = document.getElementById('hero-wrap');
  if (hero) hero.style.display = tab === 'detect' ? 'block' : 'none';

  document.querySelectorAll('.nav-link').forEach(el => {
    el.classList.toggle('active', el.dataset.tab === tab);
  });

  const main = document.getElementById('main-content');

  if (tab === 'detect')        renderDetectPage(main);
  else if (tab === 'insights') renderInsightsPage(main);
  else if (tab === 'mathviz')  renderMathVizPage(main);
  else if (tab === 'report')   renderReportPage(main);
  else if (tab === 'about')    main.innerHTML = renderAbout();
}

// ── Detect page ─────────────────────────────────────────────────────────────
function renderDetectPage(container) {
  container.innerHTML = `
    <div class="detect-grid">
      <!-- LEFT: upload panel -->
      <div class="upload-panel">
        <div class="panel-header">
          <div class="panel-label">Model Version</div>
          <select id="model-sel" class="model-select">
            <option value="phase2" selected>Phase-2 (Fine-tuned) — Recommended</option>
            <option value="phase1">Phase-1 (Base)</option>
          </select>
        </div>

        <!-- Drop zone (hidden once image loaded) -->
        <div class="upload-zone" id="upload-zone">
          <div class="upload-zone-inner">
            <div class="upload-icon-wrap">
              <span class="upload-icon">🧬</span>
            </div>
            <div class="upload-title">Drop your image here</div>
            <div class="upload-sub">Histopathology patch — 96×96 px or larger</div>
            <button class="upload-browse-btn" id="browse-btn" type="button">
              <span>📂</span> Browse Files
            </button>
            <div class="upload-formats">JPG · JPEG · PNG</div>
          </div>
        </div>

        <!-- Preview: replaces upload zone, ABOVE samples -->
        <div id="preview-wrap" class="preview-wrap" style="display:none;">
          <div class="preview-frame">
            <img id="preview-img" class="preview-img" src="" alt="Preview"/>
          </div>
          <div class="preview-footer">
            <span class="preview-caption">Ready for analysis</span>
            <button class="clear-btn" id="clear-btn" type="button">🗑️ Clear</button>
          </div>
        </div>

        <!-- Hidden file input -->
        <input type="file" id="file-input" accept=".jpg,.jpeg,.png" style="display:none"/>

        <!-- Sample images — always visible below the zone/preview -->
        <div class="samples-section">
          <div class="samples-label">— or choose a sample image —</div>
          <div id="samples-grid" class="samples-grid">
            <span class="samples-empty">Loading…</span>
          </div>
        </div>
      </div>

      <!-- RIGHT: results panel -->
      <div class="result-panel" id="result-panel">
        <div class="empty-state" id="result-empty">
          <div class="empty-icon">🔬</div>
          <div class="empty-title">No image selected</div>
          <div class="empty-sub">Upload or pick a sample to begin analysis</div>
        </div>
        <div id="result-output" style="display:none;"></div>
      </div>
    </div>

    <!-- Grad-CAM — full-width, below grid -->
    <div id="gradcam-wrap"></div>`;

  wireDetect();
  loadSamples();
}

function wireDetect() {
  const fileInput = document.getElementById('file-input');
  const zone      = document.getElementById('upload-zone');
  const browseBtn = document.getElementById('browse-btn');

  // Model selector
  document.getElementById('model-sel').addEventListener('change', e => {
    state.modelKey = e.target.value;
    if (state.file) runPipeline(state.file);
  });

  // Browse button → open file dialog
  browseBtn.addEventListener('click', e => {
    e.stopPropagation();
    fileInput.click();
  });

  // Click anywhere on the zone → open file dialog
  zone.addEventListener('click', () => fileInput.click());

  // File chosen via dialog
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  // Drag & drop
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });

  // Clear button
  document.getElementById('clear-btn').addEventListener('click', clearAll);
}

async function loadSamples() {
  const grid = document.getElementById('samples-grid');
  try {
    const { samples } = await API.listSamples();
    if (!samples.length) {
      grid.innerHTML = '<span class="samples-empty">No sample images found.</span>';
      return;
    }
    grid.innerHTML = samples.map(name => `
      <div class="sample-thumb" data-name="${name}" title="${name}">
        <img src="${API.sampleUrl(name)}" alt="${name}" loading="lazy"/>
      </div>`).join('');
    grid.querySelectorAll('.sample-thumb').forEach(el => {
      el.addEventListener('click', () => loadSampleByName(el.dataset.name, el));
    });
  } catch {
    grid.innerHTML = '<span class="samples-empty">Could not load samples.</span>';
  }
}

async function loadSampleByName(name, thumbEl) {
  document.querySelectorAll('.sample-thumb').forEach(t => t.classList.remove('selected'));
  thumbEl.classList.add('selected');
  try {
    const res  = await fetch(API.sampleUrl(name));
    const blob = await res.blob();
    handleFile(new File([blob], name, { type: blob.type }));
  } catch {
    Toast.error('Could not load sample image.');
  }
}

function handleFile(file) {
  state.file   = file;
  state.result = null;
  state.pdfBlob = null;

  // Instant preview — swap upload zone for preview card
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById('preview-img').src = e.target.result;
    // Hide the drop zone, show preview IN ITS PLACE
    document.getElementById('upload-zone').style.display  = 'none';
    document.getElementById('preview-wrap').style.display = 'block';
  };
  reader.readAsDataURL(file);

  // Show skeleton in results col
  const resultOut   = document.getElementById('result-output');
  const resultEmpty = document.getElementById('result-empty');
  resultEmpty.style.display  = 'none';
  resultOut.style.display    = 'block';
  resultOut.innerHTML        = renderSkeleton();
  document.getElementById('gradcam-wrap').innerHTML = '';

  runPipeline(file);
}

async function runPipeline(file) {
  const resultOut = document.getElementById('result-output');
  const gcWrap    = document.getElementById('gradcam-wrap');

  resultOut.style.display = 'block';
  resultOut.innerHTML     = renderSkeleton();
  gcWrap.innerHTML        = '';

  // Step 1: Validate
  let valHtml = '';
  try {
    const val = await API.validate(file);
    valHtml = renderValBadge(val);
    if (!val.is_valid && !val.skipped) {
      resultOut.innerHTML = valHtml + `
        <div class="result-banner result-cancer">
          <div class="result-title">Invalid Image</div>
          <div class="result-sub">${val.label} — please upload a histopathology image.</div>
        </div>`;
      return;
    }
  } catch {
    valHtml = '<span class="val-badge val-badge-skip">Validation unavailable — proceeding</span>';
  }

  // Step 2: Analyze
  Loader.show('Analyzing image...');
  try {
    const data   = await API.analyze(file, state.modelKey);
    state.result = data;
    Loader.hide();

    resultOut.innerHTML = valHtml + renderResult(data);

    if (data.overlay_b64) {
      gcWrap.innerHTML = renderGradcam(data.original_b64, data.overlay_b64);
    }
  } catch (e) {
    Loader.hide();
    Toast.error(`Analysis failed: ${e.message}`);
    resultOut.innerHTML = valHtml + `
      <div class="result-banner result-uncertain">
        <div class="result-title">Analysis Failed</div>
        <div class="result-sub">${e.message}</div>
      </div>`;
  }
}

function clearAll() {
  state.file    = null;
  state.result  = null;

  // Show drop zone again, hide preview
  document.getElementById('upload-zone').style.display   = '';
  document.getElementById('preview-wrap').style.display  = 'none';
  document.getElementById('result-empty').style.display  = 'flex';
  document.getElementById('result-output').style.display = 'none';
  document.getElementById('gradcam-wrap').innerHTML      = '';
  document.getElementById('file-input').value            = '';
  document.querySelectorAll('.sample-thumb').forEach(t => t.classList.remove('selected'));
  Toast.info('Image cleared.');
}

// ── Math Viz page ────────────────────────────────────────────────────────────
async function renderMathVizPage(container) {
  container.innerHTML = '<div style="padding:40px;text-align:center;color:var(--txt-3)">Loading visualizations…</div>';
  try {
    const { initMathViz } = await import('./mathviz.js');
    initMathViz(container);
  } catch (e) {
    container.innerHTML = `<div class="result-banner result-uncertain"><div class="result-title">Failed to load Math Viz</div><div class="result-sub">${e.message}</div></div>`;
  }
}

// ── Model Insights page ──────────────────────────────────────────────────────
async function renderInsightsPage(container) {
  const checkImg = async path => {
    try { const r = await fetch(path, { method: 'HEAD' }); return r.ok; }
    catch { return false; }
  };
  const [lossOk, accOk] = await Promise.all([
    checkImg('/outputs/loss.png'),
    checkImg('/outputs/accuracy.png'),
  ]);
  container.innerHTML = renderInsights(lossOk, accOk);
}

// ── Report page ───────────────────────────────────────────────────────────────
function renderReportPage(container) {
  container.innerHTML = renderReport(!!state.result);
  if (!state.result) return;

  const genBtn = document.getElementById('gen-report-btn');
  const dlBtn  = document.getElementById('dl-report-btn');

  if (state.pdfBlob) {
    dlBtn.style.display = 'inline-flex';
    wireDlBtn(dlBtn, state.pdfBlob);
  }

  genBtn.addEventListener('click', async () => {
    genBtn.disabled = true;
    genBtn.innerHTML = '<span>...</span> Generating';
    try {
      const payload = {
        original_b64: state.result.original_b64,
        overlay_b64:  state.result.overlay_b64 || null,
        prediction:   {
          label:            state.result.label,
          display_label:    state.result.display_label,
          probability:      state.result.probability,
          non_cancer_prob:  state.result.non_cancer_prob,
          confidence_level: state.result.confidence_level,
          confidence_pct:   state.result.confidence_pct,
          non_cancer_pct:   state.result.non_cancer_pct,
          threshold:        state.result.threshold,
        },
      };
      const blob    = await API.report(payload);
      state.pdfBlob = blob;
      genBtn.innerHTML    = 'Re-generate Report';
      genBtn.disabled     = false;
      dlBtn.style.display = 'inline-flex';
      wireDlBtn(dlBtn, blob);
      Toast.success('Report ready!');
    } catch (e) {
      genBtn.innerHTML = 'Generate Report';
      genBtn.disabled  = false;
      Toast.error(`Report failed: ${e.message}`);
    }
  });
}

function wireDlBtn(btn, blob) {
  btn.onclick = () => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'oncoscan_report.pdf'; a.click();
    URL.revokeObjectURL(url);
  };
}

// ── Bootstrap ─────────────────────────────────────────────────────────────────
async function init() {
  Theme.init();
  document.getElementById('theme-btn').addEventListener('click', () => Theme.toggle());
  document.querySelectorAll('.nav-link').forEach(el => {
    el.addEventListener('click', () => navigate(el.dataset.tab));
  });

  navigate('detect');

  try {
    const h = await API.health();
    if (h.models_loaded && h.models_loaded.length === 0) {
      Toast.warn('No models found in outputs/. Predictions will fail.');
    }
  } catch {
    Toast.error('Cannot reach backend — is start_web.bat running?');
  }
}

document.addEventListener('DOMContentLoaded', init);
