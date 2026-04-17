// frontend/js/ui.js
// DOM rendering — all component HTML builders

// ── Gauge math ─────────────────────────────────────────────────────────────
const CIRC = 2 * Math.PI * 50;   // r=50 → ~314.16

function gaugeOffset(prob) {
  return CIRC * (1 - prob);
}

// ── Result classification ──────────────────────────────────────────────────
function classify(label) {
  if (label.includes('Non-Cancer') || label.includes('Non Cancer')) {
    return { cls: 'safe',      badge: 'badge-safe',   dot: '🟢', gaugeCls: 'gauge-safe' };
  }
  if (label.includes('Uncertain')) {
    return { cls: 'uncertain', badge: 'badge-warn',   dot: '🟡', gaugeCls: 'gauge-uncertain' };
  }
  return   { cls: 'cancer',    badge: 'badge-danger', dot: '🔴', gaugeCls: 'gauge-cancer' };
}

// ── Validation badge ──────────────────────────────────────────────────────
export function renderValBadge(val) {
  if (val.skipped) {
    return `<span class="val-badge val-badge-skip">⚠️ Validation skipped — proceeding</span>`;
  }
  if (!val.is_valid) {
    return `<span class="val-badge val-badge-fail">❌ ${val.label}</span>`;
  }
  return `<span class="val-badge val-badge-ok">✅ ${val.label} &nbsp;·&nbsp; ${(val.confidence * 100).toFixed(0)}% confidence</span>`;
}

// ── Skeleton (loading placeholder) ────────────────────────────────────────
export function renderSkeleton() {
  return `
    <div style="padding:8px;">
      <div class="skeleton skeleton-block" style="width:60%;margin-bottom:16px;"></div>
      <div class="skeleton skeleton-xl" style="margin-bottom:12px;"></div>
      <div class="skeleton skeleton-block" style="width:80%;"></div>
      <div class="skeleton skeleton-block" style="width:70%;margin-top:6px;"></div>
    </div>`;
}

// ── Prediction result card ─────────────────────────────────────────────────
export function renderResult(data) {
  const { label, display_label, probability, non_cancer_prob,
          confidence_level, threshold } = data;
  const { cls, badge, dot, gaugeCls } = classify(label);

  // gauge stroke-dashoffset for cancer
  const offset     = gaugeOffset(probability).toFixed(2);
  const ncOffset   = gaugeOffset(non_cancer_prob).toFixed(2);
  const uncertain_low  = (threshold - 0.15).toFixed(2);
  const uncertain_high = (threshold + 0.20).toFixed(2);
  const prob_pct   = (probability * 100).toFixed(1);
  const nc_pct     = (non_cancer_prob * 100).toFixed(1);

  const badgeCls   = cls === 'cancer' ? 'badge-danger' : cls === 'safe' ? 'badge-safe' : 'badge-warn';
  const barWidth   = prob_pct;

  return `
    <!-- Result banner -->
    <div class="result-banner result-${cls}">
      <div class="result-title">${dot} ${display_label}</div>
      <div class="result-sub">Model Assessment &nbsp;·&nbsp; ${confidence_level} Confidence</div>
    </div>

    <span class="badge ${badgeCls}" style="margin-bottom:14px;display:inline-flex;">
      ● ${confidence_level} Confidence
    </span>

    <!-- Circular gauge + stats -->
    <div class="gauge-wrap">
      <svg class="gauge-svg" viewBox="0 0 120 120">
        <circle class="gauge-bg" cx="60" cy="60" r="50"/>
        <circle class="gauge-fill ${gaugeCls}" cx="60" cy="60" r="50"
          stroke-dasharray="${CIRC.toFixed(2)}"
          stroke-dashoffset="${offset}"
          transform="rotate(-90 60 60)"/>
        <text class="gauge-pct ${cls}" x="60" y="56">${prob_pct}%</text>
        <text class="gauge-label-svg" x="60" y="71">Cancer</text>
      </svg>
      <div class="gauge-info">
        <div class="gauge-info-row">
          <span class="gauge-stat-label">🔴 Cancer Probability</span>
          <span class="gauge-stat-value cancer">${prob_pct}%</span>
          <span class="gauge-stat-label" style="margin-top:10px;">🟢 Non-Cancer Probability</span>
          <span class="gauge-stat-value safe">${nc_pct}%</span>
        </div>
      </div>
    </div>

    <!-- Dual progress bar -->
    <div class="bar-section">
      <div class="bar-track">
        <div class="bar-fill" style="width:${barWidth}%;"></div>
      </div>
      <div class="bar-labels">
        <span>← Cancer (${prob_pct}%)</span>
        <span>Non-Cancer (${nc_pct}%) →</span>
      </div>
    </div>

    <!-- Technical details -->
    <div class="tech-details">
      <button class="tech-toggle" id="tech-toggle" onclick="this.classList.toggle('open'); document.getElementById('tech-body').classList.toggle('open')">
        🔬 Technical Details <i class="chevron">▾</i>
      </button>
      <div class="tech-body" id="tech-body">
        <div class="tech-row">
          <span class="tech-key">Decision threshold:</span>
          <span class="tech-val">${threshold}</span>
        </div>
        <div class="tech-row">
          <span class="tech-key">Raw sigmoid output:</span>
          <span class="tech-val">${probability.toFixed(4)}</span>
        </div>
        <div class="threshold-pills">
          <span class="t-pill t-pill-cancer">🔴 Cancer ≥ ${uncertain_high}</span>
          <span class="t-pill t-pill-warn">🟡 Uncertain ${uncertain_low}–${uncertain_high}</span>
          <span class="t-pill t-pill-safe">🟢 Non-Cancer &lt; ${uncertain_low}</span>
        </div>
      </div>
    </div>`;
}

// ── Grad-CAM section ──────────────────────────────────────────────────────
export function renderGradcam(originalB64, overlayB64) {
  return `
    <div class="gradcam-section">
      <div class="eyebrow">Explainability</div>
      <h2 class="page-title">Grad-CAM Visual Explanation</h2>
      <p class="page-desc">Red/yellow regions show where the model focused when making its prediction</p>

      <div class="gradcam-grid">
        <div>
          <div class="img-frame">
            <img src="data:image/jpeg;base64,${originalB64}" alt="Original histopathology patch" loading="lazy"/>
          </div>
          <p class="img-caption">Original Histopathology Patch</p>
        </div>
        <div>
          <div class="img-frame">
            <img src="data:image/png;base64,${overlayB64}" alt="Grad-CAM activation heatmap" loading="lazy"/>
          </div>
          <p class="img-caption">Grad-CAM Activation Heatmap</p>
        </div>
      </div>

      <div class="activation-legend">
        <span class="legend-label">Low</span>
        <div class="legend-bar"></div>
        <span class="legend-label">High activation</span>
      </div>
    </div>`;
}

// ── Model insights page ───────────────────────────────────────────────────
export function renderInsights(lossImgExists, accImgExists) {
  const chartOrMissing = (exists, src, caption) => exists
    ? `<div class="chart-frame"><img src="${src}" alt="${caption}"/></div>`
    : `<div class="chart-missing">⚠️ ${caption} not found in outputs/</div>`;

  return `
    <div class="eyebrow">Model Insights</div>
    <h1 class="page-title">Training Metrics &amp; Performance</h1>
    <p class="page-desc">Validation metrics and diagnostics from both training phases</p>

    <!-- Metric cards -->
    <div class="section-sub-header">
      <h3>Performance Metrics</h3>
      <p>Validation set evaluation</p>
    </div>

    <div class="metric-grid">
      <div class="metric-card">
        <div class="metric-label">🎯 Accuracy</div>
        <div class="metric-value" style="color:var(--accent);">73.70%</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">📡 Recall (Sensitivity)</div>
        <div class="metric-value" style="color:var(--safe);">75.20%</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🔍 Precision</div>
        <div class="metric-value" style="color:#8b5cf6;">73.01%</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">⚖️ F1-Score</div>
        <div class="metric-value" style="color:var(--warn);">74.09%</div>
      </div>
    </div>

    <!-- Training curves -->
    <div class="section-sub-header">
      <h3>Training Curves</h3>
      <p>Loss and accuracy over 8 epochs</p>
    </div>

    ${chartOrMissing(lossImgExists, '/outputs/loss.png', 'Training & Validation Loss')}

    <div class="accordion">
      <button class="accordion-header" onclick="this.classList.toggle('open'); this.nextElementSibling.classList.toggle('open')">
        📈 Accuracy Curve <span class="chevron">▾</span>
      </button>
      <div class="accordion-body">
        ${chartOrMissing(accImgExists, '/outputs/accuracy.png', 'Training & Validation Accuracy')}
      </div>
    </div>

    <div class="accordion">
      <button class="accordion-header" onclick="this.classList.toggle('open'); this.nextElementSibling.classList.toggle('open')">
        🧩 Confusion Matrix (Validation Set) <span class="chevron">▾</span>
      </button>
      <div class="accordion-body">
        <p style="font-size:0.85rem;color:var(--text-2);margin-bottom:12px;">
          Results on hold-out validation set. Total: 40,740 samples.
        </p>
        <table style="width:100%;border-collapse:collapse;font-size:0.85rem;font-family:'JetBrains Mono',monospace;">
          <thead>
            <tr>
              <th style="padding:8px;border:1px solid var(--border);background:var(--surface-alt);color:var(--text-3);"></th>
              <th style="padding:8px;border:1px solid var(--border);background:var(--surface-alt);color:var(--safe);">Pred: Non-Cancer</th>
              <th style="padding:8px;border:1px solid var(--border);background:var(--surface-alt);color:var(--danger);">Pred: Cancer</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td style="padding:8px;border:1px solid var(--border);color:var(--safe);font-weight:600;">True: Non-Cancer</td>
              <td style="padding:8px;border:1px solid var(--border);text-align:center;color:var(--safe);font-weight:700;">14,256 ✅</td>
              <td style="padding:8px;border:1px solid var(--border);text-align:center;color:var(--danger);">4,238 ❌</td>
            </tr>
            <tr>
              <td style="padding:8px;border:1px solid var(--border);color:var(--danger);font-weight:600;">True: Cancer</td>
              <td style="padding:8px;border:1px solid var(--border);text-align:center;color:var(--warn);">5,512 ❌</td>
              <td style="padding:8px;border:1px solid var(--border);text-align:center;color:var(--safe);font-weight:700;">16,734 ✅</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>`;
}

// ── About page ────────────────────────────────────────────────────────────
export function renderAbout() {
  return `
    <div class="eyebrow">About</div>
    <h1 class="page-title">About This System</h1>
    <p class="page-desc">Technical methodology, dataset information, and system limitations</p>

    <div class="info-block">
      <h4>🔬 What is IDC?</h4>
      <p><strong>Invasive Ductal Carcinoma (IDC)</strong> is the most common form of breast cancer.
      It originates in the milk ducts and invades surrounding breast tissue. Early detection
      through microscopic histopathology analysis is critical for improving patient outcomes.
      This model classifies 96×96 pixel patches as IDC-positive (cancer) or IDC-negative (non-cancer).</p>
    </div>

    <div class="info-block">
      <h4>🤖 How the Model Works</h4>
      <p>The system uses <strong>MobileNetV2</strong>, a lightweight CNN pre-trained on ImageNet.</p>
      <ul>
        <li>Base convolutional layers are <strong>frozen</strong> — universal visual feature extractors</li>
        <li>Custom head: GlobalAveragePooling → Dense 128 → Dropout 0.5 → Dense 1 (sigmoid)</li>
        <li>Phase-2 fine-tunes the final 20 layers at a reduced learning rate</li>
        <li>Decision threshold optimised via <strong>Youden's J statistic</strong> on the validation set</li>
      </ul>
    </div>

    <div class="info-block">
      <h4>🗃️ Training Method</h4>
      <p>Trained using binary cross-entropy loss, the Adam optimiser, early stopping,
      and model checkpointing. Weight updates follow: <strong>W ← W − α · ∇L</strong></p>
    </div>

    <div class="info-block">
      <h4>📊 Dataset</h4>
      <ul>
        <li><strong>Source:</strong> Kaggle — Breast Histopathology Images (IDC)</li>
        <li><strong>Size:</strong> ~277,524 patches from 162 whole-mount slide images</li>
        <li><strong>Split:</strong> ~70% train / 15% validation / 15% test</li>
      </ul>
    </div>

    <div class="info-block">
      <h4>⚠️ Limitations</h4>
      <ul>
        <li>Patch-level classification only — not whole-slide diagnosis</li>
        <li>Not validated for clinical or diagnostic use</li>
        <li>For educational and research purposes only</li>
      </ul>
    </div>

    <div class="footer">
      OnchoScan &nbsp;·&nbsp; MobileNetV2 &nbsp;·&nbsp; Grad-CAM &nbsp;·&nbsp;
      FastAPI &nbsp;·&nbsp; Built for educational use<br>
      <span style="opacity:0.6;">Not a medical diagnosis tool</span>
    </div>`;
}

// ── Report page ────────────────────────────────────────────────────────────
export function renderReport(hasPrediction) {
  if (!hasPrediction) {
    return `
      <div class="empty-state">
        <div class="empty-icon">📋</div>
        <div class="empty-title">No prediction yet</div>
        <div class="empty-sub">Go to the <strong>Detect</strong> tab and upload an image first.</div>
      </div>`;
  }
  return `
    <div class="eyebrow">Report</div>
    <h1 class="page-title">Generate PDF Report</h1>
    <p class="page-desc">Download a full clinical report with prediction results and Grad-CAM analysis</p>
    <div class="report-actions">
      <button class="btn btn-primary" id="gen-report-btn">
        <span class="btn-icon">📄</span> Generate Report
      </button>
      <button class="btn btn-outline" id="dl-report-btn" style="display:none;">
        <span>📥</span> Download PDF
      </button>
    </div>
    <div id="report-status"></div>`;
}

// ── Toast system ───────────────────────────────────────────────────────────
export const Toast = {
  show(msg, type = 'info', duration = 4000) {
    const container = document.getElementById('toast-container');
    const icons = { success: '✅', error: '❌', warn: '⚠️', info: 'ℹ️' };
    const el = document.createElement('div');
    el.className = `toast toast-${type}`;
    el.innerHTML = `
      <span class="toast-icon">${icons[type]}</span>
      <span class="toast-msg">${msg}</span>
      <button class="toast-close" onclick="this.parentElement.remove()">✕</button>
      <div class="toast-progress"></div>`;
    container.appendChild(el);
    setTimeout(() => {
      el.classList.add('toast-out');
      el.addEventListener('animationend', () => el.remove());
    }, duration);
  },
  success: (m) => Toast.show(m, 'success'),
  error:   (m) => Toast.show(m, 'error', 6000),
  warn:    (m) => Toast.show(m, 'warn'),
  info:    (m) => Toast.show(m, 'info'),
};

// ── Loading overlay ────────────────────────────────────────────────────────
export const Loader = {
  show(msg = 'Analyzing…') {
    let el = document.getElementById('loading-overlay');
    if (!el) {
      el = document.createElement('div');
      el.id = 'loading-overlay';
      el.className = 'loading-overlay';
      document.body.appendChild(el);
    }
    el.innerHTML = `
      <div class="loading-spinner"></div>
      <div class="loading-text">${msg}</div>`;
    el.style.display = 'flex';
  },
  hide() {
    const el = document.getElementById('loading-overlay');
    if (el) el.style.display = 'none';
  },
};
