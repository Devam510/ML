// frontend/js/mathviz.js
// Three vector calculus visualizations:
//   #8 — 3D Loss Surface (Triple Integration concept)
//   #3 — Gradient Vector Field (Traffic-flow / Divergence)
//   #7 — Neural Network Data Flow (Sankey / Network Optimization)

/* ── Helpers ───────────────────────────────────────────────────────────────── */
function linspace(a, b, n) {
  return Array.from({ length: n }, (_, i) => a + (i * (b - a)) / (n - 1));
}
function isDark() {
  return document.documentElement.getAttribute('data-theme') === 'dark';
}
function baseLayout(title, extras = {}) {
  const dark = isDark();
  return {
    title: {
      text: title,
      font: { size: 13, color: dark ? '#f1f5f9' : '#0f172a', family: 'DM Sans, Inter' },
    },
    paper_bgcolor: dark ? '#1a2235' : '#ffffff',
    plot_bgcolor:  dark ? '#1a2235' : '#ffffff',
    font:          { color: dark ? '#94a3b8' : '#475569', family: 'Inter, sans-serif' },
    margin:        { t: 48, r: 18, b: 48, l: 54 },
    ...extras,
  };
}

/* ═══════════════════════════════════════════════════════════
   #8 — 3D Loss Surface + descent path
   Concept: volume under surface → triple integration
════════════════════════════════════════════════════════════ */
function render3DSurface(id) {
  const n  = 50;
  const xs = linspace(-4, 4, n);
  const ys = linspace(-4, 4, n);
  // L(w1,w2) = w1^2 + 2*w2^2  — asymmetric bowl (models real loss landscapes)
  const zs = xs.map(xi => ys.map(yi => xi * xi + 2 * yi * yi));

  // Gradient descent path: update  w <- w - alpha * grad_L
  // grad_L = [2*w1, 4*w2]
  const px = [3.5], py = [3.0];
  for (let i = 0; i < 24; i++) {
    px.push(px.at(-1) - 0.13 * 2 * px.at(-1));
    py.push(py.at(-1) - 0.13 * 4 * py.at(-1));
  }
  const pz = px.map((xi, i) => xi * xi + 2 * py[i] * py[i] + 0.08);

  Plotly.newPlot(id, [
    {
      type: 'surface', x: xs, y: ys, z: zs,
      name: 'Loss Surface L(w)',
      colorscale: [[0, '#d1fae5'], [0.4, '#fef3c7'], [1, '#fee2e2']],
      opacity: 0.86,
      colorbar: { title: { text: 'Loss', side: 'right' }, thickness: 12, len: 0.65 },
      contours: { z: { show: true, project: { z: true }, color: 'rgba(0,0,0,0.25)' } },
    },
    {
      type: 'scatter3d', x: px, y: py, z: pz,
      mode: 'lines+markers', name: 'Gradient Descent Path',
      line:   { color: '#2563eb', width: 7 },
      marker: { size: 3, color: '#2563eb' },
    },
    {
      type: 'scatter3d', x: [px.at(-1)], y: [py.at(-1)], z: [pz.at(-1)],
      mode: 'markers', name: 'Global Minimum',
      marker: { size: 10, color: '#059669', symbol: 'diamond' },
    },
  ], {
    ...baseLayout('3D Loss Surface — Gradient Descent Convergence'),
    scene: {
      xaxis: { title: 'Weight w₁', color: isDark() ? '#94a3b8' : '#64748b' },
      yaxis: { title: 'Weight w₂', color: isDark() ? '#94a3b8' : '#64748b' },
      zaxis: { title: 'Loss L(w)',  color: isDark() ? '#94a3b8' : '#64748b' },
      bgcolor: 'rgba(0,0,0,0)',
      camera: { eye: { x: 1.5, y: -1.8, z: 1.1 } },
    },
    legend: { x: 0.02, y: 0.98 },
    height: 440,
  }, { responsive: true, displayModeBar: false });
}

/* ═══════════════════════════════════════════════════════════
   #3 — Gradient Vector Field
   Concept: ∇L as a vector field, divergence < 0 → convergence
════════════════════════════════════════════════════════════ */
function renderVectorField(id) {
  const dark  = isDark();
  const grid  = 11;
  const pts   = linspace(-3.8, 3.8, grid);
  const scale = 0.38;

  // Quiver as NaN-separated line segments (efficient Plotly approach)
  const lineXs = [], lineYs = [];

  for (const xi of pts) {
    for (const yi of pts) {
      // grad_L = [2*x, 4*y]  →  -grad (descent direction)
      const gx  = -2 * xi, gy = -4 * yi;
      const mag = Math.sqrt(gx * gx + gy * gy) || 1;
      const dx  = (gx / mag) * scale;
      const dy  = (gy / mag) * scale;
      lineXs.push(xi, xi + dx, null);
      lineYs.push(yi, yi + dy, null);
    }
  }

  // Loss contour backdrop
  const cn  = 60;
  const cxs = linspace(-4, 4, cn);
  const cys = linspace(-4, 4, cn);
  const czs = cxs.map(xi => cys.map(yi => xi * xi + 2 * yi * yi));

  // Descent trajectory
  const dpx = [3.5], dpy = [3.0];
  for (let i = 0; i < 28; i++) {
    dpx.push(dpx.at(-1) - 0.13 * 2 * dpx.at(-1));
    dpy.push(dpy.at(-1) - 0.13 * 4 * dpy.at(-1));
  }

  Plotly.newPlot(id, [
    {
      type: 'contour', x: cxs, y: cys, z: czs,
      name: 'Iso-Loss Contours',
      colorscale: [[0, '#d1fae5'], [0.5, '#fef9c3'], [1, '#fee2e2']],
      showscale: false, ncontours: 20,
    },
    {
      type: 'scatter', x: lineXs, y: lineYs,
      mode: 'lines', name: '−∇L Flow Vectors',
      line: { color: dark ? 'rgba(96,165,250,0.65)' : 'rgba(37,99,235,0.55)', width: 1.6 },
    },
    {
      type: 'scatter', x: dpx, y: dpy,
      mode: 'lines+markers', name: 'Weight Update Path',
      line:   { color: '#7c3aed', width: 2.6, dash: 'dash' },
      marker: { size: 4.5, color: '#7c3aed' },
    },
    {
      type: 'scatter', x: [0], y: [0],
      mode: 'markers', name: 'Minimum (∇L = 0)',
      marker: { symbol: 'star', size: 18, color: '#059669', line: { width: 1, color: '#fff' } },
    },
    {
      type: 'scatter', x: [dpx[0]], y: [dpy[0]],
      mode: 'markers', name: 'Start',
      marker: { symbol: 'circle-open', size: 12, color: '#dc2626', line: { width: 2.5 } },
    },
  ], {
    ...baseLayout('Gradient Vector Field — −∇L Flow (Divergence Analysis)'),
    xaxis: {
      title: 'Weight w₁', range: [-4.5, 4.5], zeroline: false,
      color: dark ? '#94a3b8' : '#64748b',
      gridcolor: dark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.07)',
    },
    yaxis: {
      title: 'Weight w₂', range: [-4.5, 4.5], scaleanchor: 'x',
      color: dark ? '#94a3b8' : '#64748b',
      gridcolor: dark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.07)',
    },
    height: 440,
    legend: { x: 0.02, y: 0.98 },
  }, { responsive: true, displayModeBar: false });
}

/* ═══════════════════════════════════════════════════════════
   #7 — Neural Network Data Flow (Sankey diagram)
   Concept: flow conservation, bottleneck detection, throughput
════════════════════════════════════════════════════════════ */
function renderNetworkFlow(id) {
  const dark      = isDark();
  const fontColor = dark ? '#f1f5f9' : '#0f172a';

  const labels = [
    'Input\n96×96×3\n(27,648)',
    'MobileNetV2 Base\nFrozen — 2.26M params\nFeature Extraction',
    'Fine-tuned Layers\nLast 20 layers\n0.58M params',
    'GlobalAvgPool\n1,280 features',
    'Dense 128\n+ ReLU activation',
    'Dropout (p=0.5)\nRegularization',
    'Sigmoid Output\n1 value ∈ [0,1]',
    'Cancer Positive\n≥ threshold 0.53',
    'Non-Cancer\n< threshold 0.53',
  ];

  const nodeColors = [
    '#3b82f6', '#8b5cf6', '#a78bfa',
    '#0891b2', '#059669', '#f59e0b',
    '#2563eb', '#dc2626', '#059669',
  ];

  Plotly.newPlot(id, [{
    type: 'sankey',
    arrangement: 'fixed',
    node: {
      label:     labels,
      color:     nodeColors,
      pad:       24, thickness: 28,
      line:      { color: 'rgba(0,0,0,0)', width: 0 },
      hovertemplate: '%{label}<extra></extra>',
    },
    link: {
      source: [0, 1, 2, 3, 4, 5, 6, 6],
      target: [1, 2, 3, 4, 5, 6, 7, 8],
      value:  [27648, 12000, 12000, 1280, 128, 128, 72, 56],
      color: [
        'rgba(59,130,246,0.28)',  'rgba(139,92,246,0.28)',
        'rgba(8,145,178,0.28)',   'rgba(5,150,105,0.28)',
        'rgba(245,158,11,0.28)', 'rgba(37,99,235,0.28)',
        'rgba(220,38,38,0.28)',  'rgba(5,150,105,0.28)',
      ],
      hovertemplate: '%{source.label} → %{target.label}<br>Throughput: %{value}<extra></extra>',
    },
  }], {
    ...baseLayout('Neural Network Data Flow — Throughput & Bottleneck Analysis'),
    font:   { size: 11, color: fontColor, family: 'Inter, sans-serif' },
    height: 460,
  }, { responsive: true, displayModeBar: false });
}

/* ── Page HTML template ────────────────────────────────────────────────────── */
export function getMathVizHTML() {
  return `
    <div class="eyebrow">Vector Calculus</div>
    <h1 class="page-title">Mathematical Foundations</h1>
    <p class="page-desc">
      Three vector calculus concepts embedded in this cancer detection pipeline — visualized interactively
    </p>

    <!-- ════════════ #8 — 3D Surface / Triple Integration ════════════ -->
    <div class="mv-card">
      <div class="mv-card-header">
        <div>
          <span class="mv-badge mv-badge-purple">#8 · Triple Integration</span>
          <h2 class="mv-title">3D Loss Surface — Gradient Descent Convergence</h2>
        </div>
        <button class="mv-toggle" data-target="mv-8" aria-label="Toggle">▾</button>
      </div>
      <div class="mv-body" id="mv-8">
        <p class="mv-desc">
          The model minimizes <strong>Binary Cross-Entropy</strong> by navigating the
          loss surface L(w₁, w₂). Each epoch the optimizer computes the gradient and steps
          downhill. The <em>volume</em> under this surface represents total cumulative error,
          computed using a triple integral over the parameter space.
        </p>
        <div class="mv-formula">
          <span class="mv-formula-label">Volume under surface (triple integral):</span>
          <code>∭ L(w₁,w₂) dw₁ dw₂ dL &nbsp;·&nbsp; Update rule: w ← w − α · ∇L(w)</code>
        </div>
        <div class="mv-pills">
          <span class="mv-pill mv-pill-blue">L(w₁,w₂) = w₁² + 2w₂²</span>
          <span class="mv-pill mv-pill-green">∇L = [2w₁, 4w₂]</span>
          <span class="mv-pill mv-pill-purple">Converges in ~24 steps</span>
        </div>
        <div id="plot-3d" class="mv-plot"></div>
      </div>
    </div>

    <!-- ════════════ #3 — Vector Field / Divergence ════════════ -->
    <div class="mv-card">
      <div class="mv-card-header">
        <div>
          <span class="mv-badge mv-badge-blue">#3 · Vector Fields &amp; Divergence</span>
          <h2 class="mv-title">Gradient Flow Field — Traffic Congestion Analogy</h2>
        </div>
        <button class="mv-toggle" data-target="mv-3" aria-label="Toggle">▾</button>
      </div>
      <div class="mv-body" id="mv-3">
        <p class="mv-desc">
          Each arrow shows <strong>−∇L</strong> at that point in weight space — the direction
          weight updates "flow" to reduce error. This is analogous to traffic flow analysis:
          regions with high gradient magnitude (steep loss) act as high-velocity traffic zones.
          All paths converge to the optimum (no congestion — pure sink).
        </p>
        <div class="mv-formula">
          <span class="mv-formula-label">Flow field &amp; divergence:</span>
          <code>F(w) = −∇L = [−2w₁, −4w₂] &nbsp;·&nbsp; ∇·F = −6 &lt; 0 (sink — all flow converges)</code>
        </div>
        <div class="mv-pills">
          <span class="mv-pill mv-pill-blue">∇·F &lt; 0 → stable convergence</span>
          <span class="mv-pill mv-pill-green">Minimum at F = 0</span>
          <span class="mv-pill mv-pill-purple">Dashed = actual path</span>
        </div>
        <div id="plot-vector" class="mv-plot"></div>
      </div>
    </div>

    <!-- ════════════ #7 — Network Flow / Sankey ════════════ -->
    <div class="mv-card">
      <div class="mv-card-header">
        <div>
          <span class="mv-badge mv-badge-teal">#7 · Network Flow Optimization</span>
          <h2 class="mv-title">Neural Network Data Flow — Throughput &amp; Bottleneck</h2>
        </div>
        <button class="mv-toggle" data-target="mv-7" aria-label="Toggle">▾</button>
      </div>
      <div class="mv-body" id="mv-7">
        <p class="mv-desc">
          A Sankey diagram showing how information flows through <strong>MobileNetV2</strong>.
          Band width represents dimensionality (parameter volume) at each stage.
          <em>GlobalAveragePooling</em> is the key bottleneck — it compresses 7×7×1,280
          spatial features into a 1,280-vector without losing discriminative information,
          following flow conservation: ∑ flow_in = ∑ flow_out at every node.
        </p>
        <div class="mv-formula">
          <span class="mv-formula-label">Flow conservation (Kirchhoff's law):</span>
          <code>∑_in flow = ∑_out flow &nbsp;·&nbsp; Bottleneck: 7×7×1280 → 1280 (98.9% compression)</code>
        </div>
        <div class="mv-pills">
          <span class="mv-pill mv-pill-blue">2.84M frozen params</span>
          <span class="mv-pill mv-pill-purple">0.58M fine-tuned</span>
          <span class="mv-pill mv-pill-green">Dropout halves throughput → regularization</span>
        </div>
        <div id="plot-flow" class="mv-plot"></div>
      </div>
    </div>`;
}

/* ── Entry point ──────────────────────────────────────────────────────────── */
export function initMathViz(container) {
  container.innerHTML = getMathVizHTML();

  // Collapse buttons
  container.querySelectorAll('.mv-toggle').forEach(btn => {
    btn.addEventListener('click', () => {
      const body = document.getElementById(btn.dataset.target);
      const open = body.style.display !== 'none';
      body.style.display = open ? 'none' : 'block';
      btn.textContent   = open ? '▸' : '▾';
    });
  });

  // Check Plotly loaded
  if (typeof Plotly === 'undefined') {
    ['plot-3d', 'plot-vector', 'plot-flow'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.innerHTML = '<div style="padding:20px;color:var(--warn);font-size:.85rem;">⚠️ Plotly.js not loaded. Check internet connection.</div>';
    });
    return;
  }

  // Render after browser paints
  requestAnimationFrame(() => {
    render3DSurface('plot-3d');
    renderVectorField('plot-vector');
    renderNetworkFlow('plot-flow');
  });
}
