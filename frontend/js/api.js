// frontend/js/api.js
// All fetch() calls to the FastAPI backend

const BASE = '';  // same origin — FastAPI serves this file

export const API = {

  async validate(file) {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch(`${BASE}/api/validate`, { method: 'POST', body: fd });
    if (!res.ok) throw new Error(`Validate HTTP ${res.status}`);
    return res.json();
  },

  async analyze(file, modelKey = 'phase2') {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('model_key', modelKey);
    const res = await fetch(`${BASE}/api/analyze`, { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Analyze HTTP ${res.status}`);
    }
    return res.json();
  },

  async report(payload) {
    const res = await fetch(`${BASE}/api/report`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Report HTTP ${res.status}`);
    }
    return res.blob();   // PDF binary
  },

  async listSamples() {
    const res = await fetch(`${BASE}/api/samples`);
    if (!res.ok) return { samples: [] };
    return res.json();
  },

  sampleUrl(name) {
    return `${BASE}/api/samples/${encodeURIComponent(name)}`;
  },

  async health() {
    const res = await fetch(`${BASE}/api/health`);
    return res.json();
  },
};
