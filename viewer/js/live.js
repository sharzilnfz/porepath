/**
 * Optional Live Execution modal controller for serve_live.py.
 * Probes ./api/live on startup, clamps slab depth to the selected dataset's Z extent,
 * executes POST /api/run, and records session history with SHA-256 verification.
 */

import { METHOD_LABELS, escHtml } from './benchmarks.js';
import { fetchDatasetFromUrls, fmtBytes, fmtSeconds } from './data.js';

const WHOLE_VOLUME_METHODS = new Set(['reference', 'metal']);

export function createLiveController(ui, { onDatasetLoaded }) {
  let liveInfo = null;
  const liveRuns = [];

  function getSelectedDataset() {
    if (!liveInfo?.datasets?.length) return null;
    return liveInfo.datasets.find((d) => d.id === ui.liveDataset.value) || liveInfo.datasets[0];
  }

  function clampLiveDepth() {
    const ds = getSelectedDataset();
    const maxZ = ds?.shape?.[0] || 300;
    ui.liveDepth.min = '1';
    ui.liveDepth.max = String(maxZ);

    let val = Number(ui.liveDepth.value);
    if (!Number.isFinite(val) || val < 1) {
      val = Math.min(32, maxZ);
    } else if (val > maxZ) {
      val = maxZ;
    }
    ui.liveDepth.value = String(Math.round(val));
    return Math.round(val);
  }

  function syncLiveInputs() {
    const noSlabs = WHOLE_VOLUME_METHODS.has(ui.liveMethod.value);
    ui.liveWorkers.disabled = noSlabs;
    ui.liveDepth.disabled = noSlabs;
    clampLiveDepth();
  }

  function populateControls(info) {
    ui.liveDataset.innerHTML = '';
    for (const ds of info.datasets || []) {
      const opt = document.createElement('option');
      opt.value = ds.id;
      opt.textContent = ds.label || `${ds.id} (${ds.shape.join('×')})`;
      ui.liveDataset.appendChild(opt);
    }

    ui.liveMethod.innerHTML = '';
    for (const m of info.methods || []) {
      const opt = document.createElement('option');
      opt.value = m;
      opt.textContent = METHOD_LABELS[m] || m;
      ui.liveMethod.appendChild(opt);
    }

    const maxW = Math.max(1, Number(info.max_workers) || 8);
    const workerChoices = [1, 2, 4, 8].filter((w) => w <= maxW);
    if (!workerChoices.includes(maxW)) workerChoices.push(maxW);
    ui.liveWorkers.innerHTML = '';
    for (const w of workerChoices) {
      const opt = document.createElement('option');
      opt.value = String(w);
      opt.textContent = `${w} ${w === 1 ? 'worker' : 'workers'}`;
      if (w === Math.min(4, maxW)) opt.selected = true;
      ui.liveWorkers.appendChild(opt);
    }

    syncLiveInputs();
  }

  function renderHistory() {
    if (!liveRuns.length) {
      ui.liveHistoryBody.innerHTML =
        '<tr class="empty-row"><td colspan="7">No live runs executed in this session yet.</td></tr>';
      return;
    }
    ui.liveHistoryBody.innerHTML = '';
    for (const entry of liveRuns) {
      const tr = document.createElement('tr');
      const r = entry.result;
      const wd =
        r.method === 'metal'
          ? 'GPU'
          : r.method === 'reference'
            ? '1w'
            : `${r.workers}w / ${r.depth ?? '—'}Z`;
      const retained = Number.isFinite(r.retained_run_bytes) ? fmtBytes(r.retained_run_bytes) : '—';
      const shaBadge = entry.verified
        ? `<span class="ok-pill" title="${escHtml(entry.sha256)}">✓ Match</span>`
        : `<span class="bad-pill" title="${escHtml(entry.sha256)}">✗ Diff</span>`;

      tr.innerHTML = `
        <td data-label="Dataset">${escHtml(entry.dataset)}</td>
        <td class="mono" data-label="Method">${escHtml(r.method)}</td>
        <td class="mono" data-label="Workers / depth">${escHtml(wd)}</td>
        <td class="mono" data-label="Time">${escHtml(fmtSeconds(r.seconds))}</td>
        <td class="mono" data-label="Retained">${escHtml(retained)}</td>
        <td class="mono" data-label="SHA-256">${shaBadge}</td>
        <td><button type="button" class="link-btn">View</button></td>
      `;
      tr.querySelector('button').addEventListener('click', async () => {
        ui.liveStatusMsg.textContent = `Loading ${entry.dataset} (${r.method})…`;
        try {
          const ds = await fetchDatasetFromUrls(entry.result_url, entry.volume_url, 'live');
          if (onDatasetLoaded(ds)) {
            ui.liveModal.close();
          }
        } catch (err) {
          ui.liveStatusMsg.textContent = `Load error: ${err.message}`;
        }
      });
      ui.liveHistoryBody.appendChild(tr);
    }
  }

  async function handleExecute(e) {
    e.preventDefault();
    if (!liveInfo) return;

    const method = ui.liveMethod.value;
    const noSlabs = WHOLE_VOLUME_METHODS.has(method);
    const clampedDepth = clampLiveDepth();
    const payload = {
      dataset: ui.liveDataset.value,
      method,
      workers: noSlabs ? 1 : Number(ui.liveWorkers.value),
    };
    if (!noSlabs) {
      payload.depth = clampedDepth;
    }

    ui.btnExecuteLive.disabled = true;
    ui.liveStatusMsg.textContent = `Running ${payload.method} on ${payload.dataset}…`;
    try {
      const res = await fetch('./api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      liveRuns.unshift({ ...data, dataset: payload.dataset });
      renderHistory();
      ui.liveStatusMsg.textContent = `Done in ${fmtSeconds(data.result.seconds)} · SHA-256 ${data.verified ? 'verified' : 'mismatch'}`;

      const ds = await fetchDatasetFromUrls(data.result_url, data.volume_url, 'live');
      onDatasetLoaded(ds);
    } catch (err) {
      ui.liveStatusMsg.textContent = `Error: ${err.message}`;
    } finally {
      ui.btnExecuteLive.disabled = false;
    }
  }

  async function probe() {
    if (window.location.protocol === 'file:' || globalThis.porepathData) {
      return;
    }
    try {
      const res = await fetch('./api/live', { cache: 'no-store' });
      if (!res.ok) return;
      const info = await res.json();
      if (!info || !info.live) return;
      liveInfo = info;
      populateControls(info);
      ui.btnLiveRun.hidden = false;
    } catch {
      // Silent no-op when running under static HTTP server
    }
  }

  function close() {
    ui.liveModal.close();
  }

  ui.btnLiveRun.addEventListener('click', () => {
    ui.liveModal.showModal();
  });
  ui.btnCloseLive.addEventListener('click', close);
  ui.liveModal.addEventListener('click', (e) => {
    if (e.target === ui.liveModal) close();
  });
  ui.liveDataset.addEventListener('change', syncLiveInputs);
  ui.liveMethod.addEventListener('change', syncLiveInputs);
  ui.liveForm.addEventListener('submit', handleExecute);

  return { probe, close };
}
