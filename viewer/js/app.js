import {
  buildDataset,
  fetchServerDataset,
  fmtInt,
  fmtPercent,
  fmtSeconds,
  fmtThroughput,
} from './data.js';
import { PoreRenderer3D } from './renderer3d.js';
import { SliceViewer2D } from './slice2d.js';

const el = (id) => document.getElementById(id);

const ui = {
  statusPill: el('statusPill'),
  statusText: el('statusText'),
  datasetMeta: el('datasetMeta'),
  metaName: el('metaName'),
  metaShape: el('metaShape'),
  metaMethod: el('metaMethod'),
  metaWorkers: el('metaWorkers'),

  btnReloadServer: el('btnReloadServer'),
  localFileInput: el('localFileInput'),
  dropZone: el('dropZone'),
  dropOverlay: el('dropOverlay'),

  viewportEmpty: el('viewportEmpty'),
  emptyBadge: el('emptyBadge'),
  emptyTitle: el('emptyTitle'),
  emptyMessage: el('emptyMessage'),
  btnEmptyLoad: el('btnEmptyLoad'),
  btnEmptyRetry: el('btnEmptyRetry'),
  pendingFileHint: el('pendingFileHint'),

  glCanvas: el('glCanvas'),
  glTelemetry: el('glTelemetry'),
  btnToggleBox: el('btnToggleBox'),
  btnToggleSlicePlane: el('btnToggleSlicePlane'),

  statPercolates: el('statPercolates'),
  kpiPorosity: el('kpiPorosity'),
  kpiForeground: el('kpiForeground'),
  kpiSpanningShare: el('kpiSpanningShare'),
  kpiSpanningCount: el('kpiSpanningCount'),
  kpiIsolatedShare: el('kpiIsolatedShare'),
  kpiIsolatedCount: el('kpiIsolatedCount'),
  kpiSeconds: el('kpiSeconds'),
  kpiThroughput: el('kpiThroughput'),

  barSpanning: el('barSpanning'),
  barIsolated: el('barIsolated'),
  barRock: el('barRock'),
  lblCompSpanning: el('lblCompSpanning'),
  lblCompIsolated: el('lblCompIsolated'),
  lblCompRock: el('lblCompRock'),

  tblShape: el('tblShape'),
  tblTotalVoxels: el('tblTotalVoxels'),
  tblMethod: el('tblMethod'),
  tblWorkers: el('tblWorkers'),
  dataWarning: el('dataWarning'),

  sliceCanvas: el('sliceCanvas'),
  profileCanvas: el('profileCanvas'),
  sliceHoverReadout: el('sliceHoverReadout'),
  sliceSlider: el('sliceSlider'),
  btnSlicePrev: el('btnSlicePrev'),
  btnSliceNext: el('btnSliceNext'),
  btnSlicePlay: el('btnSlicePlay'),
  sliceIndexLabel: el('sliceIndexLabel'),
  sliceStatsLabel: el('sliceStatsLabel'),
  profileAxisLabel: el('profileAxisLabel'),
  chkSyncClip: el('chkSyncClip'),

  btnResetClip: el('btnResetClip'),
  clipZMin: el('clipZMin'),
  clipZMax: el('clipZMax'),
  clipZVal: el('clipZVal'),
  clipYMin: el('clipYMin'),
  clipYMax: el('clipYMax'),
  clipYVal: el('clipYVal'),
  clipXMin: el('clipXMin'),
  clipXMax: el('clipXMax'),
  clipXVal: el('clipXVal'),

  pointSizeRow: el('pointSizeRow'),
  pointSizeSlider: el('pointSizeSlider'),
  pointSizeVal: el('pointSizeVal'),
  aoStrengthRow: el('aoStrengthRow'),
  aoStrengthSlider: el('aoStrengthSlider'),
  aoStrengthVal: el('aoStrengthVal'),
};

const state = {
  dataset: null,
  pendingJson: null,
  pendingJsonName: null,
  pendingBin: null,
  pendingBinName: null,
  playTimer: null,
};

let renderer = null;
const sliceViewer = new SliceViewer2D(ui.sliceCanvas, ui.profileCanvas, ui.sliceHoverReadout);

function setStatus(kind, text) {
  ui.statusPill.dataset.state = kind;
  ui.statusText.textContent = text;
}

function showEmptyState(badge, title, message) {
  ui.emptyBadge.textContent = badge;
  ui.emptyTitle.textContent = title;
  ui.emptyMessage.textContent = message;
  ui.viewportEmpty.hidden = false;
}

function hideEmptyState() {
  ui.viewportEmpty.hidden = true;
}

function updatePendingHint() {
  if (state.pendingJson && !state.pendingBin) {
    ui.pendingFileHint.textContent = `Loaded ${state.pendingJsonName}. Now select or drop the matching volume.bin.`;
    ui.pendingFileHint.hidden = false;
  } else if (state.pendingBin && !state.pendingJson) {
    ui.pendingFileHint.textContent = `Loaded ${state.pendingBinName}. Now select or drop the matching result.json.`;
    ui.pendingFileHint.hidden = false;
  } else {
    ui.pendingFileHint.hidden = true;
  }
}

function stopPlayback() {
  if (state.playTimer !== null) {
    clearInterval(state.playTimer);
    state.playTimer = null;
    ui.btnSlicePlay.classList.remove('playing');
    ui.btnSlicePlay.innerHTML = '&#9654;';
  }
}

function applyDataset(dataset) {
  stopPlayback();
  state.dataset = dataset;
  const { meta, stats, warnings } = dataset;
  const [Z, Y, X] = meta.shape;

  hideEmptyState();
  setStatus('ready', dataset.sourceLabel === 'server' ? 'Server Dataset' : 'Local Dataset');

  ui.datasetMeta.hidden = false;
  ui.metaName.textContent = meta.name;
  ui.metaShape.textContent = `${Z}×${Y}×${X}`;
  ui.metaMethod.textContent = meta.method;
  ui.metaWorkers.textContent = `${meta.workers} ${meta.workers === 1 ? 'worker' : 'workers'}`;

  // Percolation badge
  ui.statPercolates.textContent = stats.percolates ? 'Percolating' : 'Non-Percolating';
  ui.statPercolates.classList.toggle('percolates', stats.percolates);
  ui.statPercolates.classList.toggle('no-percolation', !stats.percolates);

  ui.kpiPorosity.textContent = fmtPercent(stats.porosity);
  ui.kpiForeground.textContent = `${fmtInt(meta.foreground)} pore vox`;

  ui.kpiSpanningShare.textContent = fmtPercent(stats.spanningOfPores);
  ui.kpiSpanningCount.textContent = `${fmtInt(meta.spanning)} vox`;

  ui.kpiIsolatedShare.textContent = fmtPercent(stats.isolatedOfPores);
  ui.kpiIsolatedCount.textContent = `${fmtInt(stats.isolated)} vox`;

  ui.kpiSeconds.textContent = fmtSeconds(meta.seconds);
  ui.kpiThroughput.textContent = stats.voxelsPerSecond
    ? fmtThroughput(stats.voxelsPerSecond)
    : '—';

  // Composition bar
  ui.barSpanning.style.width = `${(stats.spanningOfTotal * 100).toFixed(3)}%`;
  ui.barIsolated.style.width = `${(stats.isolatedOfTotal * 100).toFixed(3)}%`;
  ui.barRock.style.width = `${(stats.rockOfTotal * 100).toFixed(3)}%`;

  ui.lblCompSpanning.textContent = `Span ${fmtPercent(stats.spanningOfTotal, 1)}`;
  ui.lblCompIsolated.textContent = `Other ${fmtPercent(stats.isolatedOfTotal, 1)}`;
  ui.lblCompRock.textContent = `Rock ${fmtPercent(stats.rockOfTotal, 1)}`;

  // Metadata table
  ui.tblShape.textContent = `${Z} × ${Y} × ${X}`;
  ui.tblTotalVoxels.textContent = fmtInt(stats.totalVoxels);
  ui.tblMethod.textContent = meta.method;
  ui.tblWorkers.textContent = meta.method === 'metal' ? 'GPU' : fmtInt(meta.workers);
  el('payloadRow').hidden = !Number.isFinite(meta.retainedBytes);
  el('payloadSize').textContent = fmtInt(meta.retainedBytes) + ' B';
  el('correctionRow').hidden = meta.method !== 'selective' || !Number.isFinite(meta.corrected);
  el('corrections').textContent = fmtInt(meta.corrected);

  if (warnings.length > 0) {
    ui.dataWarning.textContent = warnings.join(' ');
    ui.dataWarning.hidden = false;
  } else {
    ui.dataWarning.hidden = true;
  }

  // Configure clipping ranges
  configureClipSliders(X, Y, Z);

  // Load into 3D renderer and 2D slice viewer
  if (renderer) {
    renderer.setVolume(dataset);
  }
  sliceViewer.setDataset(dataset);
  syncSliceUI();
}

function configureClipSliders(X, Y, Z) {
  const setup = (minEl, maxEl, limit) => {
    minEl.min = 0; minEl.max = limit; minEl.value = 0;
    maxEl.min = 0; maxEl.max = limit; maxEl.value = limit;
  };
  setup(ui.clipXMin, ui.clipXMax, X);
  setup(ui.clipYMin, ui.clipYMax, Y);
  setup(ui.clipZMin, ui.clipZMax, Z);
  updateClipFromSliders();
}

function updateClipFromSliders() {
  if (!state.dataset) return;
  const clampPair = (minEl, maxEl) => {
    let a = Number(minEl.value);
    let b = Number(maxEl.value);
    if (a > b) {
      b = a;
      maxEl.value = b;
    }
    return [a, b];
  };

  const [x0, x1] = clampPair(ui.clipXMin, ui.clipXMax);
  const [y0, y1] = clampPair(ui.clipYMin, ui.clipYMax);
  const [z0, z1] = clampPair(ui.clipZMin, ui.clipZMax);

  ui.clipXVal.textContent = `${x0} – ${x1}`;
  ui.clipYVal.textContent = `${y0} – ${y1}`;
  ui.clipZVal.textContent = `${z0} – ${z1}`;

  if (renderer) {
    renderer.setClip([x0, y0, z0], [x1, y1, z1]);
  }
}

function syncSliceUI() {
  if (!state.dataset) return;
  const len = sliceViewer.getAxisLength();
  ui.sliceSlider.min = 0;
  ui.sliceSlider.max = Math.max(0, len - 1);
  ui.sliceSlider.value = sliceViewer.index;
  ui.sliceIndexLabel.textContent = `Slice ${sliceViewer.index} / ${Math.max(0, len - 1)}`;
  ui.profileAxisLabel.textContent = `Along ${sliceViewer.axis.toUpperCase()}`;

  const counts = sliceViewer.getCurrentSliceCounts();
  const spPct = counts.area > 0 ? ((counts.spanning / counts.area) * 100).toFixed(1) : '0.0';
  const isoPct = counts.area > 0 ? ((counts.isolated / counts.area) * 100).toFixed(1) : '0.0';
  ui.sliceStatsLabel.textContent = `Span ${spPct}% · Other ${isoPct}%`;

  if (renderer) {
    renderer.updateSlicePlane(
      sliceViewer.axis,
      sliceViewer.index,
      state.dataset.volume,
      state.dataset.meta.shape
    );
  }

  if (ui.chkSyncClip.checked) {
    const idxPlusOne = sliceViewer.index + 1;
    if (sliceViewer.axis === 'z') ui.clipZMax.value = idxPlusOne;
    else if (sliceViewer.axis === 'y') ui.clipYMax.value = idxPlusOne;
    else ui.clipXMax.value = idxPlusOne;
    updateClipFromSliders();
  }
}

async function loadFromServer() {
  setStatus('loading', 'Fetching /result.json & /volume.bin…');
  try {
    const dataset = await fetchServerDataset();
    applyDataset(dataset);
  } catch (err) {
    setStatus('error', 'Server data unavailable');
    if (!state.dataset) {
      showEmptyState(
        'Awaiting Data',
        'No Server Dataset Found',
        `${err.message} Serve result.json and volume.bin or load a local pair from disk.`
      );
    }
  }
}

async function handleLocalFiles(fileList) {
  const files = Array.from(fileList || []);
  if (files.length === 0) return;

  for (const file of files) {
    const lower = file.name.toLowerCase();
    if (lower.endsWith('.json') || file.type === 'application/json') {
      try {
        const text = await file.text();
        state.pendingJson = JSON.parse(text);
        state.pendingJsonName = file.name;
      } catch (err) {
        setStatus('error', `Invalid JSON: ${file.name}`);
        showEmptyState('Parse Error', 'Could Not Parse JSON', err.message);
        return;
      }
    } else if (lower.endsWith('.bin') || lower.endsWith('.raw') || file.type === 'application/octet-stream' || !lower.includes('.')) {
      state.pendingBin = await file.arrayBuffer();
      state.pendingBinName = file.name;
    }
  }

  updatePendingHint();

  if (state.pendingJson && state.pendingBin) {
    try {
      const ds = buildDataset(state.pendingJson, state.pendingBin, 'local');
      state.pendingJson = null;
      state.pendingBin = null;
      state.pendingJsonName = null;
      state.pendingBinName = null;
      updatePendingHint();
      applyDataset(ds);
    } catch (err) {
      setStatus('error', 'Dataset validation failed');
      showEmptyState('Validation Error', 'Dataset Mismatch', err.message);
    }
  } else {
    setStatus('loading', 'Waiting for second file…');
  }
}

function initUI() {
  // WebGL init
  try {
    renderer = new PoreRenderer3D(ui.glCanvas, (text) => {
      ui.glTelemetry.textContent = text;
    });
  } catch (err) {
    ui.glTelemetry.textContent = 'WebGL unavailable';
    showEmptyState('WebGL Error', '3D Context Unavailable', err.message);
  }

  // Server reload & local file picker
  ui.btnReloadServer.addEventListener('click', loadFromServer);
  ui.btnEmptyRetry.addEventListener('click', loadFromServer);
  ui.btnEmptyLoad.addEventListener('click', () => ui.localFileInput.click());
  ui.localFileInput.addEventListener('change', (e) => {
    handleLocalFiles(e.target.files);
    e.target.value = '';
  });

  // Drag and drop pair anywhere on workspace
  let dragDepth = 0;
  ui.dropZone.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth++;
    ui.dropOverlay.hidden = false;
  });
  ui.dropZone.addEventListener('dragover', (e) => e.preventDefault());
  ui.dropZone.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) ui.dropOverlay.hidden = true;
  });
  ui.dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    ui.dropOverlay.hidden = true;
    handleLocalFiles(e.dataTransfer?.files);
  });

  // Render mode toggle
  document.querySelectorAll('[data-render-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-render-mode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const mode = btn.dataset.renderMode;
      ui.pointSizeRow.hidden = mode !== 'points';
      ui.aoStrengthRow.hidden = mode !== 'surface';
      if (renderer) renderer.setRenderMode(mode);
    });
  });

  // Pore class filter toggle
  document.querySelectorAll('[data-pore-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-pore-filter]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const filter = btn.dataset.poreFilter;
      if (renderer) renderer.setPoreFilter(filter);
      sliceViewer.setFilter(filter);
    });
  });

  // Camera presets
  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (renderer) renderer.setCameraPreset(btn.dataset.cam);
    });
  });

  // Box & 3D Slice plane toggles
  ui.btnToggleBox.addEventListener('click', () => {
    const active = ui.btnToggleBox.classList.toggle('active');
    if (renderer) renderer.setShowBox(active);
  });
  ui.btnToggleSlicePlane.addEventListener('click', () => {
    const active = ui.btnToggleSlicePlane.classList.toggle('active');
    if (renderer) renderer.setShowSlicePlane(active);
  });

  // 2D Slice axis & scrubber
  document.querySelectorAll('[data-axis]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-axis]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      sliceViewer.setAxis(btn.dataset.axis);
      syncSliceUI();
    });
  });

  ui.sliceSlider.addEventListener('input', () => {
    sliceViewer.setIndex(Number(ui.sliceSlider.value));
    syncSliceUI();
  });

  ui.btnSlicePrev.addEventListener('click', () => {
    sliceViewer.setIndex(sliceViewer.index - 1);
    syncSliceUI();
  });

  ui.btnSliceNext.addEventListener('click', () => {
    sliceViewer.setIndex(sliceViewer.index + 1);
    syncSliceUI();
  });

  ui.btnSlicePlay.addEventListener('click', () => {
    if (!state.dataset) return;
    if (state.playTimer !== null) {
      stopPlayback();
      return;
    }
    ui.btnSlicePlay.classList.add('playing');
    ui.btnSlicePlay.innerHTML = '&#10074;&#10074;';
    state.playTimer = setInterval(() => {
      const len = sliceViewer.getAxisLength();
      if (len <= 1) return;
      sliceViewer.setIndex((sliceViewer.index + 1) % len);
      syncSliceUI();
    }, 90);
  });

  ui.chkSyncClip.addEventListener('change', () => {
    if (ui.chkSyncClip.checked) {
      syncSliceUI();
    } else if (state.dataset) {
      const [Z, Y, X] = state.dataset.meta.shape;
      configureClipSliders(X, Y, Z);
    }
  });

  // 3D Clipping sliders
  [ui.clipXMin, ui.clipXMax, ui.clipYMin, ui.clipYMax, ui.clipZMin, ui.clipZMax].forEach((s) => {
    s.addEventListener('input', () => {
      ui.chkSyncClip.checked = false;
      updateClipFromSliders();
    });
  });

  ui.btnResetClip.addEventListener('click', () => {
    if (!state.dataset) return;
    ui.chkSyncClip.checked = false;
    const [Z, Y, X] = state.dataset.meta.shape;
    configureClipSliders(X, Y, Z);
  });

  // Appearance sliders
  ui.pointSizeSlider.addEventListener('input', () => {
    const v = Number(ui.pointSizeSlider.value);
    ui.pointSizeVal.textContent = `${v.toFixed(1)} px`;
    if (renderer) renderer.setPointSize(v);
  });

  ui.aoStrengthSlider.addEventListener('input', () => {
    const pct = Number(ui.aoStrengthSlider.value);
    ui.aoStrengthVal.textContent = `${pct}%`;
    if (renderer) renderer.setAoStrength(pct / 100);
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.key === '1') renderer?.setCameraPreset('iso');
    else if (e.key === '2') renderer?.setCameraPreset('front');
    else if (e.key === '3') renderer?.setCameraPreset('top');
    else if (e.key === '4') renderer?.setCameraPreset('side');
    else if (e.key === 'r' || e.key === 'R') renderer?.setCameraPreset('reset');
    else if (e.key === '[') { sliceViewer.setIndex(sliceViewer.index - 1); syncSliceUI(); }
    else if (e.key === ']') { sliceViewer.setIndex(sliceViewer.index + 1); syncSliceUI(); }
    else if (e.key === ' ') { e.preventDefault(); ui.btnSlicePlay.click(); }
  });

  window.addEventListener('resize', () => {
    if (state.dataset) sliceViewer.render();
  });
}

initUI();
loadFromServer();
