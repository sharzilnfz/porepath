import { createBenchmarksController } from './benchmarks.js';
import {
  buildDataset,
  fetchPresetManifest,
  fetchServerDataset,
  fmtBytes,
  fmtInt,
  fmtPercent,
  fmtSeconds,
  fmtThroughput,
  loadPresetDataset,
} from './data.js';
import { createLiveController } from './live.js';
import { PoreRenderer3D } from './renderer3d.js';
import { SliceViewer2D } from './slice2d.js';

const el = (id) => document.getElementById(id);

const CORRECTED_METHODS = new Set(['selective', 'blood-native', 'adaptive', 'recompute']);

const ui = {
  presetBar: el('presetBar'),
  statusPill: el('statusPill'),
  statusText: el('statusText'),
  datasetMeta: el('datasetMeta'),
  metaName: el('metaName'),
  metaShape: el('metaShape'),
  metaMethod: el('metaMethod'),
  metaWorkers: el('metaWorkers'),

  btnBenchmarks: el('btnBenchmarks'),
  btnLiveRun: el('btnLiveRun'),
  btnReloadServer: el('btnReloadServer'),
  localFileInput: el('localFileInput'),
  dropZone: el('dropZone'),
  dropOverlay: el('dropOverlay'),

  pendingToast: el('pendingToast'),
  pendingToastText: el('pendingToastText'),
  btnDismissToast: el('btnDismissToast'),

  viewportEmpty: el('viewportEmpty'),
  emptyBadge: el('emptyBadge'),
  emptyTitle: el('emptyTitle'),
  emptyMessage: el('emptyMessage'),
  btnEmptyLoad: el('btnEmptyLoad'),
  btnEmptyRetry: el('btnEmptyRetry'),
  pendingFileHint: el('pendingFileHint'),

  glCanvas: el('glCanvas'),
  glTelemetry: el('glTelemetry'),
  previewBadge: el('previewBadge'),
  btnToggleBox: el('btnToggleBox'),
  btnToggleSlabs: el('btnToggleSlabs'),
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

  parallelCard: el('parallelCard'),
  parallelSummaryTag: el('parallelSummaryTag'),
  rowSlabDecomp: el('rowSlabDecomp'),
  hpcSlabsDepth: el('hpcSlabsDepth'),
  rowComponents: el('rowComponents'),
  hpcComponents: el('hpcComponents'),
  rowRuns: el('rowRuns'),
  hpcRuns: el('hpcRuns'),
  rowRetained: el('rowRetained'),
  hpcRetained: el('hpcRetained'),
  rowCorrected: el('rowCorrected'),
  hpcCorrected: el('hpcCorrected'),
  rowAdaptive: el('rowAdaptive'),
  hpcAdaptive: el('hpcAdaptive'),
  phaseTimingWrap: el('phaseTimingWrap'),
  phaseTotalLabel: el('phaseTotalLabel'),
  phaseTimingBar: el('phaseTimingBar'),
  phaseTimingLegend: el('phaseTimingLegend'),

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

  benchmarksModal: el('benchmarksModal'),
  btnCloseBenchmarks: el('btnCloseBenchmarks'),
  benchVerifiedBadge: el('benchVerifiedBadge'),
  svgStorage: el('svgStorage'),
  svgPerf: el('svgPerf'),
  perfDatasetTabs: el('perfDatasetTabs'),
  perfCaveat: el('perfCaveat'),
  svgScaling: el('svgScaling'),
  benchExactnessBody: el('benchExactnessBody'),

  liveModal: el('liveModal'),
  btnCloseLive: el('btnCloseLive'),
  liveForm: el('liveForm'),
  liveDataset: el('liveDataset'),
  liveMethod: el('liveMethod'),
  liveWorkers: el('liveWorkers'),
  liveDepth: el('liveDepth'),
  btnExecuteLive: el('btnExecuteLive'),
  liveStatusMsg: el('liveStatusMsg'),
  liveHistoryBody: el('liveHistoryBody'),
};

const state = {
  dataset: null,
  presets: [],
  activePresetId: null,
  pendingJson: null,
  pendingJsonName: null,
  pendingBin: null,
  pendingBinName: null,
  playTimer: null,
};

let renderer = null;
const sliceViewer = new SliceViewer2D(
  ui.sliceCanvas,
  ui.profileCanvas,
  ui.sliceHoverReadout,
  () => syncSliceUI()
);

const benchmarksCtrl = createBenchmarksController(ui);
const liveCtrl = createLiveController(ui, {
  onDatasetLoaded(ds) {
    const ok = applyDataset(ds);
    if (ok) {
      state.activePresetId = null;
      renderPresetBar();
    }
    return ok;
  },
});

function setStatus(kind, text) {
  ui.statusPill.dataset.state = kind;
  ui.statusText.textContent = text;
}

function showToast(text, kind = 'info') {
  ui.pendingToast.dataset.kind = kind;
  ui.pendingToastText.textContent = text;
  ui.pendingToast.hidden = false;
}

function hideToast() {
  ui.pendingToast.hidden = true;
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

function formatSourceLabel(sourceLabel) {
  if (sourceLabel === 'embedded') return 'Embedded Demo';
  if (sourceLabel === 'server') return 'Server Dataset';
  if (sourceLabel === 'preset') return 'Preset Dataset';
  if (sourceLabel === 'live') return 'Live Run';
  return 'Local Dataset';
}

function formatWorkerChip(meta) {
  if (meta.method === 'metal') return 'GPU';
  if (meta.method === 'hybrid') return 'CPU+GPU';
  return `${meta.workers} ${meta.workers === 1 ? 'worker' : 'workers'}`;
}

function formatWorkerTable(meta) {
  if (meta.method === 'metal') return 'GPU (Metal)';
  if (meta.method === 'hybrid') return `CPU+GPU (${meta.workers}w)`;
  return `${fmtInt(meta.workers)} CPU ${meta.workers === 1 ? 'worker' : 'workers'}`;
}

function updatePendingHint() {
  let msg = '';
  if (state.pendingJson && !state.pendingBin) {
    msg = `Loaded ${state.pendingJsonName}. Now select or drop the matching volume.bin.`;
  } else if (state.pendingBin && !state.pendingJson) {
    msg = `Loaded ${state.pendingBinName}. Now select or drop the matching result.json.`;
  }
  if (msg) {
    ui.pendingFileHint.textContent = msg;
    ui.pendingFileHint.hidden = false;
    showToast(msg, 'info');
  } else {
    ui.pendingFileHint.hidden = true;
    if (ui.pendingToast.dataset.kind === 'info') {
      hideToast();
    }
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

function renderPhaseTimings(meta) {
  const phases = [
    { key: 'scanS', label: 'Scan', color: '#38bdf8' },
    { key: 'stitchS', label: 'Stitch', color: '#a78bfa' },
    { key: 'resolveS', label: 'Resolve', color: '#34d399' },
    { key: 'renderS', label: 'Render', color: '#2dd4bf' },
    { key: 'writeS', label: 'Write', color: '#f59e0b' },
  ].filter((p) => Number.isFinite(meta[p.key]) && meta[p.key] >= 0);

  if (phases.length === 0) {
    ui.phaseTimingWrap.hidden = true;
    return;
  }

  const sum = phases.reduce((acc, p) => acc + meta[p.key], 0);
  if (sum <= 0) {
    ui.phaseTimingWrap.hidden = true;
    return;
  }

  ui.phaseTimingWrap.hidden = false;
  ui.phaseTotalLabel.textContent = fmtSeconds(sum);
  ui.phaseTimingBar.innerHTML = '';
  ui.phaseTimingLegend.innerHTML = '';

  for (const p of phases) {
    const val = meta[p.key];
    const pct = (val / sum) * 100;
    const seg = document.createElement('div');
    seg.className = 'phase-seg';
    seg.style.width = `${pct.toFixed(2)}%`;
    seg.style.background = p.color;
    seg.title = `${p.label}: ${fmtSeconds(val)} (${pct.toFixed(1)}%)`;
    ui.phaseTimingBar.appendChild(seg);

    const item = document.createElement('span');
    item.className = 'phase-legend-item';
    item.innerHTML = `<span class="phase-dot" style="background:${p.color}"></span>${p.label} ${fmtSeconds(val)}`;
    ui.phaseTimingLegend.appendChild(item);
  }
}

function renderParallelTelemetry(meta, stats) {
  const hasSlabs =
    Number.isFinite(meta.slabs) && meta.slabs > 1 && Number.isFinite(meta.depth) && meta.depth > 0;
  if (hasSlabs) {
    ui.parallelSummaryTag.textContent = `${meta.slabs} slabs × ${meta.depth} Z`;
    ui.hpcSlabsDepth.textContent = `${fmtInt(meta.slabs)} slabs × ${fmtInt(meta.depth)} Z`;
  } else {
    ui.parallelSummaryTag.textContent = meta.method === 'metal' ? 'GPU Whole-Vol' : 'Whole Volume';
    ui.hpcSlabsDepth.textContent = meta.depth
      ? `1 slab (${fmtInt(meta.depth)} Z)`
      : 'Whole volume (no slabs)';
  }

  const hasComp = Number.isFinite(meta.localComponents) || Number.isFinite(meta.spanningNetworks);
  ui.rowComponents.hidden = !hasComp;
  if (hasComp) {
    const localStr = Number.isFinite(meta.localComponents)
      ? `${fmtInt(meta.localComponents)} local`
      : '—';
    const globalStr = Number.isFinite(meta.spanningNetworks)
      ? `${fmtInt(meta.spanningNetworks)} spanning`
      : '—';
    ui.hpcComponents.textContent = `${localStr} → ${globalStr}`;
  }

  const hasRuns = Number.isFinite(meta.runs) && meta.runs > 0;
  ui.rowRuns.hidden = !hasRuns;
  if (hasRuns) {
    ui.hpcRuns.textContent = `${fmtInt(meta.runs)} runs`;
  }

  const hasRetained = Number.isFinite(meta.retainedBytes);
  ui.rowRetained.hidden = !hasRetained;
  if (hasRetained) {
    const ratio = meta.retainedBytes > 0 ? stats.totalVoxels / meta.retainedBytes : null;
    const ratioText =
      ratio && ratio >= 1 ? ` (${ratio >= 10 ? ratio.toFixed(0) : ratio.toFixed(1)}× vs raw)` : '';
    ui.hpcRetained.textContent = `${fmtBytes(meta.retainedBytes)}${ratioText}`;
  }

  const hasCorrected = CORRECTED_METHODS.has(meta.method) && Number.isFinite(meta.corrected);
  ui.rowCorrected.hidden = !hasCorrected;
  if (hasCorrected) {
    const pct = meta.foreground > 0 ? ` (${((meta.corrected / meta.foreground) * 100).toFixed(2)}%)` : '';
    ui.hpcCorrected.textContent = `${fmtInt(meta.corrected)}${pct}`;
  }

  const hasAdaptive = Number.isFinite(meta.adaptiveRecomputeSlabs) && meta.adaptiveRecomputeSlabs > 0;
  ui.rowAdaptive.hidden = !hasAdaptive;
  if (hasAdaptive) {
    ui.hpcAdaptive.textContent = `${fmtInt(meta.adaptiveRecomputeSlabs)} slabs`;
  }

  renderPhaseTimings(meta);
}

function applyDataset(dataset) {
  let prepared = null;
  if (renderer) {
    try {
      prepared = renderer.prepareVolume(dataset);
    } catch (err) {
      setStatus('error', '3D mesh budget exceeded');
      if (state.dataset) {
        showToast(`Could not load "${dataset.meta.name}": ${err.message}`, 'error');
      } else {
        showEmptyState('Mesh Budget Error', 'Volume Too Large for WebGL', err.message);
      }
      return false;
    }
  }

  stopPlayback();
  hideToast();
  state.dataset = dataset;
  const { meta, stats, warnings } = dataset;
  const [Z, Y, X] = meta.shape;

  ui.chkSyncClip.checked = false;
  hideEmptyState();
  setStatus('ready', formatSourceLabel(dataset.sourceLabel));

  ui.datasetMeta.hidden = false;
  ui.metaName.textContent = ui.metaName.title = meta.name;
  ui.metaShape.textContent = `${Z}×${Y}×${X}`;
  ui.metaMethod.textContent = ui.metaMethod.title = meta.method;
  ui.metaWorkers.textContent = formatWorkerChip(meta);

  ui.statPercolates.textContent = stats.percolates ? 'Percolates' : 'No spanning path';
  ui.statPercolates.classList.toggle('percolates', stats.percolates);
  ui.statPercolates.classList.toggle('no-percolation', !stats.percolates);

  ui.kpiPorosity.textContent = fmtPercent(stats.porosity);
  ui.kpiForeground.textContent = `${fmtInt(meta.foreground)} pore voxels`;

  ui.kpiSpanningShare.textContent = fmtPercent(stats.spanningOfPores);
  ui.kpiSpanningCount.textContent = `${fmtInt(meta.spanning)} voxels`;

  ui.kpiIsolatedShare.textContent = fmtPercent(stats.isolatedOfPores);
  ui.kpiIsolatedCount.textContent = `${fmtInt(stats.isolated)} voxels`;

  ui.kpiSeconds.textContent = fmtSeconds(meta.seconds);
  ui.kpiThroughput.textContent = stats.voxelsPerSecond
    ? fmtThroughput(stats.voxelsPerSecond)
    : '—';

  ui.barSpanning.style.width = `${(stats.spanningOfTotal * 100).toFixed(3)}%`;
  ui.barIsolated.style.width = `${(stats.isolatedOfTotal * 100).toFixed(3)}%`;
  ui.barRock.style.width = `${(stats.rockOfTotal * 100).toFixed(3)}%`;

  ui.lblCompSpanning.textContent = `Span ${fmtPercent(stats.spanningOfTotal, 1)}`;
  ui.lblCompIsolated.textContent = `Other ${fmtPercent(stats.isolatedOfTotal, 1)}`;
  ui.lblCompRock.textContent = `Rock ${fmtPercent(stats.rockOfTotal, 1)}`;

  ui.tblShape.textContent = `${Z} × ${Y} × ${X}`;
  ui.tblTotalVoxels.textContent = fmtInt(stats.totalVoxels);
  ui.tblMethod.textContent = meta.method;
  ui.tblWorkers.textContent = formatWorkerTable(meta);

  renderParallelTelemetry(meta, stats);

  if (warnings.length > 0) {
    ui.dataWarning.textContent = warnings.join(' ');
    ui.dataWarning.hidden = false;
  } else {
    ui.dataWarning.hidden = true;
  }

  if (renderer && prepared) {
    renderer.commitVolume(prepared);
    const hasSlabs =
      Number.isFinite(meta.slabs) && meta.slabs > 1 && Number.isFinite(meta.depth) && meta.depth > 0;
    ui.btnToggleSlabs.disabled = !hasSlabs;
    ui.btnToggleSlabs.classList.toggle('active', hasSlabs);
    ui.btnToggleSlabs.setAttribute('aria-pressed', String(hasSlabs));
    renderer.setShowSlabs(hasSlabs);

    if (prepared.stride > 1) {
      ui.previewBadge.textContent = `3D preview ${prepared.stride}× · 2D full-res`;
      ui.previewBadge.hidden = false;
    } else {
      ui.previewBadge.hidden = true;
    }
  }

  configureClipSliders(X, Y, Z);
  sliceViewer.setDataset(dataset);
  syncSliceUI();
  return true;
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
  const [Z, Y, X] = state.dataset.meta.shape;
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
    ui.clipXMin.value = 0;
    ui.clipXMax.value = sliceViewer.axis === 'x' ? idxPlusOne : X;
    ui.clipYMin.value = 0;
    ui.clipYMax.value = sliceViewer.axis === 'y' ? idxPlusOne : Y;
    ui.clipZMin.value = 0;
    ui.clipZMax.value = sliceViewer.axis === 'z' ? idxPlusOne : Z;
    updateClipFromSliders();
  }
}

async function loadFromServer() {
  setStatus('loading', 'Fetching ./result.json & ./volume.bin…');
  try {
    const dataset = await fetchServerDataset();
    applyDataset(dataset);
    if (state.presets.length > 0) {
      state.activePresetId = state.presets[0].id;
      renderPresetBar();
    }
  } catch (err) {
    setStatus('error', 'Server data unavailable');
    if (!state.dataset) {
      showEmptyState(
        'Awaiting Data',
        'No Server Dataset Found',
        `${err.message} Serve ./result.json and ./volume.bin or load a local pair from disk.`
      );
    } else {
      showToast(err.message, 'error');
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
        if (!state.dataset) {
          showEmptyState('Parse Error', 'Could Not Parse JSON', err.message);
        } else {
          showToast(`Invalid JSON (${file.name}): ${err.message}`, 'error');
        }
        return;
      }
    } else if (
      lower.endsWith('.bin') ||
      lower.endsWith('.raw') ||
      file.type === 'application/octet-stream' ||
      !lower.includes('.')
    ) {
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
      if (applyDataset(ds)) {
        state.activePresetId = null;
        renderPresetBar();
      }
    } catch (err) {
      state.pendingJson = null;
      state.pendingBin = null;
      state.pendingJsonName = null;
      state.pendingBinName = null;
      updatePendingHint();
      setStatus('error', 'Dataset validation failed');
      if (!state.dataset) {
        showEmptyState('Validation Error', 'Dataset Mismatch', err.message);
      } else {
        showToast(`Dataset mismatch: ${err.message}`, 'error');
      }
    }
  } else {
    setStatus('loading', 'Waiting for second file…');
  }
}

function renderPresetBar() {
  if (!state.presets || state.presets.length <= 1) {
    ui.presetBar.hidden = true;
    return;
  }
  ui.presetBar.hidden = false;
  ui.presetBar.innerHTML = '';
  for (const preset of state.presets) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-btn' + (preset.id === state.activePresetId ? ' active' : '');
    btn.setAttribute('aria-pressed', String(preset.id === state.activePresetId));
    btn.textContent = preset.label;
    btn.title = preset.shape ? `${preset.label} (${preset.shape.join('×')})` : preset.label;
    btn.addEventListener('click', () => switchPreset(preset));
    ui.presetBar.appendChild(btn);
  }
}

async function switchPreset(preset) {
  setStatus('loading', `Loading ${preset.label}…`);
  try {
    const ds = await loadPresetDataset(preset);
    if (applyDataset(ds)) {
      state.activePresetId = preset.id;
      renderPresetBar();
    }
  } catch (err) {
    setStatus('error', `Failed to load ${preset.label}`);
    showToast(`Failed to load preset "${preset.label}": ${err.message}`, 'error');
  }
}

async function initPresets() {
  state.presets = await fetchPresetManifest();
  if (state.presets.length > 0 && !state.activePresetId) {
    state.activePresetId = state.presets[0].id;
  }
  renderPresetBar();
}

function selectOption(button, selector) {
  document.querySelectorAll(selector).forEach((option) => {
    option.classList.toggle('active', option === button);
    option.setAttribute('aria-pressed', String(option === button));
  });
}

function initUI() {
  document.querySelectorAll('[data-render-mode], [data-pore-filter], [data-axis], #hudRight button').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.classList.contains('active')));
  });
  try {
    renderer = new PoreRenderer3D(ui.glCanvas, (text) => {
      ui.glTelemetry.textContent = text;
    });
  } catch (err) {
    ui.glTelemetry.textContent = 'WebGL unavailable';
    showEmptyState('WebGL Error', '3D Context Unavailable', err.message);
  }

  ui.btnDismissToast.addEventListener('click', hideToast);
  ui.btnReloadServer.addEventListener('click', loadFromServer);
  ui.btnEmptyRetry.addEventListener('click', loadFromServer);
  el('btnLocalLoad').addEventListener('click', () => ui.localFileInput.click());
  ui.btnEmptyLoad.addEventListener('click', () => ui.localFileInput.click());
  ui.localFileInput.addEventListener('change', (e) => {
    handleLocalFiles(e.target.files);
    e.target.value = '';
  });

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

  document.querySelectorAll('[data-render-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectOption(btn, '[data-render-mode]');
      const mode = btn.dataset.renderMode;
      ui.pointSizeRow.hidden = mode !== 'points';
      ui.aoStrengthRow.hidden = mode !== 'surface';
      try {
        if (renderer) renderer.setRenderMode(mode);
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
  });

  document.querySelectorAll('[data-pore-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectOption(btn, '[data-pore-filter]');
      const filter = btn.dataset.poreFilter;
      if (renderer) renderer.setPoreFilter(filter);
      sliceViewer.setFilter(filter);
    });
  });

  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (renderer) renderer.setCameraPreset(btn.dataset.cam);
    });
  });

  ui.btnToggleBox.addEventListener('click', () => {
    const active = ui.btnToggleBox.classList.toggle('active');
    ui.btnToggleBox.setAttribute('aria-pressed', String(active));
    if (renderer) renderer.setShowBox(active);
  });
  ui.btnToggleSlabs.addEventListener('click', () => {
    if (ui.btnToggleSlabs.disabled) return;
    const active = ui.btnToggleSlabs.classList.toggle('active');
    ui.btnToggleSlabs.setAttribute('aria-pressed', String(active));
    if (renderer) renderer.setShowSlabs(active);
  });
  ui.btnToggleSlicePlane.addEventListener('click', () => {
    const active = ui.btnToggleSlicePlane.classList.toggle('active');
    ui.btnToggleSlicePlane.setAttribute('aria-pressed', String(active));
    if (renderer) renderer.setShowSlicePlane(active);
  });

  document.querySelectorAll('[data-axis]').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectOption(btn, '[data-axis]');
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

  window.addEventListener('keydown', (e) => {
    if (ui.benchmarksModal.open || ui.liveModal.open) {
      if (ui.benchmarksModal.open && e.key.toLowerCase() === 'b') benchmarksCtrl.close();
      return;
    }
    if (e.key === ' ' && e.target.closest('button')) return;
    if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.key === '1') renderer?.setCameraPreset('iso');
    else if (e.key === '2') renderer?.setCameraPreset('front');
    else if (e.key === '3') renderer?.setCameraPreset('top');
    else if (e.key === '4') renderer?.setCameraPreset('side');
    else if (e.key === 'r' || e.key === 'R') renderer?.setCameraPreset('reset');
    else if (e.key === 's' || e.key === 'S') ui.btnToggleSlabs.click();
    else if (e.key === 'b' || e.key === 'B') benchmarksCtrl.toggle();
    else if (e.key === '[') { sliceViewer.setIndex(sliceViewer.index - 1); syncSliceUI(); }
    else if (e.key === ']') { sliceViewer.setIndex(sliceViewer.index + 1); syncSliceUI(); }
    else if (e.key === ' ') { e.preventDefault(); ui.btnSlicePlay.click(); }
  });

  window.addEventListener('resize', () => {
    if (state.dataset) sliceViewer.render();
  });
}

initUI();
initPresets();
loadFromServer();
liveCtrl.probe();
