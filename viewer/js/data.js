/**
 * Porepath data loader, binary parser, preset/benchmark loader, and statistics engine.
 * Contract:
 *   GET ./result.json -> { shape:[z,y,x], foreground, spanning, seconds, workers, method, name, ... }
 *   GET ./volume.bin  -> raw Uint8Array in C-order [z][y][x]: 0=rock, 1=isolated, 2=spanning
 */

function optNum(v) {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

export function validateResult(raw) {
  if (!raw || typeof raw !== 'object') {
    throw new Error('result.json must be a JSON object.');
  }
  const { shape, foreground, spanning, seconds, workers, method, name } = raw;
  if (
    !Array.isArray(shape) ||
    shape.length !== 3 ||
    !shape.every((d) => Number.isInteger(d) && d > 0)
  ) {
    throw new Error('result.json "shape" must be [z, y, x] of positive integers.');
  }
  if (!Number.isFinite(foreground) || foreground < 0) {
    throw new Error('result.json "foreground" must be a non-negative number.');
  }
  if (!Number.isFinite(spanning) || spanning < 0) {
    throw new Error('result.json "spanning" must be a non-negative number.');
  }
  if (!Number.isFinite(seconds) || seconds < 0) {
    throw new Error('result.json "seconds" must be a non-negative number.');
  }
  if (!Number.isFinite(workers) || workers < 0) {
    throw new Error('result.json "workers" must be a non-negative number.');
  }

  return {
    shape: [shape[0], shape[1], shape[2]],
    foreground: Math.round(foreground),
    spanning: Math.round(spanning),
    seconds: Number(seconds),
    workers: Math.round(workers),
    method: typeof method === 'string' && method.trim() ? method.trim() : 'unknown',
    name: typeof name === 'string' && name.trim() ? name.trim() : 'unnamed',
    depth: optNum(raw.depth),
    slabs: optNum(raw.slabs),
    runs: optNum(raw.runs),
    localComponents: optNum(raw.local_components),
    spanningNetworks: optNum(raw.spanning_networks),
    retainedBytes: optNum(raw.retained_run_bytes),
    corrected: optNum(raw.corrected_voxels),
    scanS: optNum(raw.scan_s),
    stitchS: optNum(raw.stitch_s),
    resolveS: optNum(raw.resolve_s),
    renderS: optNum(raw.render_s),
    writeS: optNum(raw.write_s),
    adaptiveRecomputeSlabs: optNum(raw.adaptive_recompute_slabs),
  };
}

export function buildDataset(rawResult, arrayBuffer, sourceLabel = 'server') {
  const meta = validateResult(rawResult);
  const [Z, Y, X] = meta.shape;
  const totalVoxels = Z * Y * X;
  const volume = new Uint8Array(arrayBuffer);

  if (volume.byteLength !== totalVoxels) {
    throw new Error(
      `volume.bin byte length (${volume.byteLength.toLocaleString()}) does not match shape ${Z}×${Y}×${X} (${totalVoxels.toLocaleString()} bytes).`
    );
  }

  // Single pass over volume.bin to compute real per-slice profiles and verify counts.
  const profZSpan = new Uint32Array(Z);
  const profZIso = new Uint32Array(Z);
  const profYSpan = new Uint32Array(Y);
  const profYIso = new Uint32Array(Y);
  const profXSpan = new Uint32Array(X);
  const profXIso = new Uint32Array(X);

  let binIsolated = 0;
  let binSpanning = 0;
  let binOther = 0;

  let idx = 0;
  for (let z = 0; z < Z; z++) {
    let zSpan = 0;
    let zIso = 0;
    for (let y = 0; y < Y; y++) {
      let ySpan = 0;
      let yIso = 0;
      for (let x = 0; x < X; x++) {
        const v = volume[idx++];
        if (v === 2) {
          binSpanning++;
          zSpan++;
          ySpan++;
          profXSpan[x]++;
        } else if (v === 1) {
          binIsolated++;
          zIso++;
          yIso++;
          profXIso[x]++;
        } else if (v !== 0) {
          binOther++;
        }
      }
      profYSpan[y] += ySpan;
      profYIso[y] += yIso;
    }
    profZSpan[z] = zSpan;
    profZIso[z] = zIso;
  }

  const warnings = [];
  const binForeground = binIsolated + binSpanning;
  if (binOther > 0) {
    warnings.push(`volume.bin contains ${binOther.toLocaleString()} voxels outside {0, 1, 2}.`);
  }
  if (binForeground !== meta.foreground) {
    warnings.push(
      `result.json foreground (${meta.foreground.toLocaleString()}) differs from volume.bin non-rock count (${binForeground.toLocaleString()}).`
    );
  }
  if (binSpanning !== meta.spanning) {
    warnings.push(
      `result.json spanning (${meta.spanning.toLocaleString()}) differs from volume.bin class-2 count (${binSpanning.toLocaleString()}).`
    );
  }

  const isolated = Math.max(0, meta.foreground - meta.spanning);
  const rock = Math.max(0, totalVoxels - meta.foreground);
  const porosity = totalVoxels > 0 ? meta.foreground / totalVoxels : 0;
  const spanningOfPores = meta.foreground > 0 ? meta.spanning / meta.foreground : 0;
  const isolatedOfPores = meta.foreground > 0 ? isolated / meta.foreground : 0;
  const spanningOfTotal = totalVoxels > 0 ? meta.spanning / totalVoxels : 0;
  const isolatedOfTotal = totalVoxels > 0 ? isolated / totalVoxels : 0;
  const rockOfTotal = totalVoxels > 0 ? rock / totalVoxels : 0;
  const voxelsPerSecond = meta.seconds > 0 ? totalVoxels / meta.seconds : null;

  return {
    meta,
    volume,
    sourceLabel,
    warnings,
    stats: {
      totalVoxels,
      isolated,
      rock,
      binIsolated,
      binSpanning,
      porosity,
      spanningOfPores,
      isolatedOfPores,
      spanningOfTotal,
      isolatedOfTotal,
      rockOfTotal,
      voxelsPerSecond,
      percolates: meta.spanning > 0,
    },
    profiles: {
      z: { spanning: profZSpan, isolated: profZIso, sliceArea: Y * X },
      y: { spanning: profYSpan, isolated: profYIso, sliceArea: Z * X },
      x: { spanning: profXSpan, isolated: profXIso, sliceArea: Z * Y },
    },
  };
}

function decodeBase64Bytes(s) {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export async function fetchDatasetFromUrls(resultUrl, volumeUrl, sourceLabel = 'server') {
  const [resJson, resBin] = await Promise.all([
    fetch(resultUrl, { cache: 'no-store' }),
    fetch(volumeUrl, { cache: 'no-store' }),
  ]);

  if (!resJson.ok) {
    throw new Error(`GET ${resultUrl} failed (${resJson.status} ${resJson.statusText}).`);
  }
  if (!resBin.ok) {
    throw new Error(`GET ${volumeUrl} failed (${resBin.status} ${resBin.statusText}).`);
  }

  const [rawResult, arrayBuffer] = await Promise.all([
    resJson.json(),
    resBin.arrayBuffer(),
  ]);

  return buildDataset(rawResult, arrayBuffer, sourceLabel);
}

export async function fetchServerDataset() {
  if (globalThis.porepathData) {
    const { metadata, payload } = globalThis.porepathData;
    const rawResult = JSON.parse(new TextDecoder().decode(decodeBase64Bytes(metadata)));
    return buildDataset(rawResult, decodeBase64Bytes(payload).buffer, 'embedded');
  }
  return fetchDatasetFromUrls('./result.json', './volume.bin', 'server');
}

export async function fetchPresetManifest() {
  if (Array.isArray(globalThis.porepathPresets)) {
    return globalThis.porepathPresets;
  }
  if (window.location.protocol === 'file:') {
    return [];
  }
  try {
    const res = await fetch('./presets.json', { cache: 'no-store' });
    if (!res.ok) return [];
    const data = await res.json();
    return Array.isArray(data?.presets) ? data.presets : [];
  } catch {
    return [];
  }
}

export async function loadPresetDataset(preset) {
  if (preset && (preset.usePrimaryData || preset.id === 'primary') && globalThis.porepathData) {
    const { metadata, payload } = globalThis.porepathData;
    const rawResult = JSON.parse(new TextDecoder().decode(decodeBase64Bytes(metadata)));
    return buildDataset(rawResult, decodeBase64Bytes(payload).buffer, 'embedded');
  }
  if (preset && preset.metadata && preset.payload) {
    const rawResult = JSON.parse(new TextDecoder().decode(decodeBase64Bytes(preset.metadata)));
    return buildDataset(rawResult, decodeBase64Bytes(preset.payload).buffer, 'embedded');
  }
  if (preset && preset.result && preset.volume) {
    return fetchDatasetFromUrls(preset.result, preset.volume, 'preset');
  }
  throw new Error('Preset is missing dataset payload or URLs.');
}

export async function fetchBenchmarks() {
  if (globalThis.porepathBenchmarks) {
    return globalThis.porepathBenchmarks;
  }
  if (window.location.protocol === 'file:') {
    return null;
  }
  try {
    const res = await fetch('./benchmarks.json', { cache: 'no-store' });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export function fmtInt(n) {
  return Number.isFinite(n) ? Math.round(n).toLocaleString() : '—';
}

export function fmtPercent(ratio, digits = 2) {
  return Number.isFinite(ratio) ? `${(ratio * 100).toFixed(digits)}%` : '—';
}

export function fmtSeconds(sec) {
  if (!Number.isFinite(sec)) return '—';
  if (sec < 0.001) return `${(sec * 1e6).toFixed(1)} µs`;
  if (sec < 1) return `${(sec * 1000).toFixed(2)} ms`;
  return `${sec.toFixed(3)} s`;
}

export function fmtThroughput(vps) {
  if (!Number.isFinite(vps) || vps <= 0) return '—';
  if (vps >= 1e6) return `${(vps / 1e6).toFixed(2)} Mvox/s`;
  if (vps >= 1e3) return `${(vps / 1e3).toFixed(1)} kvox/s`;
  return `${vps.toFixed(0)} vox/s`;
}

export function fmtBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${Math.round(bytes).toLocaleString()} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}
