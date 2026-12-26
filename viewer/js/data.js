/**
 * Porepath data loader, binary parser, and real statistics engine.
 * Contract:
 *   GET /result.json -> { shape:[z,y,x], foreground, spanning, seconds, workers, method, name }
 *   GET /volume.bin  -> raw Uint8Array in C-order [z][y][x]: 0=rock, 1=isolated, 2=spanning
 */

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
    retainedBytes: raw.retained_run_bytes,
    corrected: raw.corrected_voxels,
    shape: [shape[0], shape[1], shape[2]],
    foreground: Math.round(foreground),
    spanning: Math.round(spanning),
    seconds: Number(seconds),
    workers: Math.round(workers),
    method: typeof method === 'string' && method.trim() ? method.trim() : 'unknown',
    name: typeof name === 'string' && name.trim() ? name.trim() : 'unnamed',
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

export async function fetchServerDataset() {
  if (globalThis.porepathData) {
    const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
    const {metadata, payload} = globalThis.porepathData;
    return buildDataset(JSON.parse(new TextDecoder().decode(bytes(metadata))), bytes(payload).buffer, 'embedded');
  }
  const [resJson, resBin] = await Promise.all([
    fetch('/result.json', { cache: 'no-store' }),
    fetch('/volume.bin', { cache: 'no-store' }),
  ]);

  if (!resJson.ok) {
    throw new Error(`GET /result.json failed (${resJson.status} ${resJson.statusText}).`);
  }
  if (!resBin.ok) {
    throw new Error(`GET /volume.bin failed (${resBin.status} ${resBin.statusText}).`);
  }

  const [rawResult, arrayBuffer] = await Promise.all([
    resJson.json(),
    resBin.arrayBuffer(),
  ]);

  return buildDataset(rawResult, arrayBuffer, 'server');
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
