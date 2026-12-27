/**
 * Benchmarks & Scaling modal controller and zero-dependency SVG chart renderers.
 * Keeps every method series isolated (never averages across different engines).
 */

import { fetchBenchmarks, fmtBytes } from './data.js';

export const METHOD_COLORS = {
  'blood-native': '#14b8a6',
  adaptive: '#06b6d4',
  recompute: '#60a5fa',
  selective: '#2dd4bf',
  'packed-all': '#38bdf8',
  compressed: '#a78bfa',
  'all-runs': '#64748b',
  reference: '#f59e0b',
  metal: '#34d399',
  hybrid: '#fb7185',
};

export const METHOD_LABELS = {
  'blood-native': 'Blood Native',
  adaptive: 'Adaptive (Blood)',
  recompute: 'Recompute (Blood)',
  selective: 'Selective (Py)',
  'packed-all': 'Packed-all',
  compressed: 'Dense LZ4',
  'all-runs': 'Raw runs',
  reference: 'Reference (cc3d)',
  metal: 'Metal GPU',
  hybrid: 'Hybrid CPU+GPU',
};

export function escHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

export function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function collectWeakSeries(benchmarks, weakKeys, methodName) {
  const raw = [];
  for (const k of weakKeys) {
    const rows = (benchmarks.datasets[k]?.rows || []).filter(
      (r) => r.method === methodName && Number.isFinite(r.seconds)
    );
    if (!rows.length) continue;
    const w = rows[0].workers || Number(k.slice(4));
    raw.push({ w, med: median(rows.map((r) => r.seconds * 1000)) });
  }
  if (!raw.length) return [];
  const t1 = raw[0].med;
  return raw.map((p) => ({
    ...p,
    eff: t1 > 0 && p.med > 0 ? t1 / p.med : 1,
  }));
}

function collectStrongSeries(rows, methodName) {
  const byW = new Map();
  for (const r of rows) {
    if (r.method !== methodName || !Number.isFinite(r.seconds)) continue;
    if (!byW.has(r.workers)) byW.set(r.workers, []);
    byW.get(r.workers).push(r.seconds * 1000);
  }
  const workers = Array.from(byW.keys()).sort((a, b) => a - b);
  if (!workers.length) return [];
  const t1 = byW.has(1) ? median(byW.get(1)) : median(byW.get(workers[0]));
  return workers.map((w) => {
    const med = median(byW.get(w));
    const speedup = t1 > 0 && med > 0 ? t1 / med : 1;
    return { w, med, speedup, eff: speedup / w };
  });
}

export function renderStorageSvg(host, benchmarks, scaleMode) {
  const vols = ['font', 'berea', 'fragmented'].filter((k) => benchmarks.datasets?.[k]);
  if (!vols.length) {
    host.innerHTML = '<p class="bench-note">No retained-storage CSV rows bundled.</p>';
    return;
  }

  const compact = host.clientWidth < 440;
  const volNames = compact ? {
    font: 'Fontainebleau',
    berea: 'Berea crop',
    fragmented: 'Fragmented',
  } : {
    font: 'Fontainebleau (300×288²)',
    berea: 'Berea crop (128×724²)',
    fragmented: 'Fragmented (96³)',
  };
  const candidateMethods = ['adaptive', 'blood-native', 'selective', 'packed-all', 'compressed'];
  const presentMethods = candidateMethods.filter((m) =>
    vols.some((vk) =>
      benchmarks.datasets[vk].rows.some(
        (r) => r.method === m && Number.isFinite(r.retained_run_bytes)
      )
    )
  );
  if (!presentMethods.length) {
    host.innerHTML = '<p class="bench-note">No retained-storage metrics in CSV rows.</p>';
    return;
  }

  const groups = vols.map((vk) => {
    const rows = benchmarks.datasets[vk].rows;
    const byM = {};
    for (const m of presentMethods) {
      const vals = rows
        .filter((r) => r.method === m && Number.isFinite(r.retained_run_bytes))
        .map((r) => r.retained_run_bytes);
      if (vals.length) byM[m] = median(vals);
    }
    let badgeText = null;
    let badgeColor = '#2dd4bf';
    if (byM.adaptive === 0) {
      badgeText = '0 B adaptive';
      badgeColor = '#06b6d4';
    } else if (byM.compressed) {
      const refBytes = byM['blood-native'] ?? byM.selective ?? byM.adaptive;
      if (refBytes > 0) {
        const ratio = byM.compressed / refBytes;
        badgeText = `${ratio.toFixed(ratio >= 10 ? 1 : 2)}× vs LZ4`;
        badgeColor = ratio >= 10 ? '#2dd4bf' : '#f59e0b';
      }
    }
    return { key: vk, name: volNames[vk] || vk, byM, badgeText, badgeColor };
  });

  const posVals = groups
    .flatMap((g) => Object.values(g.byM))
    .filter((v) => Number.isFinite(v) && v > 0);
  const maxVal = Math.max(...posVals, 1);
  const minVal = Math.max(1024, Math.min(...posVals, 1024) * 0.5);

  const W = compact ? 332 : 520;
  const barStep = 15;
  const groupH = presentMethods.length * barStep + 14;
  const padL = compact ? 90 : 148;
  const padR = compact ? 66 : 96;
  const padT = 26;
  const H = padT + groups.length * groupH + 8;
  const plotW = W - padL - padR;

  const mapX = (v) => {
    if (!Number.isFinite(v) || v <= 0) return 0;
    if (scaleMode === 'log') {
      const lo = Math.log10(minVal);
      const hi = Math.log10(maxVal * 1.15);
      return Math.max(4, ((Math.log10(Math.max(v, minVal)) - lo) / Math.max(0.1, hi - lo)) * plotW);
    }
    return Math.max(4, (v / (maxVal * 1.08)) * plotW);
  };

  const shortLegend = {
    adaptive: 'Adaptive',
    'blood-native': 'Blood',
    selective: 'Selective',
    'packed-all': 'Packed',
    compressed: 'LZ4',
  };

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Retained label storage comparison">`;
  let lx = compact ? 3 : padL;
  for (const m of presentMethods) {
    const lbl = shortLegend[m] || m;
    svg += `<rect x="${lx}" y="5" width="9" height="9" rx="2" fill="${METHOD_COLORS[m]}"/>`;
    svg += `<text x="${lx + 12}" y="13" fill="#bed3e0" font-size="10.2" font-family="var(--font-sans)">${escHtml(lbl)}</text>`;
    lx += lbl.length * 6.2 + 24;
  }

  groups.forEach((g, gi) => {
    const gy = padT + gi * groupH + 4;
    const midY = gy + (presentMethods.length * barStep) / 2;
    svg += `<text x="${padL - 8}" y="${(midY - 3).toFixed(1)}" text-anchor="end" fill="#e6edf7" font-size="10.2" font-weight="600" font-family="var(--font-sans)">${escHtml(g.name)}</text>`;
    if (g.badgeText) {
      svg += `<text x="${padL - 8}" y="${(midY + 11).toFixed(1)}" text-anchor="end" fill="${g.badgeColor}" font-size="10.2" font-weight="600" font-family="var(--font-mono)">${escHtml(g.badgeText)}</text>`;
    }

    presentMethods.forEach((m, mi) => {
      const val = g.byM[m];
      if (!Number.isFinite(val)) return;
      const by = gy + mi * barStep;
      const col = METHOD_COLORS[m] || '#94a3b8';

      if (val === 0) {
        svg += `<rect x="${padL}" y="${by}" width="5" height="9.5" rx="2" fill="${col}" fill-opacity="0.95"/>`;
        svg += `<text x="${padL + 10}" y="${by + 8}" fill="#22d3ee" font-size="9.2" font-weight="700" font-family="var(--font-mono)">0 B (recompute fallback)</text>`;
      } else {
        const bw = mapX(val);
        const hi = m === 'blood-native' || m === 'adaptive';
        svg += `<rect x="${padL}" y="${by}" width="${bw.toFixed(1)}" height="9.5" rx="2" fill="${col}" fill-opacity="${hi ? '0.92' : '0.68'}"/>`;
        svg += `<text x="${(padL + bw + 5).toFixed(1)}" y="${by + 8}" fill="#cbd5e1" font-size="10" font-family="var(--font-mono)">${escHtml(fmtBytes(val))}</text>`;
      }
    });
  });

  svg += '</svg>';
  host.innerHTML = svg;
}

export function renderPerfSvg(host, caveatEl, benchmarks, datasetKey, metric) {
  const ds = benchmarks.datasets?.[datasetKey];
  if (!ds || !ds.rows.length) {
    host.innerHTML = '<p class="bench-note">No benchmark rows for this dataset.</p>';
    return;
  }

  caveatEl.hidden = metric !== 'rss';

  const map = new Map();
  for (const r of ds.rows) {
    const val = metric === 'rss' ? r.peak_rss_mb : r.seconds * 1000;
    if (!Number.isFinite(val)) continue;
    const key = `${r.method}|${r.workers}`;
    if (!map.has(key)) map.set(key, { method: r.method, workers: r.workers, vals: [] });
    map.get(key).vals.push(val);
  }

  let entries = Array.from(map.values())
    .map((e) => ({
      ...e,
      med: median(e.vals),
      min: Math.min(...e.vals),
      max: Math.max(...e.vals),
      label:
        e.method === 'metal'
          ? 'metal (GPU)'
          : e.method === 'reference'
            ? 'reference (1w)'
            : `${e.method} (${e.workers}w)`,
    }))
    .sort((a, b) => a.med - b.med);

  if (entries.length > 12) {
    const seen = new Set();
    entries = entries.filter((e) => {
      if (seen.has(e.method)) return false;
      seen.add(e.method);
      return true;
    });
  }

  const maxVal = Math.max(...entries.map((e) => e.max), 1);
  const W = host.clientWidth < 440 ? 332 : 520;
  const rowH = Math.max(17, Math.min(24, Math.floor(206 / Math.max(1, entries.length))));
  const padL = 115;
  const padR = 65;
  const padT = 10;
  const H = Math.max(170, padT + entries.length * rowH + 14);
  const plotW = W - padL - padR;

  let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Runtime and Peak RSS comparison">`;

  entries.forEach((e, i) => {
    const y = padT + i * rowH;
    const bw = Math.max(3, (e.med / (maxVal * 1.08)) * plotW);
    const xMin = padL + (e.min / (maxVal * 1.08)) * plotW;
    const xMax = padL + (e.max / (maxVal * 1.08)) * plotW;
    const cy = y + rowH * 0.48;
    const col = METHOD_COLORS[e.method] || '#94a3b8';

    svg += `<text x="${padL - 7}" y="${cy + 3.5}" text-anchor="end" fill="#cbd5e1" font-size="10.5" font-family="var(--font-mono)">${escHtml(e.label)}</text>`;
    svg += `<rect x="${padL}" y="${y + 2}" width="${bw.toFixed(1)}" height="${rowH - 6}" rx="2.5" fill="${col}" fill-opacity="0.8"/>`;
    svg += `<line x1="${xMin.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${xMax.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="#e6edf7" stroke-width="1.4" stroke-opacity="0.9"/>`;
    svg += `<line x1="${xMin.toFixed(1)}" y1="${(cy - 3).toFixed(1)}" x2="${xMin.toFixed(1)}" y2="${(cy + 3).toFixed(1)}" stroke="#e6edf7" stroke-width="1.2"/>`;
    svg += `<line x1="${xMax.toFixed(1)}" y1="${(cy - 3).toFixed(1)}" x2="${xMax.toFixed(1)}" y2="${(cy + 3).toFixed(1)}" stroke="#e6edf7" stroke-width="1.2"/>`;

    const unit = metric === 'rss' ? 'MiB' : 'ms';
    const textVal = `${e.med.toFixed(e.med < 10 ? 1 : 0)} ${unit}`;
    const tx = Math.max(padL + bw, xMax) + 6;
    svg += `<text x="${tx.toFixed(1)}" y="${cy + 3.5}" fill="#e6edf7" font-size="10.2" font-family="var(--font-mono)">${escHtml(textVal)}</text>`;
  });

  svg += '</svg>';
  host.innerHTML = svg;
}

export function renderScalingSvg(host, benchmarks) {
  const datasets = benchmarks.datasets || {};
  const strongRows = datasets.font_cores?.rows || datasets.font?.rows || [];
  const bloodStrong = collectStrongSeries(strongRows, 'blood-native');
  const selStrong = collectStrongSeries(strongRows, 'selective');
  const primaryStrong = bloodStrong.length ? bloodStrong : selStrong;
  const secondaryStrong = bloodStrong.length && selStrong.length ? selStrong : [];
  const primaryStrongLabel = bloodStrong.length ? 'blood-native' : 'selective';

  const weakKeys = Object.keys(datasets)
    .filter((k) => /^weak\d+$/.test(k))
    .sort((a, b) => Number(a.slice(4)) - Number(b.slice(4)));
  const bloodWeak = collectWeakSeries(benchmarks, weakKeys, 'blood-native');
  const selWeak = collectWeakSeries(benchmarks, weakKeys, 'selective');
  const primaryWeak = bloodWeak.length ? bloodWeak : selWeak;
  const secondaryWeak = bloodWeak.length && selWeak.length ? selWeak : [];
  const primaryWeakLabel = bloodWeak.length ? 'blood-native' : 'selective';

  const stacked = host.clientWidth < 440;
  const W = stacked ? 266 : 520;
  const H = 222;
  let svg = `<svg viewBox="0 0 ${W} ${stacked ? H * 2 : H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Strong and weak parallel scaling">`;

  // --- Left subplot: Strong Scaling (Speedup vs Workers) ---
  const lX = 36, lY = 30, lW = 204, lH = 158;
  const allStrongW = [...primaryStrong, ...secondaryStrong].map((p) => p.w);
  const maxW = Math.max(...allStrongW, 4);
  const maxSp = Math.max(...primaryStrong.map((p) => p.speedup), ...secondaryStrong.map((p) => p.speedup), 2);
  const maxY = Math.min(maxW, Math.max(4, Math.ceil(maxSp + 1)));
  const sx = (w) => lX + ((w - 1) / Math.max(1, maxW - 1)) * lW;
  const sy = (sp) => lY + lH - (Math.min(sp, maxY) / maxY) * lH;

  svg += `<text x="${lX}" y="14" fill="#e6edf7" font-size="10.2" font-weight="600" font-family="var(--font-sans)">Strong Scaling (${escHtml(primaryStrongLabel)})</text>`;
  svg += `<rect x="${lX}" y="19" width="8" height="7" rx="1.5" fill="#14b8a6"/>`;
  svg += `<text x="${lX + 11}" y="25.5" fill="#bed3e0" font-size="8.5" font-family="var(--font-mono)">${escHtml(primaryStrongLabel)}</text>`;
  if (secondaryStrong.length) {
    svg += `<rect x="${lX + 92}" y="19" width="8" height="7" rx="1.5" fill="#38bdf8" fill-opacity="0.78"/>`;
    svg += `<text x="${lX + 103}" y="25.5" fill="#bed3e0" font-size="8.5" font-family="var(--font-mono)">selective</text>`;
  }
  for (let g = 1; g <= maxY; g++) {
    const gy = sy(g);
    svg += `<line x1="${lX}" y1="${gy.toFixed(1)}" x2="${lX + lW}" y2="${gy.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-width="1"/>`;
    svg += `<text x="${lX - 6}" y="${(gy + 3).toFixed(1)}" text-anchor="end" fill="#b6ccd9" font-size="10" font-family="var(--font-mono)">${g}×</text>`;
  }
  svg += `<line x1="${lX}" y1="${lY + lH}" x2="${lX + lW}" y2="${lY + lH}" stroke="rgba(148,163,184,0.3)"/>`;
  svg += `<line x1="${lX}" y1="${lY}" x2="${lX}" y2="${lY + lH}" stroke="rgba(148,163,184,0.3)"/>`;

  // M1 4 P-core boundary marker when 1..8 core sweep is bundled
  if (maxW > 4) {
    const x4 = sx(4);
    svg += `<line x1="${x4.toFixed(1)}" y1="${lY}" x2="${x4.toFixed(1)}" y2="${lY + lH}" stroke="#f59e0b" stroke-dasharray="3 3" stroke-width="1.1" stroke-opacity="0.7"/>`;
    svg += `<text x="${(x4 + 5).toFixed(1)}" y="${lY + 11}" fill="#fbbf24" font-size="8.5" font-family="var(--font-mono)">M1 4 P-cores</text>`;
  }

  // Ideal linear line clipped to plot Y ceiling
  const idealEndW = Math.min(maxW, maxY);
  svg += `<line x1="${sx(1).toFixed(1)}" y1="${sy(1).toFixed(1)}" x2="${sx(idealEndW).toFixed(1)}" y2="${sy(idealEndW).toFixed(1)}" stroke="#64748b" stroke-dasharray="4 3" stroke-width="1.1"/>`;
  svg += `<text x="${(sx(idealEndW) - 8).toFixed(1)}" y="${(sy(idealEndW) + 11).toFixed(1)}" text-anchor="end" fill="#b6ccd9" font-size="8.5" font-family="var(--font-mono)">Ideal</text>`;

  // Secondary strong curve (selective) when both blood-native and selective exist
  if (secondaryStrong.length) {
    const sLine = secondaryStrong.map((p) => `${sx(p.w).toFixed(1)},${sy(p.speedup).toFixed(1)}`).join(' ');
    svg += `<polyline points="${sLine}" fill="none" stroke="#38bdf8" stroke-dasharray="3 2" stroke-width="1.4" stroke-opacity="0.72"/>`;
    for (const p of secondaryStrong) {
      svg += `<circle cx="${sx(p.w).toFixed(1)}" cy="${sy(p.speedup).toFixed(1)}" r="2.6" fill="#38bdf8" fill-opacity="0.8"/>`;
    }
  }

  // Primary strong scaling curve (blood-native)
  if (primaryStrong.length) {
    const line = primaryStrong.map((p) => `${sx(p.w).toFixed(1)},${sy(p.speedup).toFixed(1)}`).join(' ');
    svg += `<polyline points="${line}" fill="none" stroke="#14b8a6" stroke-width="2.2"/>`;
    for (const p of primaryStrong) {
      const px = sx(p.w);
      const py = sy(p.speedup);
      svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.6" fill="#14b8a6" stroke="#070c14" stroke-width="1.4"/>`;
      svg += `<text x="${px.toFixed(1)}" y="${lY + lH + 14}" text-anchor="middle" fill="#bed3e0" font-size="10" font-family="var(--font-mono)">${p.w}w</text>`;
    }
    // Annotate key points without overlap: 4w and maxW (or all if <= 3 points)
    const labelPts = primaryStrong.length <= 3
      ? primaryStrong
      : primaryStrong.filter((p) => p.w === 4 || p.w === maxW);
    for (const p of labelPts) {
      const px = sx(p.w);
      const py = sy(p.speedup);
      const isLast = p.w === maxW;
      const anchor = isLast ? 'end' : 'middle';
      const dx = isLast ? -2 : 0;
      const dy = isLast ? 15 : 15;
      svg += `<text x="${(px + dx).toFixed(1)}" y="${(py + dy).toFixed(1)}" text-anchor="${anchor}" fill="#ccfbf1" font-size="8.8" font-family="var(--font-mono)">${p.speedup.toFixed(2)}× (${Math.round(p.med)}ms)</text>`;
    }
  }
  svg += `<text x="${lX + lW / 2}" y="${H - 5}" text-anchor="middle" fill="#b6ccd9" font-size="10" font-family="var(--font-sans)">CPU Workers</text>`;

  // --- Right subplot: Weak Scaling (method-isolated medians) ---
  const rX = stacked ? 36 : 294, rY = 30, rW = 208, rH = 158;
  if (stacked) svg += `<g transform="translate(0 ${H})">`;
  svg += `<text x="${rX}" y="14" fill="#e6edf7" font-size="10.2" font-weight="600" font-family="var(--font-sans)">Weak Scaling (32×724² / w)</text>`;
  svg += `<line x1="${rX}" y1="${rY + rH}" x2="${rX + rW}" y2="${rY + rH}" stroke="rgba(148,163,184,0.3)"/>`;
  svg += `<line x1="${rX}" y1="${rY}" x2="${rX}" y2="${rY + rH}" stroke="rgba(148,163,184,0.3)"/>`;

  // Legend above weak plot
  svg += `<rect x="${rX}" y="19" width="8" height="7" rx="1.5" fill="#14b8a6"/>`;
  svg += `<text x="${rX + 11}" y="25.5" fill="#bed3e0" font-size="8.5" font-family="var(--font-mono)">${escHtml(primaryWeakLabel)}</text>`;
  if (secondaryWeak.length) {
    svg += `<rect x="${rX + 92}" y="19" width="8" height="7" rx="1.5" fill="#38bdf8" fill-opacity="0.72"/>`;
    svg += `<text x="${rX + 103}" y="25.5" fill="#bed3e0" font-size="8.5" font-family="var(--font-mono)">selective</text>`;
  }

  if (primaryWeak.length) {
    const allWeakMs = [
      ...primaryWeak.map((p) => p.med),
      ...secondaryWeak.map((p) => p.med),
    ];
    const maxMs = Math.max(...allWeakMs, 1) * 1.24;
    const t1Primary = primaryWeak[0].med;
    const groupW = rW / primaryWeak.length;
    const hasTwo = secondaryWeak.length > 0;
    const barW = hasTwo ? Math.min(24, groupW * 0.36) : Math.min(42, groupW * 0.56);

    // Ideal constant-time dashed line at primary 1w
    const idealY = rY + rH - (t1Primary / maxMs) * rH;
    svg += `<line x1="${rX}" y1="${idealY.toFixed(1)}" x2="${rX + rW}" y2="${idealY.toFixed(1)}" stroke="#14b8a6" stroke-dasharray="4 3" stroke-width="1.1" stroke-opacity="0.65"/>`;

    const secByW = new Map(secondaryWeak.map((p) => [p.w, p]));

    primaryWeak.forEach((p, idx) => {
      const gcx = rX + groupW * idx + groupW / 2;
      const pCx = hasTwo ? gcx - barW / 2 - 2 : gcx;
      const bh = Math.max(4, (p.med / maxMs) * rH);
      const by = rY + rH - bh;

      svg += `<rect x="${(pCx - barW / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2.5" fill="#14b8a6" fill-opacity="0.88"/>`;
      svg += `<text x="${pCx.toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" fill="#ccfbf1" font-size="8.6" font-weight="600" font-family="var(--font-mono)">${Math.round(p.med)} ms</text>`;
      if (bh >= 18) {
        svg += `<text x="${pCx.toFixed(1)}" y="${(by + 12).toFixed(1)}" text-anchor="middle" fill="#070c14" font-size="8.2" font-weight="700" font-family="var(--font-mono)">${Math.round(p.eff * 100)}%</text>`;
      }

      const sp = secByW.get(p.w);
      if (sp) {
        const sCx = gcx + barW / 2 + 2;
        const sbh = Math.max(4, (sp.med / maxMs) * rH);
        const sby = rY + rH - sbh;
        svg += `<rect x="${(sCx - barW / 2).toFixed(1)}" y="${sby.toFixed(1)}" width="${barW.toFixed(1)}" height="${sbh.toFixed(1)}" rx="2.5" fill="#38bdf8" fill-opacity="0.62"/>`;
        svg += `<text x="${sCx.toFixed(1)}" y="${(sby - 4).toFixed(1)}" text-anchor="middle" fill="#93c5fd" font-size="8.2" font-family="var(--font-mono)">${Math.round(sp.med)} ms</text>`;
      }

      svg += `<text x="${gcx.toFixed(1)}" y="${rY + rH + 14}" text-anchor="middle" fill="#bed3e0" font-size="10" font-family="var(--font-mono)">${p.w}w</text>`;
    });

    svg += `<text x="${rX + 5}" y="${rY + 11}" fill="#5eead4" font-size="8.4" font-family="var(--font-mono)">Ideal: ${Math.round(t1Primary)} ms</text>`;
  }
  svg += `<text x="${rX + rW / 2}" y="${H - 5}" text-anchor="middle" fill="#b6ccd9" font-size="10" font-family="var(--font-sans)">Scaled slabs and workers</text>`;
  if (stacked) svg += '</g>';

  svg += '</svg>';
  host.innerHTML = svg;
}

export function renderExactnessPanel(badgeEl, bodyEl, benchmarks) {
  const datasets = benchmarks.datasets || {};
  let totalRows = 0;
  let verifiedRows = 0;
  const rowsHtml = [];

  const order = ['font', 'font_cores', 'berea', 'fragmented', 'weak1', 'weak2', 'weak4'];
  const keys = [
    ...order.filter((k) => datasets[k]),
    ...Object.keys(datasets).filter((k) => !order.includes(k)),
  ];

  for (const k of keys) {
    const ds = datasets[k];
    const n = ds.rows.length;
    const v = ds.rows.filter((r) => r.verified).length;
    totalRows += n;
    verifiedRows += v;
    const sha = ds.rows[0]?.sha256 ? `${ds.rows[0].sha256.slice(0, 12)}…` : '—';
    const cls = v === n ? 'ok-pill' : 'bad-pill';
    rowsHtml.push(`
      <tr>
        <td>${escHtml(ds.name || k)}</td>
        <td class="mono ${cls}">${v}/${n}</td>
        <td class="mono">${escHtml(sha)}</td>
      </tr>
    `);
  }

  const allOk = totalRows > 0 && verifiedRows === totalRows;
  badgeEl.textContent = allOk
    ? `✓ ${verifiedRows}/${totalRows} SHA-256 matched reference`
    : `${verifiedRows}/${totalRows} SHA-256 verified`;

  const fontRows = datasets.font?.rows || [];
  const primaryFont = fontRows.some((r) => r.method === 'blood-native')
    ? 'blood-native'
    : 'selective';
  const fontPrimaryRows = fontRows.filter((r) => r.method === primaryFont);
  const fontLz4 = fontRows.filter((r) => r.method === 'compressed');
  const compRatio =
    fontPrimaryRows.length && fontLz4.length
      ? `${(
          median(fontLz4.map((r) => r.retained_run_bytes)) /
          median(fontPrimaryRows.map((r) => r.retained_run_bytes))
        ).toFixed(1)}×`
      : '—';

  const strongRows = datasets.font_cores?.rows || fontRows;
  const strongMethod = strongRows.some((r) => r.method === 'blood-native')
    ? 'blood-native'
    : 'selective';
  const strongSeries = collectStrongSeries(strongRows, strongMethod);
  const maxStrong = strongSeries.length ? strongSeries[strongSeries.length - 1] : null;
  const speedup = maxStrong ? `${maxStrong.speedup.toFixed(2)}×` : '—';
  const speedupLbl = maxStrong
    ? `${maxStrong.w}w Speedup (${strongMethod === 'blood-native' ? 'Blood' : 'Sel.'})`
    : 'Parallel Speedup';

  bodyEl.innerHTML = `
    <div class="headline-pills">
      <div class="headline-pill">
        <span class="hp-val mono">${escHtml(compRatio)}</span>
        <span class="hp-lbl">${escHtml(primaryFont)} vs LZ4</span>
      </div>
      <div class="headline-pill">
        <span class="hp-val mono">${escHtml(speedup)}</span>
        <span class="hp-lbl">${escHtml(speedupLbl)}</span>
      </div>
      <div class="headline-pill">
        <span class="hp-val mono">${verifiedRows}/${totalRows}</span>
        <span class="hp-lbl">SHA-256 matches</span>
      </div>
    </div>
    <table class="data-table">
      <thead>
        <tr>
          <th>Benchmark suite</th>
          <th>Verified</th>
          <th>Reference SHA-256</th>
        </tr>
      </thead>
      <tbody>${rowsHtml.join('')}</tbody>
    </table>
  `;
}

export function createBenchmarksController(ui) {
  let benchmarks = null;
  let storageScale = 'log';
  let perfDataset = 'font';
  let perfMetric = 'seconds';

  function render() {
    if (!benchmarks) {
      ui.benchVerifiedBadge.textContent = 'No benchmark CSVs bundled';
      ui.svgStorage.innerHTML =
        '<p class="bench-note">Bundle results/*.csv with make_view.py to populate charts.</p>';
      ui.svgPerf.innerHTML = '';
      ui.svgScaling.innerHTML = '';
      ui.benchExactnessBody.innerHTML = '';
      return;
    }

    const available = ['font', 'berea', 'fragmented'].filter((k) => benchmarks.datasets?.[k]);
    if (!available.includes(perfDataset) && available.length) {
      perfDataset = available[0];
    }
    const shortLabels = { font: 'Fontainebleau', berea: 'Berea', fragmented: 'Fragmented' };
    ui.perfDatasetTabs.innerHTML = '';
    for (const k of available) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'seg-btn' + (k === perfDataset ? ' active' : '');
      b.setAttribute('aria-pressed', String(k === perfDataset));
      b.textContent = shortLabels[k] || k;
      b.addEventListener('click', () => {
        perfDataset = k;
        for (const button of ui.perfDatasetTabs.children) {
          button.classList.toggle('active', button === b);
          button.setAttribute('aria-pressed', String(button === b));
        }
        renderPerfSvg(ui.svgPerf, ui.perfCaveat, benchmarks, perfDataset, perfMetric);
      });
      ui.perfDatasetTabs.appendChild(b);
    }

    renderStorageSvg(ui.svgStorage, benchmarks, storageScale);
    renderPerfSvg(ui.svgPerf, ui.perfCaveat, benchmarks, perfDataset, perfMetric);
    renderScalingSvg(ui.svgScaling, benchmarks);
    renderExactnessPanel(ui.benchVerifiedBadge, ui.benchExactnessBody, benchmarks);
  }

  // Only rebuild when crossing the threshold for stacked charts.
  let compact;
  new ResizeObserver(([entry]) => {
    const width = entry.contentRect.width;
    if (!width || !benchmarks || compact === (width < 440)) return;
    compact = width < 440;
    renderStorageSvg(ui.svgStorage, benchmarks, storageScale);
    renderPerfSvg(ui.svgPerf, ui.perfCaveat, benchmarks, perfDataset, perfMetric);
    renderScalingSvg(ui.svgScaling, benchmarks);
  }).observe(ui.svgStorage);

  async function open() {
    ui.benchmarksModal.showModal();
    if (!benchmarks) {
      benchmarks = await fetchBenchmarks();
    }
    compact = ui.svgStorage.clientWidth < 440;
    render();
  }

  function close() {
    ui.benchmarksModal.close();
  }

  function toggle() {
    if (!ui.benchmarksModal.open) open();
    else close();
  }

  ui.btnBenchmarks.addEventListener('click', open);
  ui.btnCloseBenchmarks.addEventListener('click', close);
  ui.benchmarksModal.addEventListener('click', (e) => {
    if (e.target === ui.benchmarksModal) close();
  });

  document.querySelectorAll('[data-storage-scale]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document
        .querySelectorAll('[data-storage-scale]')
        .forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      storageScale = btn.dataset.storageScale;
      if (benchmarks) renderStorageSvg(ui.svgStorage, benchmarks, storageScale);
    });
  });

  document.querySelectorAll('[data-perf-metric]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document
        .querySelectorAll('[data-perf-metric]')
        .forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      perfMetric = btn.dataset.perfMetric;
      if (benchmarks) renderPerfSvg(ui.svgPerf, ui.perfCaveat, benchmarks, perfDataset, perfMetric);
    });
  });

  return { open, close, toggle, render };
}
