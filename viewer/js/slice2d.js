/**
 * 2D Orthogonal Slice Canvas & Per-Slice Pore Profile Renderer.
 * Renders exact full-resolution voxel classes from volume.bin (0=rock, 1=isolated, 2=spanning)
 * with undistorted dynamic aspect ratio, hover coordinate readout, pore-filter-synced
 * sparkline with dashed parallel slab boundaries, and click/drag-to-scrub navigation.
 */

import { WORKER_PALETTE } from './mesh.js';

const CLASS_NAMES = ['Rock (0)', 'Non-spanning pore (1)', 'Spanning Pore (2)'];

const SLAB_TICK_COLORS = WORKER_PALETTE.map(
  ([r, g, b]) => `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, 0.72)`
);

export class SliceViewer2D {
  constructor(sliceCanvas, profileCanvas, hoverEl, onScrub = null) {
    this.sliceCanvas = sliceCanvas;
    this.sliceCtx = sliceCanvas.getContext('2d');
    this.profileCanvas = profileCanvas;
    this.profileCtx = profileCanvas.getContext('2d');
    this.hoverEl = hoverEl;
    this.onScrub = onScrub;

    this.dataset = null;
    this.axis = 'z';
    this.index = 0;
    this.filter = 'both'; // 'both' | 'spanning' | 'isolated'
    this.sliceW = 1;
    this.sliceH = 1;

    this._bindHover();
    this._bindProfileScrub();
  }

  setDataset(dataset) {
    this.dataset = dataset;
    this.index = Math.floor(this.getAxisLength() / 2);
    this.render();
  }

  clear() {
    this.dataset = null;
    this.sliceCtx.fillStyle = '#0b1220';
    this.sliceCtx.fillRect(0, 0, this.sliceCanvas.width, this.sliceCanvas.height);
    this.profileCtx.clearRect(0, 0, this.profileCanvas.width, this.profileCanvas.height);
    if (this.hoverEl) this.hoverEl.textContent = 'Hover slice to inspect voxel';
  }

  setAxis(axis) {
    this.axis = axis;
    const maxIdx = Math.max(0, this.getAxisLength() - 1);
    this.index = Math.min(this.index, maxIdx);
    this.render();
  }

  setIndex(index) {
    const maxIdx = Math.max(0, this.getAxisLength() - 1);
    this.index = Math.max(0, Math.min(maxIdx, index));
    this.render();
  }

  setFilter(filter) {
    this.filter = filter;
    this.render();
  }

  getAxisLength() {
    if (!this.dataset) return 0;
    const [Z, Y, X] = this.dataset.meta.shape;
    if (this.axis === 'z') return Z;
    if (this.axis === 'y') return Y;
    return X;
  }

  getCurrentSliceCounts() {
    if (!this.dataset) return { spanning: 0, isolated: 0, area: 0 };
    const prof = this.dataset.profiles[this.axis];
    return {
      spanning: prof.spanning[this.index] || 0,
      isolated: prof.isolated[this.index] || 0,
      area: prof.sliceArea,
    };
  }

  render() {
    if (!this.dataset) {
      this.clear();
      return;
    }
    this._renderSlice();
    this._renderProfile();
  }

  _renderSlice() {
    const { volume, meta } = this.dataset;
    const [Z, Y, X] = meta.shape;
    const strideZ = Y * X;

    let w = X;
    let h = Y;
    if (this.axis === 'y') { w = X; h = Z; }
    else if (this.axis === 'x') { w = Y; h = Z; }

    this.sliceW = w;
    this.sliceH = h;
    if (this.sliceCanvas.width !== w || this.sliceCanvas.height !== h) {
      this.sliceCanvas.width = w;
      this.sliceCanvas.height = h;
    }

    // Preserve exact physical aspect ratio for non-cubic volumes (e.g. Berea128 724×128)
    const maxBoxW = 264;
    const maxBoxH = 216;
    const fitScale = Math.min(maxBoxW / w, maxBoxH / h);
    const displayW = Math.max(36, Math.round(w * fitScale));
    this.sliceCanvas.style.aspectRatio = `${w} / ${h}`;
    this.sliceCanvas.style.width = `${displayW}px`;
    this.sliceCanvas.style.height = 'auto';

    const img = this.sliceCtx.createImageData(w, h);
    const data = img.data;
    const showSpan = this.filter === 'both' || this.filter === 'spanning';
    const showIso = this.filter === 'both' || this.filter === 'isolated';

    let ptr = 0;
    for (let row = h - 1; row >= 0; row--) {
      for (let col = 0; col < w; col++) {
        let v = 0;
        if (this.axis === 'z') v = volume[this.index * strideZ + row * X + col];
        else if (this.axis === 'y') v = volume[row * strideZ + this.index * X + col];
        else v = volume[row * strideZ + col * X + this.index];

        if (v === 2 && showSpan) {
          data[ptr++] = 45;  data[ptr++] = 212; data[ptr++] = 191; data[ptr++] = 255;
        } else if (v === 1 && showIso) {
          data[ptr++] = 245; data[ptr++] = 158; data[ptr++] = 11;  data[ptr++] = 255;
        } else if (v === 2 || v === 1) {
          data[ptr++] = 24;  data[ptr++] = 38;  data[ptr++] = 58;  data[ptr++] = 255;
        } else {
          data[ptr++] = 11;  data[ptr++] = 18;  data[ptr++] = 32;  data[ptr++] = 255;
        }
      }
    }
    this.sliceCtx.putImageData(img, 0, 0);
  }

  _renderProfile() {
    const ctx = this.profileCtx;
    const canvas = this.profileCanvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 300;
    const cssH = canvas.clientHeight || 54;
    const w = Math.max(1, Math.floor(cssW * dpr));
    const h = Math.max(1, Math.floor(cssH * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);
    const prof = this.dataset.profiles[this.axis];
    const len = prof.spanning.length;
    if (len === 0) return;

    const showSpan = this.filter === 'both' || this.filter === 'spanning';
    const showIso = this.filter === 'both' || this.filter === 'isolated';

    let maxVisible = 1;
    for (let i = 0; i < len; i++) {
      const val = (showSpan ? prof.spanning[i] : 0) + (showIso ? prof.isolated[i] : 0);
      if (val > maxVisible) maxVisible = val;
    }

    const padX = 4 * dpr;
    const padY = 5 * dpr;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const stepX = len > 1 ? plotW / (len - 1) : plotW;

    // 1. Isolated pore layer (stacked on top of spanning when 'both', or standalone when 'isolated')
    if (showIso) {
      ctx.beginPath();
      ctx.moveTo(padX, padY + plotH);
      for (let i = 0; i < len; i++) {
        const x = padX + i * stepX;
        const val = ((showSpan ? prof.spanning[i] : 0) + prof.isolated[i]) / maxVisible;
        ctx.lineTo(x, padY + plotH * (1 - val));
      }
      ctx.lineTo(padX + (len - 1) * stepX, padY + plotH);
      ctx.closePath();
      ctx.fillStyle = showSpan ? 'rgba(245, 158, 11, 0.28)' : 'rgba(245, 158, 11, 0.36)';
      ctx.fill();

      if (!showSpan) {
        ctx.beginPath();
        for (let i = 0; i < len; i++) {
          const x = padX + i * stepX;
          const y = padY + plotH * (1 - prof.isolated[i] / maxVisible);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 1.4 * dpr;
        ctx.stroke();
      }
    }

    // 2. Spanning pore layer
    if (showSpan) {
      ctx.beginPath();
      ctx.moveTo(padX, padY + plotH);
      for (let i = 0; i < len; i++) {
        const x = padX + i * stepX;
        const sp = prof.spanning[i] / maxVisible;
        ctx.lineTo(x, padY + plotH * (1 - sp));
      }
      ctx.lineTo(padX + (len - 1) * stepX, padY + plotH);
      ctx.closePath();
      ctx.fillStyle = 'rgba(45, 212, 191, 0.42)';
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < len; i++) {
        const x = padX + i * stepX;
        const y = padY + plotH * (1 - prof.spanning[i] / maxVisible);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = '#2dd4bf';
      ctx.lineWidth = 1.4 * dpr;
      ctx.stroke();
    }

    // 3. Dashed parallel Z-slab boundary ticks along Z axis
    const { depth, slabs, workers } = this.dataset.meta;
    if (this.axis === 'z' && depth > 0 && slabs > 1) {
      const workerCount = Math.max(1, workers || 1);
      ctx.save();
      ctx.setLineDash([3 * dpr, 3 * dpr]);
      ctx.lineWidth = 1.1 * dpr;
      for (let k = 1; k < slabs; k++) {
        const zBoundary = k * depth;
        if (zBoundary >= len) break;
        const bx = padX + zBoundary * stepX;
        ctx.beginPath();
        ctx.moveTo(bx, 2 * dpr);
        ctx.lineTo(bx, h - 2 * dpr);
        ctx.strokeStyle = SLAB_TICK_COLORS[(k % workerCount) % SLAB_TICK_COLORS.length];
        ctx.stroke();
      }
      ctx.restore();
    }

    // 4. Active slice cursor line
    const cx = padX + this.index * stepX;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.strokeStyle = 'rgba(230, 237, 247, 0.88)';
    ctx.lineWidth = 1.3 * dpr;
    ctx.stroke();
  }

  _bindHover() {
    this.sliceCanvas.addEventListener('pointermove', (e) => {
      if (!this.dataset || !this.hoverEl) return;
      const rect = this.sliceCanvas.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
      const ny = (e.clientY - rect.top) / Math.max(1, rect.height);
      const col = Math.max(0, Math.min(this.sliceW - 1, Math.floor(nx * this.sliceW)));
      const row = Math.max(0, Math.min(this.sliceH - 1, this.sliceH - 1 - Math.floor(ny * this.sliceH)));

      const [Z, Y, X] = this.dataset.meta.shape;
      let x = 0, y = 0, z = 0;
      if (this.axis === 'z') { x = col; y = row; z = this.index; }
      else if (this.axis === 'y') { x = col; y = this.index; z = row; }
      else { x = this.index; y = col; z = row; }

      const v = this.dataset.volume[z * Y * X + y * X + x];
      const label = CLASS_NAMES[v] || `Value (${v})`;
      this.hoverEl.textContent = `(x=${x}, y=${y}, z=${z}) → ${label}`;
    });

    this.sliceCanvas.addEventListener('pointerleave', () => {
      if (this.hoverEl) this.hoverEl.textContent = 'Hover slice to inspect voxel';
    });
  }

  _bindProfileScrub() {
    let scrubbing = false;
    const scrubAt = (clientX) => {
      if (!this.dataset) return;
      const len = this.getAxisLength();
      if (len <= 1) return;
      const rect = this.profileCanvas.getBoundingClientRect();
      const pad = 4;
      const plotW = Math.max(1, rect.width - pad * 2);
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left - pad) / plotW));
      const idx = Math.round(ratio * (len - 1));
      if (idx !== this.index) {
        this.setIndex(idx);
        if (this.onScrub) this.onScrub(idx);
      }
    };

    this.profileCanvas.addEventListener('pointerdown', (e) => {
      if (!this.dataset) return;
      this.profileCanvas.setPointerCapture(e.pointerId);
      scrubbing = true;
      scrubAt(e.clientX);
    });

    this.profileCanvas.addEventListener('pointermove', (e) => {
      if (!scrubbing) return;
      scrubAt(e.clientX);
    });

    const endScrub = () => { scrubbing = false; };
    this.profileCanvas.addEventListener('pointerup', endScrub);
    this.profileCanvas.addEventListener('pointercancel', endScrub);
  }
}
