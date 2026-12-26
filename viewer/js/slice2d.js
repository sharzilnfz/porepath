/**
 * 2D Orthogonal Slice Canvas & Per-Slice Pore Profile Renderer.
 * Renders exact voxel classes from volume.bin (0=rock, 1=isolated, 2=spanning)
 * with hover coordinate readout and an axis porosity/percolation profile chart.
 */

const CLASS_NAMES = ['Rock (0)', 'Non-spanning pore (1)', 'Spanning Pore (2)'];

export class SliceViewer2D {
  constructor(sliceCanvas, profileCanvas, hoverEl) {
    this.sliceCanvas = sliceCanvas;
    this.sliceCtx = sliceCanvas.getContext('2d');
    this.profileCanvas = profileCanvas;
    this.profileCtx = profileCanvas.getContext('2d');
    this.hoverEl = hoverEl;

    this.dataset = null;
    this.axis = 'z';
    this.index = 0;
    this.filter = 'both'; // 'both' | 'spanning' | 'isolated'
    this.sliceW = 1;
    this.sliceH = 1;

    this._bindHover();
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

    const img = this.sliceCtx.createImageData(w, h);
    const data = img.data;
    const showSpan = this.filter === 'both' || this.filter === 'spanning';
    const showIso = this.filter === 'both' || this.filter === 'isolated';

    let ptr = 0;
    // Render row 0 at bottom (mathematical Y/Z up) by flipping row index on canvas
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
          // Dimmed ghost when filtered out so structure remains legible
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
    const cssH = canvas.clientHeight || 58;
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

    let maxTotal = 1;
    for (let i = 0; i < len; i++) {
      const tot = prof.spanning[i] + prof.isolated[i];
      if (tot > maxTotal) maxTotal = tot;
    }

    const padX = 4 * dpr;
    const padY = 5 * dpr;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;
    const stepX = len > 1 ? plotW / (len - 1) : plotW;

    // Stacked area: isolated (amber) on top of spanning (teal)
    // 1. Total pore area (amber)
    ctx.beginPath();
    ctx.moveTo(padX, padY + plotH);
    for (let i = 0; i < len; i++) {
      const x = padX + i * stepX;
      const tot = (prof.spanning[i] + prof.isolated[i]) / maxTotal;
      ctx.lineTo(x, padY + plotH * (1 - tot));
    }
    ctx.lineTo(padX + (len - 1) * stepX, padY + plotH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(245, 158, 11, 0.28)';
    ctx.fill();

    // 2. Spanning pore area (teal)
    ctx.beginPath();
    ctx.moveTo(padX, padY + plotH);
    for (let i = 0; i < len; i++) {
      const x = padX + i * stepX;
      const sp = prof.spanning[i] / maxTotal;
      ctx.lineTo(x, padY + plotH * (1 - sp));
    }
    ctx.lineTo(padX + (len - 1) * stepX, padY + plotH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(45, 212, 191, 0.42)';
    ctx.fill();

    // Spanning top stroke
    ctx.beginPath();
    for (let i = 0; i < len; i++) {
      const x = padX + i * stepX;
      const sp = prof.spanning[i] / maxTotal;
      const y = padY + plotH * (1 - sp);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#2dd4bf';
    ctx.lineWidth = 1.4 * dpr;
    ctx.stroke();

    // Active slice cursor line
    const cx = padX + this.index * stepX;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, h);
    ctx.strokeStyle = 'rgba(230, 237, 247, 0.85)';
    ctx.lineWidth = 1.2 * dpr;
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
}
