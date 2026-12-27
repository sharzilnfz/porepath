/**
 * Pure WebGL 3D Voxel Surface + Point Cloud renderer for Porepath.
 * Supports WebGL2 and WebGL1 (GLSL ES 1.00), per-vertex voxel ambient occlusion,
 * automatic stride-downsampled 3D preview when full mesh exceeds 384 MiB,
 * lazy point-cloud buffer construction, instant GPU X/Y/Z clipping planes,
 * pore-class filtering synced to the embedded 3D slice, parallel Z-slab seam planes,
 * and orthonormal camera panning across all presets including Top view.
 */

import {
  LINE_FS,
  LINE_VS,
  MAX_MESH_BYTES,
  POINTS_FS,
  POINTS_VS,
  SLICE_FS,
  SLICE_VS,
  SURFACE_FS,
  SURFACE_VS,
  buildBoundingBoxGeometry,
  buildPointCloud,
  buildSlabOverlayGeometry,
  buildSlicePlaneData,
  buildSurfaceMesh,
  countExposedFaces,
  downsampleVolume,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
} from './mesh.js';

// --- Shader Compilation & Location Caching ---
function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`WebGL shader error: ${log}`);
  }
  return shader;
}

function linkProgram(gl, vsSrc, fsSrc, uniformNames, attribNames) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`WebGL link error: ${log}`);
  }
  const uniforms = {};
  for (const name of uniformNames) {
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  const attribs = {};
  for (const name of attribNames) {
    attribs[name] = gl.getAttribLocation(program, name);
  }
  return { program, uniforms, attribs };
}

export class PoreRenderer3D {
  constructor(canvas, onTelemetry) {
    this.canvas = canvas;
    this.onTelemetry = onTelemetry || (() => {});

    const opts = {
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    };
    this.gl = canvas.getContext('webgl2', opts) || canvas.getContext('webgl', opts);
    if (!this.gl) {
      throw new Error('WebGL is not supported in this browser.');
    }

    const gl = this.gl;
    this.isWebGL2 =
      typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
    this.hasUint32 = this.isWebGL2 || Boolean(gl.getExtension('OES_element_index_uint'));

    // Compile programs & cache uniform/attribute locations once
    this.surfaceProg = linkProgram(
      gl,
      SURFACE_VS,
      SURFACE_FS,
      [
        'uViewProj',
        'uShape',
        'uScale',
        'uStride',
        'uShowSpanning',
        'uShowIsolated',
        'uClipMin',
        'uClipMax',
        'uEyePos',
        'uAoStrength',
      ],
      ['aPos', 'aMeta']
    );
    this.pointsProg = linkProgram(
      gl,
      POINTS_VS,
      POINTS_FS,
      [
        'uViewProj',
        'uView',
        'uShape',
        'uScale',
        'uStride',
        'uClipMin',
        'uClipMax',
        'uShowSpanning',
        'uShowIsolated',
        'uPointSize',
        'uPixelRatio',
      ],
      ['aPoint']
    );
    this.lineProg = linkProgram(gl, LINE_VS, LINE_FS, ['uViewProj', 'uAlpha'], ['aPos', 'aColor']);
    this.sliceProg = linkProgram(gl, SLICE_VS, SLICE_FS, ['uViewProj', 'uTex'], ['aPos', 'aUv']);

    // Buffers
    this.surfaceVBO = gl.createBuffer();
    this.surfaceIBO = gl.createBuffer();
    this.pointsVBO = gl.createBuffer();
    this.boxVBO = gl.createBuffer();
    this.slabQuadVBO = gl.createBuffer();
    this.slabLineVBO = gl.createBuffer();
    this.sliceVBO = gl.createBuffer();
    this.sliceBorderVBO = gl.createBuffer();
    this.sliceTex = gl.createTexture();

    // Geometry state
    this.shape = [1, 1, 1];
    this.scale = 1;
    this.stride = 1;
    this.hasData = false;
    this.faceCount = 0;
    this.pointCount = 0;
    this.indexCount = 0;
    this.nonIndexedVertCount = 0;
    this.boxVertCount = 0;
    this.slabQuadVertCount = 0;
    this.slabLineVertCount = 0;

    // Lazy point cloud storage
    this._previewVol = null;
    this._previewDims = null;
    this._pointsDirty = true;

    this.renderMode = 'surface';
    this.showSpanning = true;
    this.showIsolated = true;
    this.showBox = true;
    this.showSlabs = false;
    this.showSlicePlane = true;
    this.pointSize = 3.5;
    this.aoStrength = 0.75;
    this.clipMin = [0, 0, 0];
    this.clipMax = [1, 1, 1];
    this.sliceOverlay = { axis: 'z', index: 0, ready: false };
    this._lastSliceArgs = null;

    // Orbit camera state
    this.cam = { yaw: 0.72, pitch: 0.48, distance: 5.5, target: [0, 0, 0] };
    this.targetCam = { yaw: 0.72, pitch: 0.48, distance: 5.5, target: [0, 0, 0] };

    // Reusable matrices
    this.projMat = new Float32Array(16);
    this.viewMat = new Float32Array(16);
    this.vpMat = new Float32Array(16);

    // Telemetry
    this._frames = 0;
    this._lastFpsTime = 0;
    this._previousFrame = -Infinity;
    this._fps = 0;
    this._frame = null;
    this._reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    this._initPointerControls();
    this._observer = new ResizeObserver(() => this.requestRender());
    this._observer.observe(canvas);
    window.addEventListener('resize', () => this.requestRender());
    this.requestRender();
  }

  /**
   * Validate budget & build CPU-side 3D surface mesh BEFORE mutating renderer or app state.
   * Falls back to 2x..4x stride-downsampled 3D preview if full-res mesh exceeds 384 MiB,
   * while keeping 2D slices at full native resolution.
   */
  prepareVolume(dataset) {
    const t0 = performance.now();
    const shape = [...dataset.meta.shape];
    const bytesPerFace = 144;

    let chosenStride = 1;
    let preview = null;
    let counts = null;

    for (const stride of [1, 2, 3, 4]) {
      const candidate = downsampleVolume(dataset.volume, shape, stride);
      const c = countExposedFaces(candidate.vol, candidate.dims);
      if (c.faceCount * bytesPerFace <= MAX_MESH_BYTES) {
        chosenStride = stride;
        preview = candidate;
        counts = c;
        break;
      }
    }

    if (!preview || !counts) {
      throw new Error('Volume exceeds 384 MiB mesh budget even at 4× preview stride.');
    }

    const mesh = buildSurfaceMesh(preview.vol, preview.dims, counts.faceCount, this.hasUint32);
    const buildMs = performance.now() - t0;

    return {
      dataset,
      shape,
      stride: chosenStride,
      previewVol: preview.vol,
      previewDims: preview.dims,
      pointCount: counts.pointCount,
      mesh,
      buildMs,
    };
  }

  commitVolume(prepared) {
    const gl = this.gl;
    const { dataset, shape, stride, previewVol, previewDims, pointCount, mesh, buildMs } = prepared;
    this.shape = shape;
    const [Z, Y, X] = shape;
    this.stride = stride;
    this.scale = 2.0 / Math.max(X, Y, Z);
    this.clipMin = [0, 0, 0];
    this.clipMax = [X, Y, Z];

    this.faceCount = mesh.faceCount;
    this.pointCount = pointCount;
    this._previewVol = previewVol;
    this._previewDims = previewDims;
    this._pointsDirty = true;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceVBO);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);

    if (mesh.useUint32Indices && mesh.indices) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.surfaceIBO);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
      this.indexCount = mesh.indices.length;
      this.nonIndexedVertCount = 0;
    } else {
      this.indexCount = 0;
      this.nonIndexedVertCount = mesh.faceCount * 6;
    }

    if (this.renderMode === 'points') {
      this._ensurePointCloud();
    }

    const box = buildBoundingBoxGeometry(this.shape, this.scale);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.boxVBO);
    gl.bufferData(gl.ARRAY_BUFFER, box.vertices, gl.STATIC_DRAW);
    this.boxVertCount = box.vertCount;

    const slabs = buildSlabOverlayGeometry(this.shape, this.scale, dataset.meta);
    this.slabQuadVertCount = slabs.quadVertCount;
    this.slabLineVertCount = slabs.lineVertCount;
    if (slabs.quads && slabs.lines) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.slabQuadVBO);
      gl.bufferData(gl.ARRAY_BUFFER, slabs.quads, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.slabLineVBO);
      gl.bufferData(gl.ARRAY_BUFFER, slabs.lines, gl.STATIC_DRAW);
    }

    this.hasData = true;
    this._lastSliceArgs = null;
    this.setCameraPreset('iso');
    this.requestRender();
    this._emitTelemetry(buildMs);
  }

  _ensurePointCloud() {
    if (!this._pointsDirty || !this._previewVol || !this._previewDims) return;
    const gl = this.gl;
    if (this.pointCount * 16 > MAX_MESH_BYTES) {
      throw new Error('Point cloud exceeds 384 MiB GPU buffer budget.');
    }
    const points = buildPointCloud(this._previewVol, this._previewDims, this.pointCount);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointsVBO);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
    this._pointsDirty = false;
  }

  setRenderMode(mode) {
    this.renderMode = mode === 'points' ? 'points' : 'surface';
    if (this.renderMode === 'points' && this.hasData) {
      this._ensurePointCloud();
    }
    this.requestRender();
    this._emitTelemetry();
  }

  setPoreFilter(filter) {
    this.showSpanning = filter === 'both' || filter === 'spanning';
    this.showIsolated = filter === 'both' || filter === 'isolated';
    if (this._lastSliceArgs) {
      const { axis, index, volume, shape } = this._lastSliceArgs;
      this.updateSlicePlane(axis, index, volume, shape);
    }
    this.requestRender();
  }

  setClip(minXYZ, maxXYZ) {
    this.clipMin = [...minXYZ];
    this.clipMax = [...maxXYZ];
    this.requestRender();
  }

  setPointSize(px) {
    this.pointSize = px;
    this.requestRender();
  }

  setAoStrength(val) {
    this.aoStrength = val;
    this.requestRender();
  }

  setShowBox(show) {
    this.showBox = Boolean(show);
    this.requestRender();
  }

  setShowSlabs(show) {
    this.showSlabs = Boolean(show);
    this.requestRender();
  }

  setShowSlicePlane(show) {
    this.showSlicePlane = Boolean(show);
    this.requestRender();
  }

  updateSlicePlane(axis, index, volume, shape) {
    if (!volume || !shape) return;
    this._lastSliceArgs = { axis, index, volume, shape };

    const gl = this.gl;
    const { w, h, rgba, quad, border } = buildSlicePlaneData(
      axis,
      index,
      volume,
      shape,
      this.scale,
      this.showSpanning,
      this.showIsolated
    );

    gl.bindTexture(gl.TEXTURE_2D, this.sliceTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.sliceVBO);
    gl.bufferData(gl.ARRAY_BUFFER, quad, gl.DYNAMIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.sliceBorderVBO);
    gl.bufferData(gl.ARRAY_BUFFER, border, gl.DYNAMIC_DRAW);

    this.sliceOverlay = { axis, index, ready: true };
    this.requestRender();
  }

  setCameraPreset(preset) {
    this.targetCam.target = [0, 0, 0];
    this.targetCam.distance = 5.5;
    if (preset === 'front') {
      this.targetCam.yaw = 0;
      this.targetCam.pitch = 0.02;
    } else if (preset === 'top') {
      this.targetCam.yaw = 0;
      this.targetCam.pitch = 1.48;
    } else if (preset === 'side') {
      this.targetCam.yaw = Math.PI / 2;
      this.targetCam.pitch = 0.02;
    } else {
      this.targetCam.yaw = 0.72;
      this.targetCam.pitch = 0.48;
    }
    this.requestRender();
  }

  requestRender() {
    if (this._frame !== null) return;
    this._frame = requestAnimationFrame((now) => {
      this._frame = null;
      const moving = this._stepCamera();
      this._render(this._resize());
      // Idle time between interactions is not a measure of frame rate.
      if (now - this._previousFrame > 200) {
        this._frames = 0;
        this._lastFpsTime = now;
        if (this._fps) {
          this._fps = 0;
          if (this.hasData) this._emitTelemetry();
        }
      }
      this._previousFrame = now;
      this._frames++;
      if (now - this._lastFpsTime >= 600) {
        this._fps = Math.round((this._frames * 1000) / (now - this._lastFpsTime));
        this._frames = 0;
        this._lastFpsTime = now;
        if (this.hasData) this._emitTelemetry();
      }
      if (moving) this.requestRender();
    });
  }

  _initPointerControls() {
    this._dragging = false;
    let mode = 'orbit';
    let lastX = 0;
    let lastY = 0;
    let pinchDist = 0;

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      this._dragging = e.isPrimary;
      if (!e.isPrimary) return;
      mode = e.button === 2 || e.shiftKey ? 'pan' : 'orbit';
      lastX = e.clientX;
      lastY = e.clientY;
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this._dragging || !e.isPrimary) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      if (mode === 'orbit') {
        this.targetCam.yaw -= dx * 0.0075;
        this.targetCam.pitch = Math.max(-1.52, Math.min(1.52, this.targetCam.pitch + dy * 0.0075));
      } else {
        const panScale = this.targetCam.distance * 0.0014;
        const cosY = Math.cos(this.targetCam.yaw);
        const sinY = Math.sin(this.targetCam.yaw);
        const cosP = Math.cos(this.targetCam.pitch);
        const sinP = Math.sin(this.targetCam.pitch);

        const rightX = cosY;
        const rightZ = -sinY;
        const upX = -sinP * sinY;
        const upY = cosP;
        const upZ = -sinP * cosY;

        this.targetCam.target[0] += (-dx * rightX + dy * upX) * panScale;
        this.targetCam.target[1] += dy * upY * panScale;
        this.targetCam.target[2] += (-dx * rightZ + dy * upZ) * panScale;
      }
      this.requestRender();
    });

    const endDrag = () => { this._dragging = false; };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);

    this.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        this.targetCam.distance = Math.max(0.85, Math.min(10.0, this.targetCam.distance * factor));
        this.requestRender();
      },
      { passive: false }
    );

    this.canvas.addEventListener(
      'touchstart',
      (e) => {
        if (e.touches.length === 2) {
          pinchDist = Math.hypot(
            e.touches[0].clientX - e.touches[1].clientX,
            e.touches[0].clientY - e.touches[1].clientY
          );
        }
      },
      { passive: true }
    );

    this.canvas.addEventListener(
      'touchmove',
      (e) => {
        if (e.touches.length === 2 && pinchDist > 0) {
          const d = Math.hypot(
            e.touches[0].clientX - e.touches[1].clientX,
            e.touches[0].clientY - e.touches[1].clientY
          );
          this.targetCam.distance = Math.max(
            0.85,
            Math.min(10.0, this.targetCam.distance * (pinchDist / d))
          );
          pinchDist = d;
          this.requestRender();
        }
      },
      { passive: true }
    );
  }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    return dpr;
  }

  _stepCamera() {
    const k = this._reducedMotion.matches || this._dragging ? 1 : 0.22;
    let moved = false;
    const lerp = (a, b) => {
      const diff = b - a;
      if (Math.abs(diff) > 0.0004) {
        moved = k < 1;
        return a + diff * k;
      }
      return b;
    };
    this.cam.yaw = lerp(this.cam.yaw, this.targetCam.yaw);
    this.cam.pitch = lerp(this.cam.pitch, this.targetCam.pitch);
    this.cam.distance = lerp(this.cam.distance, this.targetCam.distance);
    this.cam.target[0] = lerp(this.cam.target[0], this.targetCam.target[0]);
    this.cam.target[1] = lerp(this.cam.target[1], this.targetCam.target[1]);
    this.cam.target[2] = lerp(this.cam.target[2], this.targetCam.target[2]);
    return moved;
  }

  _render(dpr) {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.047, 0.125, 0.192, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (!this.hasData) return;

    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    // Leave room above and below the specimen for the view controls.
    const available = Math.max(0.55, 1 - 104 / this.canvas.clientHeight);
    const distance = this.cam.distance / Math.min(available, Math.max(0.5, aspect));
    mat4Perspective(this.projMat, (42 * Math.PI) / 180, aspect, 0.05, 40.0);

    const cosP = Math.cos(this.cam.pitch);
    const eye = [
      this.cam.target[0] + distance * cosP * Math.sin(this.cam.yaw),
      this.cam.target[1] + distance * Math.sin(this.cam.pitch),
      this.cam.target[2] + distance * cosP * Math.cos(this.cam.yaw),
    ];
    mat4LookAt(this.viewMat, eye, this.cam.target, [0, 1, 0]);
    mat4Multiply(this.vpMat, this.projMat, this.viewMat);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.CULL_FACE);

    const [Z, Y, X] = this.shape;

    // 1. Voxel Surface or Point Cloud
    if (this.renderMode === 'surface' && this.faceCount > 0) {
      const { program, uniforms: u, attribs: a } = this.surfaceProg;
      gl.disable(gl.BLEND);
      gl.useProgram(program);
      gl.uniformMatrix4fv(u.uViewProj, false, this.vpMat);
      gl.uniform3f(u.uShape, X, Y, Z);
      gl.uniform1f(u.uScale, this.scale);
      gl.uniform1f(u.uStride, this.stride);
      gl.uniform1f(u.uShowSpanning, this.showSpanning ? 1 : 0);
      gl.uniform1f(u.uShowIsolated, this.showIsolated ? 1 : 0);
      gl.uniform3fv(u.uClipMin, this.clipMin);
      gl.uniform3fv(u.uClipMax, this.clipMax);
      gl.uniform3fv(u.uEyePos, eye);
      gl.uniform1f(u.uAoStrength, this.aoStrength);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceVBO);
      gl.enableVertexAttribArray(a.aPos);
      gl.enableVertexAttribArray(a.aMeta);
      gl.vertexAttribPointer(a.aPos, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(a.aMeta, 3, gl.FLOAT, false, 24, 12);

      if (this.indexCount > 0) {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.surfaceIBO);
        gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);
      } else {
        gl.drawArrays(gl.TRIANGLES, 0, this.nonIndexedVertCount);
      }

      gl.disableVertexAttribArray(a.aPos);
      gl.disableVertexAttribArray(a.aMeta);
    } else if (this.renderMode === 'points' && this.pointCount > 0) {
      const { program, uniforms: u, attribs: a } = this.pointsProg;
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(program);
      gl.uniformMatrix4fv(u.uViewProj, false, this.vpMat);
      gl.uniformMatrix4fv(u.uView, false, this.viewMat);
      gl.uniform3f(u.uShape, X, Y, Z);
      gl.uniform1f(u.uScale, this.scale);
      gl.uniform1f(u.uStride, this.stride);
      gl.uniform3fv(u.uClipMin, this.clipMin);
      gl.uniform3fv(u.uClipMax, this.clipMax);
      gl.uniform1f(u.uShowSpanning, this.showSpanning ? 1 : 0);
      gl.uniform1f(u.uShowIsolated, this.showIsolated ? 1 : 0);
      gl.uniform1f(u.uPointSize, this.pointSize);
      gl.uniform1f(u.uPixelRatio, dpr);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.pointsVBO);
      gl.enableVertexAttribArray(a.aPoint);
      gl.vertexAttribPointer(a.aPoint, 4, gl.FLOAT, false, 16, 0);
      gl.drawArrays(gl.POINTS, 0, this.pointCount);
      gl.disableVertexAttribArray(a.aPoint);
    }

    // 2. Bounding box + RGB axes
    if (this.showBox && this.boxVertCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this._drawColorGeom(this.boxVBO, this.boxVertCount, gl.LINES, 0.88);
    }

    // 3. Parallel Z-Slab Partition Seam Planes + Worker-Colored Outlines
    if (this.showSlabs && this.slabLineVertCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      this._drawColorGeom(this.slabQuadVBO, this.slabQuadVertCount, gl.TRIANGLES, 0.08);
      gl.depthMask(true);
      this._drawColorGeom(this.slabLineVBO, this.slabLineVertCount, gl.LINES, 0.82);
    }

    // 4. Embedded 3D Slice Plane
    if (this.showSlicePlane && this.sliceOverlay.ready) {
      const { program, uniforms: u, attribs: a } = this.sliceProg;
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);

      gl.useProgram(program);
      gl.uniformMatrix4fv(u.uViewProj, false, this.vpMat);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.sliceTex);
      gl.uniform1i(u.uTex, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.sliceVBO);
      gl.enableVertexAttribArray(a.aPos);
      gl.enableVertexAttribArray(a.aUv);
      gl.vertexAttribPointer(a.aPos, 3, gl.FLOAT, false, 20, 0);
      gl.vertexAttribPointer(a.aUv, 2, gl.FLOAT, false, 20, 12);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.disableVertexAttribArray(a.aPos);
      gl.disableVertexAttribArray(a.aUv);

      gl.depthMask(true);
      this._drawColorGeom(this.sliceBorderVBO, 8, gl.LINES, 0.9);
    }
  }

  _drawColorGeom(vbo, count, mode, alpha) {
    const gl = this.gl;
    const { program, uniforms: u, attribs: a } = this.lineProg;
    gl.useProgram(program);
    gl.uniformMatrix4fv(u.uViewProj, false, this.vpMat);
    gl.uniform1f(u.uAlpha, alpha);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.enableVertexAttribArray(a.aPos);
    gl.enableVertexAttribArray(a.aColor);
    gl.vertexAttribPointer(a.aPos, 3, gl.FLOAT, false, 24, 0);
    gl.vertexAttribPointer(a.aColor, 3, gl.FLOAT, false, 24, 12);
    gl.drawArrays(mode, 0, count);
    gl.disableVertexAttribArray(a.aPos);
    gl.disableVertexAttribArray(a.aColor);
  }

  _emitTelemetry(buildMs = null) {
    const prims =
      this.renderMode === 'surface'
        ? `${(this.faceCount * 2).toLocaleString()} tris`
        : `${this.pointCount.toLocaleString()} pts`;
    const parts = [this.isWebGL2 ? 'WebGL2' : 'WebGL1', prims];
    if (this.stride > 1) parts.push(`${this.stride}× preview`);
    if (buildMs !== null) parts.push(`mesh ${buildMs.toFixed(0)} ms`);
    if (this._fps > 0) parts.push(`${this._fps} fps`);
    this.onTelemetry(parts.join(' · '));
  }
}
