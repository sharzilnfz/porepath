/**
 * Pure WebGL 3D Voxel Surface + Point Cloud renderer for Porepath.
 * Supports WebGL2 and WebGL1 (GLSL ES 1.00), per-vertex voxel ambient occlusion,
 * instant GPU X/Y/Z clipping planes, class filtering, bounding box + axes,
 * and an embedded 3D orthogonal slice plane quad.
 */

// --- Minimal 4x4 Matrix Math (column-major Float32Array) ---
function mat4Perspective(out, fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(out, eye, center, up) {
  let zx = eye[0] - center[0];
  let zy = eye[1] - center[1];
  let zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz);
  if (len > 0) {
    zx /= len; zy /= len; zz /= len;
  }

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len > 0) {
    xx /= len; xy /= len; xz /= len;
  }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Multiply(out, a, b) {
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

// --- Shader Compilation Helpers ---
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

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`WebGL link error: ${log}`);
  }
  return prog;
}

// --- GLSL Shaders (ES 1.00 — compatible with WebGL1 & WebGL2) ---
const SURFACE_VS = `
  attribute vec3 aPos;
  attribute vec3 aMeta; // x = normalIdx (0..5), y = class (1 or 2), z = ao (0..1)

  uniform mat4 uViewProj;
  uniform vec3 uShape;
  uniform float uScale;
  uniform float uShowSpanning;
  uniform float uShowIsolated;

  varying vec3 vVoxelPos;
  varying vec3 vNormal;
  varying float vClass;
  varying float vAO;
  varying vec3 vWorldPos;

  vec3 decodeNormal(float idx) {
    if (idx < 0.5) return vec3( 1.0,  0.0,  0.0);
    if (idx < 1.5) return vec3(-1.0,  0.0,  0.0);
    if (idx < 2.5) return vec3( 0.0,  1.0,  0.0);
    if (idx < 3.5) return vec3( 0.0, -1.0,  0.0);
    if (idx < 4.5) return vec3( 0.0,  0.0,  1.0);
    return vec3(0.0, 0.0, -1.0);
  }

  void main() {
    float cls = aMeta.y;
    bool visible = (cls >= 1.5 && uShowSpanning > 0.5) || (cls < 1.5 && uShowIsolated > 0.5);
    if (!visible) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec3 world = (aPos - uShape * 0.5) * uScale;
    vVoxelPos = aPos;
    vNormal = decodeNormal(aMeta.x);
    vClass = cls;
    vAO = aMeta.z;
    vWorldPos = world;
    gl_Position = uViewProj * vec4(world, 1.0);
  }
`;

const SURFACE_FS = `
  precision mediump float;

  uniform vec3 uClipMin;
  uniform vec3 uClipMax;
  uniform vec3 uEyePos;
  uniform float uAoStrength;

  varying vec3 vVoxelPos;
  varying vec3 vNormal;
  varying float vClass;
  varying float vAO;
  varying vec3 vWorldPos;

  void main() {
    if (
      vVoxelPos.x < uClipMin.x - 0.002 || vVoxelPos.x > uClipMax.x + 0.002 ||
      vVoxelPos.y < uClipMin.y - 0.002 || vVoxelPos.y > uClipMax.y + 0.002 ||
      vVoxelPos.z < uClipMin.z - 0.002 || vVoxelPos.z > uClipMax.z + 0.002
    ) {
      discard;
    }

    vec3 n = gl_FrontFacing ? vNormal : -vNormal;
    vec3 viewDir = normalize(uEyePos - vWorldPos);

    // Three-point scientific instrument lighting
    vec3 keyDir  = normalize(vec3(0.62, 0.84, 0.52));
    vec3 fillDir = normalize(vec3(-0.75, 0.25, -0.55));
    vec3 rimDir  = normalize(vec3(0.10, -0.45, -0.88));

    float keyDiff  = max(dot(n, keyDir), 0.0);
    float fillDiff = max(dot(n, fillDir), 0.0);
    float rimDiff  = max(dot(n, rimDir), 0.0);

    vec3 halfVec = normalize(keyDir + viewDir);
    float spec = pow(max(dot(n, halfVec), 0.0), 28.0);

    // Palette: Spanning = crisp scientific teal, Isolated = warm amber
    vec3 baseColor = vClass >= 1.5
      ? vec3(0.13, 0.78, 0.72)
      : vec3(0.92, 0.56, 0.12);

    float ao = mix(1.0, vAO, uAoStrength);
    float light = 0.28 + 0.62 * keyDiff + 0.22 * fillDiff + 0.14 * rimDiff;
    vec3 color = baseColor * light * ao + vec3(0.75, 0.96, 0.94) * spec * (vClass >= 1.5 ? 0.22 : 0.12);

    // Subtle interior darkening when slice cuts through a pore
    if (!gl_FrontFacing) {
      color *= 0.62;
    }

    gl_FragColor = vec4(color, 1.0);
  }
`;

const POINTS_VS = `
  attribute vec4 aPoint; // xyz = voxel center, w = class (1 or 2)

  uniform mat4 uViewProj;
  uniform mat4 uView;
  uniform vec3 uShape;
  uniform float uScale;
  uniform vec3 uClipMin;
  uniform vec3 uClipMax;
  uniform float uShowSpanning;
  uniform float uShowIsolated;
  uniform float uPointSize;
  uniform float uPixelRatio;

  varying float vClass;
  varying float vDepthFade;

  void main() {
    float cls = aPoint.w;
    bool visible = (cls >= 1.5 && uShowSpanning > 0.5) || (cls < 1.5 && uShowIsolated > 0.5);
    bool inClip =
      aPoint.x >= uClipMin.x && aPoint.x <= uClipMax.x &&
      aPoint.y >= uClipMin.y && aPoint.y <= uClipMax.y &&
      aPoint.z >= uClipMin.z && aPoint.z <= uClipMax.z;

    if (!visible || !inClip) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }

    vec3 world = (aPoint.xyz - uShape * 0.5) * uScale;
    vec4 viewPos = uView * vec4(world, 1.0);
    float dist = max(-viewPos.z, 0.5);
    gl_Position = uViewProj * vec4(world, 1.0);
    gl_PointSize = clamp(uPointSize * uPixelRatio * (2.6 / dist), 1.5, 18.0);
    vClass = cls;
    vDepthFade = clamp(1.22 - dist * 0.12, 0.45, 1.05);
  }
`;

const POINTS_FS = `
  precision mediump float;
  varying float vClass;
  varying float vDepthFade;

  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float r2 = dot(c, c);
    if (r2 > 0.25) discard;

    vec3 base = vClass >= 1.5
      ? vec3(0.18, 0.85, 0.77)
      : vec3(0.96, 0.62, 0.14);

    float shade = 1.0 - r2 * 1.1;
    gl_FragColor = vec4(base * shade * vDepthFade, 0.92);
  }
`;

const LINE_VS = `
  attribute vec3 aPos;
  attribute vec3 aColor;
  uniform mat4 uViewProj;
  varying vec3 vColor;
  void main() {
    vColor = aColor;
    gl_Position = uViewProj * vec4(aPos, 1.0);
  }
`;

const LINE_FS = `
  precision mediump float;
  varying vec3 vColor;
  void main() {
    gl_FragColor = vec4(vColor, 0.88);
  }
`;

const SLICE_VS = `
  attribute vec3 aPos;
  attribute vec2 aUv;
  uniform mat4 uViewProj;
  varying vec2 vUv;
  void main() {
    vUv = aUv;
    gl_Position = uViewProj * vec4(aPos, 1.0);
  }
`;

const SLICE_FS = `
  precision mediump float;
  uniform sampler2D uTex;
  varying vec2 vUv;
  void main() {
    vec4 c = texture2D(uTex, vUv);
    if (c.a < 0.02) discard;
    gl_FragColor = c;
  }
`;

// --- Surface-Culled Voxel Mesher with 4-Corner Voxel AO ---
const FACES = [
  // +X
  {
    dir: [1, 0, 0],
    corners: [
      { pos: [1, 0, 0], t1: [0, -1, 0], t2: [0, 0, -1] },
      { pos: [1, 1, 0], t1: [0,  1, 0], t2: [0, 0, -1] },
      { pos: [1, 1, 1], t1: [0,  1, 0], t2: [0, 0,  1] },
      { pos: [1, 0, 1], t1: [0, -1, 0], t2: [0, 0,  1] },
    ],
  },
  // -X
  {
    dir: [-1, 0, 0],
    corners: [
      { pos: [0, 0, 1], t1: [0, -1, 0], t2: [0, 0,  1] },
      { pos: [0, 1, 1], t1: [0,  1, 0], t2: [0, 0,  1] },
      { pos: [0, 1, 0], t1: [0,  1, 0], t2: [0, 0, -1] },
      { pos: [0, 0, 0], t1: [0, -1, 0], t2: [0, 0, -1] },
    ],
  },
  // +Y
  {
    dir: [0, 1, 0],
    corners: [
      { pos: [0, 1, 0], t1: [-1, 0, 0], t2: [0, 0, -1] },
      { pos: [0, 1, 1], t1: [-1, 0, 0], t2: [0, 0,  1] },
      { pos: [1, 1, 1], t1: [ 1, 0, 0], t2: [0, 0,  1] },
      { pos: [1, 1, 0], t1: [ 1, 0, 0], t2: [0, 0, -1] },
    ],
  },
  // -Y
  {
    dir: [0, -1, 0],
    corners: [
      { pos: [0, 0, 1], t1: [-1, 0, 0], t2: [0, 0,  1] },
      { pos: [0, 0, 0], t1: [-1, 0, 0], t2: [0, 0, -1] },
      { pos: [1, 0, 0], t1: [ 1, 0, 0], t2: [0, 0, -1] },
      { pos: [1, 0, 1], t1: [ 1, 0, 0], t2: [0, 0,  1] },
    ],
  },
  // +Z
  {
    dir: [0, 0, 1],
    corners: [
      { pos: [0, 0, 1], t1: [-1, 0, 0], t2: [0, -1, 0] },
      { pos: [1, 0, 1], t1: [ 1, 0, 0], t2: [0, -1, 0] },
      { pos: [1, 1, 1], t1: [ 1, 0, 0], t2: [0,  1, 0] },
      { pos: [0, 1, 1], t1: [-1, 0, 0], t2: [0,  1, 0] },
    ],
  },
  // -Z
  {
    dir: [0, 0, -1],
    corners: [
      { pos: [1, 0, 0], t1: [ 1, 0, 0], t2: [0, -1, 0] },
      { pos: [0, 0, 0], t1: [-1, 0, 0], t2: [0, -1, 0] },
      { pos: [0, 1, 0], t1: [-1, 0, 0], t2: [0,  1, 0] },
      { pos: [1, 1, 0], t1: [ 1, 0, 0], t2: [0,  1, 0] },
    ],
  },
];

const AO_LUT = [0.40, 0.62, 0.82, 1.0];

function buildVoxelGeometry(volume, shape, useUint32Indices) {
  const [Z, Y, X] = shape;
  const strideZ = Y * X;

  const at = (x, y, z) => {
    if (x < 0 || x >= X || y < 0 || y >= Y || z < 0 || z >= Z) return 0;
    return volume[z * strideZ + y * X + x];
  };

  // Pass 1: count exposed faces and total pore voxels
  let faceCount = 0;
  let pointCount = 0;
  for (let z = 0; z < Z; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < Y; y++) {
      const yOff = zOff + y * X;
      for (let x = 0; x < X; x++) {
        const v = volume[yOff + x];
        if (v !== 1 && v !== 2) continue;
        pointCount++;
        if (x + 1 >= X || volume[yOff + x + 1] !== v) faceCount++;
        if (x - 1 < 0  || volume[yOff + x - 1] !== v) faceCount++;
        if (y + 1 >= Y || volume[yOff + X + x] !== v) faceCount++;
        if (y - 1 < 0  || volume[yOff - X + x] !== v) faceCount++;
        if (z + 1 >= Z || volume[yOff + strideZ + x] !== v) faceCount++;
        if (z - 1 < 0  || volume[yOff - strideZ + x] !== v) faceCount++;
      }
    }
  }

  if (faceCount * 144 + pointCount * 16 > 384 * 1024 ** 2) {
    throw new Error('This mesh would exceed 384 MiB. Try a smaller crop.');
  }
  const points = new Float32Array(pointCount * 4);
  const floatsPerVert = 6; // x, y, z, normalIdx, class, ao
  const vertsPerFace = useUint32Indices ? 4 : 6;
  const vertices = new Float32Array(faceCount * vertsPerFace * floatsPerVert);
  const indices = useUint32Indices ? new Uint32Array(faceCount * 6) : null;

  let pPtr = 0;
  let vPtr = 0;
  let iPtr = 0;
  let vBase = 0;
  const aoCorner = [0, 0, 0, 0];

  for (let z = 0; z < Z; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < Y; y++) {
      const yOff = zOff + y * X;
      for (let x = 0; x < X; x++) {
        const v = volume[yOff + x];
        if (v !== 1 && v !== 2) continue;

        points[pPtr++] = x + 0.5;
        points[pPtr++] = y + 0.5;
        points[pPtr++] = z + 0.5;
        points[pPtr++] = v;

        for (let f = 0; f < 6; f++) {
          const face = FACES[f];
          const nx = x + face.dir[0];
          const ny = y + face.dir[1];
          const nz = z + face.dir[2];
          if (at(nx, ny, nz) === v) continue;

          // Compute 4-corner AO in neighbor plane
          for (let c = 0; c < 4; c++) {
            const corner = face.corners[c];
            const s1 = at(nx + corner.t1[0], ny + corner.t1[1], nz + corner.t1[2]) > 0 ? 1 : 0;
            const s2 = at(nx + corner.t2[0], ny + corner.t2[1], nz + corner.t2[2]) > 0 ? 1 : 0;
            const d  = (s1 && s2) ? 1 : (at(
              nx + corner.t1[0] + corner.t2[0],
              ny + corner.t1[1] + corner.t2[1],
              nz + corner.t1[2] + corner.t2[2]
            ) > 0 ? 1 : 0);
            const occ = (s1 && s2) ? 0 : (3 - (s1 + s2 + d));
            aoCorner[c] = AO_LUT[occ];
          }

          if (useUint32Indices) {
            for (let c = 0; c < 4; c++) {
              const p = face.corners[c].pos;
              vertices[vPtr++] = x + p[0];
              vertices[vPtr++] = y + p[1];
              vertices[vPtr++] = z + p[2];
              vertices[vPtr++] = f;
              vertices[vPtr++] = v;
              vertices[vPtr++] = aoCorner[c];
            }
            // Flip diagonal for smoother AO interpolation
            if (aoCorner[0] + aoCorner[2] < aoCorner[1] + aoCorner[3]) {
              indices[iPtr++] = vBase + 1;
              indices[iPtr++] = vBase + 2;
              indices[iPtr++] = vBase + 3;
              indices[iPtr++] = vBase + 1;
              indices[iPtr++] = vBase + 3;
              indices[iPtr++] = vBase + 0;
            } else {
              indices[iPtr++] = vBase + 0;
              indices[iPtr++] = vBase + 1;
              indices[iPtr++] = vBase + 2;
              indices[iPtr++] = vBase + 0;
              indices[iPtr++] = vBase + 2;
              indices[iPtr++] = vBase + 3;
            }
            vBase += 4;
          } else {
            const order = (aoCorner[0] + aoCorner[2] < aoCorner[1] + aoCorner[3])
              ? [1, 2, 3, 1, 3, 0]
              : [0, 1, 2, 0, 2, 3];
            for (let k = 0; k < 6; k++) {
              const c = order[k];
              const p = face.corners[c].pos;
              vertices[vPtr++] = x + p[0];
              vertices[vPtr++] = y + p[1];
              vertices[vPtr++] = z + p[2];
              vertices[vPtr++] = f;
              vertices[vPtr++] = v;
              vertices[vPtr++] = aoCorner[c];
            }
          }
        }
      }
    }
  }

  return {
    vertices,
    indices,
    faceCount,
    pointCount,
    points,
    useUint32Indices,
  };
}

export class PoreRenderer3D {
  constructor(canvas, onTelemetry) {
    this.canvas = canvas;
    this.onTelemetry = onTelemetry || (() => {});

    const opts = { antialias: true, alpha: false, powerPreference: 'high-performance' };
    this.gl = canvas.getContext('webgl2', opts) || canvas.getContext('webgl', opts);
    if (!this.gl) {
      throw new Error('WebGL is not supported in this browser.');
    }

    const gl = this.gl;
    this.isWebGL2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
    this.hasUint32 = this.isWebGL2 || Boolean(gl.getExtension('OES_element_index_uint'));

    // Compile programs
    this.surfaceProg = createProgram(gl, SURFACE_VS, SURFACE_FS);
    this.pointsProg = createProgram(gl, POINTS_VS, POINTS_FS);
    this.lineProg = createProgram(gl, LINE_VS, LINE_FS);
    this.sliceProg = createProgram(gl, SLICE_VS, SLICE_FS);

    // Buffers
    this.surfaceVBO = gl.createBuffer();
    this.surfaceIBO = gl.createBuffer();
    this.pointsVBO = gl.createBuffer();
    this.boxVBO = gl.createBuffer();
    this.sliceVBO = gl.createBuffer();
    this.sliceBorderVBO = gl.createBuffer();
    this.sliceTex = gl.createTexture();

    // State
    this.shape = [1, 1, 1];
    this.scale = 1;
    this.hasData = false;
    this.faceCount = 0;
    this.pointCount = 0;
    this.indexCount = 0;
    this.nonIndexedVertCount = 0;
    this.boxVertCount = 0;

    this.renderMode = 'surface'; // 'surface' | 'points'
    this.showSpanning = true;
    this.showIsolated = true;
    this.showBox = true;
    this.showSlicePlane = true;
    this.pointSize = 3.5;
    this.aoStrength = 0.75;
    this.clipMin = [0, 0, 0];
    this.clipMax = [1, 1, 1];
    this.sliceOverlay = { axis: 'z', index: 0, ready: false };

    // Orbit camera state (spherical coords + target pan)
    this.cam = {
      yaw: 0.72,
      pitch: 0.48,
      distance: 5.5,
      target: [0, 0, 0],
    };
    this.targetCam = {
      yaw: 0.72,
      pitch: 0.48,
      distance: 5.5,
      target: [0, 0, 0],
    };

    // Reusable matrices
    this.projMat = new Float32Array(16);
    this.viewMat = new Float32Array(16);
    this.vpMat = new Float32Array(16);

    // Telemetry
    this._frames = 0;
    this._lastFpsTime = performance.now();
    this._fps = 0;
    this._needsRender = true;

    this._initPointerControls();
    this._startLoop();
  }

  setVolume(dataset) {
    const gl = this.gl;
    const t0 = performance.now();
    this.shape = [...dataset.meta.shape]; // [Z, Y, X]
    const [Z, Y, X] = this.shape;
    this.scale = 2.0 / Math.max(X, Y, Z);
    this.clipMin = [0, 0, 0];
    this.clipMax = [X, Y, Z];

    const geom = buildVoxelGeometry(dataset.volume, this.shape, this.hasUint32);
    this.faceCount = geom.faceCount;
    this.pointCount = geom.pointCount;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceVBO);
    gl.bufferData(gl.ARRAY_BUFFER, geom.vertices, gl.STATIC_DRAW);

    if (geom.useUint32Indices && geom.indices) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.surfaceIBO);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geom.indices, gl.STATIC_DRAW);
      this.indexCount = geom.indices.length;
      this.nonIndexedVertCount = 0;
    } else {
      this.indexCount = 0;
      this.nonIndexedVertCount = geom.faceCount * 6;
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointsVBO);
    gl.bufferData(gl.ARRAY_BUFFER, geom.points, gl.STATIC_DRAW);

    this._buildBoundingBox();
    this.hasData = true;
    this.setCameraPreset('iso');
    this.requestRender();

    const buildMs = performance.now() - t0;
    this._emitTelemetry(buildMs);
  }

  clear() {
    this.hasData = false;
    this.faceCount = 0;
    this.pointCount = 0;
    this.sliceOverlay.ready = false;
    this.requestRender();
  }

  setRenderMode(mode) {
    this.renderMode = mode === 'points' ? 'points' : 'surface';
    this.requestRender();
    this._emitTelemetry();
  }

  setPoreFilter(filter) {
    this.showSpanning = filter === 'both' || filter === 'spanning';
    this.showIsolated = filter === 'both' || filter === 'isolated';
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

  setShowSlicePlane(show) {
    this.showSlicePlane = Boolean(show);
    this.requestRender();
  }

  updateSlicePlane(axis, index, volume, shape) {
    if (!volume || !shape) return;
    const gl = this.gl;
    const [Z, Y, X] = shape;
    const strideZ = Y * X;

    let w = 0;
    let h = 0;
    if (axis === 'z') { w = X; h = Y; }
    else if (axis === 'y') { w = X; h = Z; }
    else { w = Y; h = Z; }

    const rgba = new Uint8Array(w * h * 4);
    let ptr = 0;
    for (let row = 0; row < h; row++) {
      for (let col = 0; col < w; col++) {
        let v = 0;
        if (axis === 'z') v = volume[index * strideZ + row * X + col];
        else if (axis === 'y') v = volume[row * strideZ + index * X + col];
        else v = volume[row * strideZ + col * X + index];

        if (v === 2) {
          rgba[ptr++] = 45;  rgba[ptr++] = 212; rgba[ptr++] = 191; rgba[ptr++] = 225;
        } else if (v === 1) {
          rgba[ptr++] = 245; rgba[ptr++] = 158; rgba[ptr++] = 11;  rgba[ptr++] = 215;
        } else {
          rgba[ptr++] = 11;  rgba[ptr++] = 20;  rgba[ptr++] = 35;  rgba[ptr++] = 82;
        }
      }
    }

    gl.bindTexture(gl.TEXTURE_2D, this.sliceTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);

    // Build world-space quad & border for this slice
    const hx = X * 0.5 * this.scale;
    const hy = Y * 0.5 * this.scale;
    const hz = Z * 0.5 * this.scale;

    let p0, p1, p2, p3;
    if (axis === 'z') {
      const wz = (index + 0.5 - Z * 0.5) * this.scale;
      p0 = [-hx, -hy, wz];
      p1 = [ hx, -hy, wz];
      p2 = [ hx,  hy, wz];
      p3 = [-hx,  hy, wz];
    } else if (axis === 'y') {
      const wy = (index + 0.5 - Y * 0.5) * this.scale;
      p0 = [-hx, wy, -hz];
      p1 = [ hx, wy, -hz];
      p2 = [ hx, wy,  hz];
      p3 = [-hx, wy,  hz];
    } else {
      const wx = (index + 0.5 - X * 0.5) * this.scale;
      p0 = [wx, -hy, -hz];
      p1 = [wx,  hy, -hz];
      p2 = [wx,  hy,  hz];
      p3 = [wx, -hy,  hz];
    }

    const quad = new Float32Array([
      ...p0, 0, 0,
      ...p1, 1, 0,
      ...p2, 1, 1,
      ...p0, 0, 0,
      ...p2, 1, 1,
      ...p3, 0, 1,
    ]);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sliceVBO);
    gl.bufferData(gl.ARRAY_BUFFER, quad, gl.DYNAMIC_DRAW);

    const c = [0.18, 0.83, 0.75];
    const border = new Float32Array([
      ...p0, ...c, ...p1, ...c,
      ...p1, ...c, ...p2, ...c,
      ...p2, ...c, ...p3, ...c,
      ...p3, ...c, ...p0, ...c,
    ]);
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
    this._needsRender = true;
  }

  _buildBoundingBox() {
    const gl = this.gl;
    const [Z, Y, X] = this.shape;
    const hx = X * 0.5 * this.scale;
    const hy = Y * 0.5 * this.scale;
    const hz = Z * 0.5 * this.scale;

    const s = [0.27, 0.36, 0.48]; // slate wireframe
    const cx = [0.97, 0.44, 0.44]; // +X rose
    const cy = [0.20, 0.83, 0.60]; // +Y emerald
    const cz = [0.22, 0.74, 0.97]; // +Z sky

    const segs = [
      // Origin axes along min corner
      [-hx, -hy, -hz, ...cx,  hx, -hy, -hz, ...cx],
      [-hx, -hy, -hz, ...cy, -hx,  hy, -hz, ...cy],
      [-hx, -hy, -hz, ...cz, -hx, -hy,  hz, ...cz],
      // Remaining 9 box edges
      [ hx, -hy, -hz, ...s,   hx,  hy, -hz, ...s],
      [ hx,  hy, -hz, ...s,  -hx,  hy, -hz, ...s],
      [ hx, -hy, -hz, ...s,   hx, -hy,  hz, ...s],
      [-hx,  hy, -hz, ...s,  -hx,  hy,  hz, ...s],
      [ hx,  hy, -hz, ...s,   hx,  hy,  hz, ...s],
      [-hx, -hy,  hz, ...s,   hx, -hy,  hz, ...s],
      [ hx, -hy,  hz, ...s,   hx,  hy,  hz, ...s],
      [ hx,  hy,  hz, ...s,  -hx,  hy,  hz, ...s],
      [-hx,  hy,  hz, ...s,  -hx, -hy,  hz, ...s],
    ];

    const data = new Float32Array(segs.flat());
    gl.bindBuffer(gl.ARRAY_BUFFER, this.boxVBO);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    this.boxVertCount = segs.length * 2;
  }

  _initPointerControls() {
    let dragging = false;
    let mode = 'orbit';
    let lastX = 0;
    let lastY = 0;
    let pinchDist = 0;

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      dragging = true;
      mode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
      lastX = e.clientX;
      lastY = e.clientY;
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!dragging) return;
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
        this.targetCam.target[0] -= dx * cosY * panScale;
        this.targetCam.target[2] += dx * sinY * panScale;
        this.targetCam.target[1] += dy * panScale;
      }
      this.requestRender();
    });

    const endDrag = () => { dragging = false; };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = Math.exp(e.deltaY * 0.0012);
      this.targetCam.distance = Math.max(0.85, Math.min(10.0, this.targetCam.distance * factor));
      this.requestRender();
    }, { passive: false });

    // Basic two-finger touch pinch zoom
    this.canvas.addEventListener('touchstart', (e) => {
      if (e.touches.length === 2) {
        pinchDist = Math.hypot(
          e.touches[0].clientX - e.touches[1].clientX,
          e.touches[0].clientY - e.touches[1].clientY
        );
      }
    }, { passive: true });

    this.canvas.addEventListener('touchmove', (e) => {
      if (e.touches.length === 2 && pinchDist > 0) {
        const d = Math.hypot(
          e.touches[0].clientX - e.touches[1].clientX,
          e.touches[0].clientY - e.touches[1].clientY
        );
        this.targetCam.distance = Math.max(0.85, Math.min(10.0, this.targetCam.distance * (pinchDist / d)));
        pinchDist = d;
        this.requestRender();
      }
    }, { passive: true });
  }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this._needsRender = true;
    }
    return dpr;
  }

  _stepCamera() {
    const k = 0.22;
    let moved = false;
    const lerp = (a, b) => {
      const diff = b - a;
      if (Math.abs(diff) > 0.0004) {
        moved = true;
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
    gl.clearColor(0.031, 0.051, 0.086, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (!this.hasData) return;

    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const distance = this.cam.distance / Math.min(1, Math.max(0.5, aspect));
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

    // 1. Render Voxel Surface or Point Cloud
    if (this.renderMode === 'surface' && this.faceCount > 0) {
      gl.disable(gl.BLEND);
      gl.useProgram(this.surfaceProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.surfaceProg, 'uViewProj'), false, this.vpMat);
      gl.uniform3f(gl.getUniformLocation(this.surfaceProg, 'uShape'), X, Y, Z);
      gl.uniform1f(gl.getUniformLocation(this.surfaceProg, 'uScale'), this.scale);
      gl.uniform1f(gl.getUniformLocation(this.surfaceProg, 'uShowSpanning'), this.showSpanning ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(this.surfaceProg, 'uShowIsolated'), this.showIsolated ? 1 : 0);
      gl.uniform3fv(gl.getUniformLocation(this.surfaceProg, 'uClipMin'), this.clipMin);
      gl.uniform3fv(gl.getUniformLocation(this.surfaceProg, 'uClipMax'), this.clipMax);
      gl.uniform3fv(gl.getUniformLocation(this.surfaceProg, 'uEyePos'), eye);
      gl.uniform1f(gl.getUniformLocation(this.surfaceProg, 'uAoStrength'), this.aoStrength);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceVBO);
      const aPos = gl.getAttribLocation(this.surfaceProg, 'aPos');
      const aMeta = gl.getAttribLocation(this.surfaceProg, 'aMeta');
      gl.enableVertexAttribArray(aPos);
      gl.enableVertexAttribArray(aMeta);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(aMeta, 3, gl.FLOAT, false, 24, 12);

      if (this.indexCount > 0) {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.surfaceIBO);
        gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);
      } else {
        gl.drawArrays(gl.TRIANGLES, 0, this.nonIndexedVertCount);
      }

      gl.disableVertexAttribArray(aPos);
      gl.disableVertexAttribArray(aMeta);
    } else if (this.renderMode === 'points' && this.pointCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.pointsProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.pointsProg, 'uViewProj'), false, this.vpMat);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.pointsProg, 'uView'), false, this.viewMat);
      gl.uniform3f(gl.getUniformLocation(this.pointsProg, 'uShape'), X, Y, Z);
      gl.uniform1f(gl.getUniformLocation(this.pointsProg, 'uScale'), this.scale);
      gl.uniform3fv(gl.getUniformLocation(this.pointsProg, 'uClipMin'), this.clipMin);
      gl.uniform3fv(gl.getUniformLocation(this.pointsProg, 'uClipMax'), this.clipMax);
      gl.uniform1f(gl.getUniformLocation(this.pointsProg, 'uShowSpanning'), this.showSpanning ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(this.pointsProg, 'uShowIsolated'), this.showIsolated ? 1 : 0);
      gl.uniform1f(gl.getUniformLocation(this.pointsProg, 'uPointSize'), this.pointSize);
      gl.uniform1f(gl.getUniformLocation(this.pointsProg, 'uPixelRatio'), dpr);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.pointsVBO);
      const aPoint = gl.getAttribLocation(this.pointsProg, 'aPoint');
      gl.enableVertexAttribArray(aPoint);
      gl.vertexAttribPointer(aPoint, 4, gl.FLOAT, false, 16, 0);
      gl.drawArrays(gl.POINTS, 0, this.pointCount);
      gl.disableVertexAttribArray(aPoint);
    }

    // 2. Bounding box + RGB axes
    if (this.showBox && this.boxVertCount > 0) {
      this._drawLines(this.boxVBO, this.boxVertCount);
    }

    // 3. Embedded 3D Slice Plane
    if (this.showSlicePlane && this.sliceOverlay.ready) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);

      gl.useProgram(this.sliceProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.sliceProg, 'uViewProj'), false, this.vpMat);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.sliceTex);
      gl.uniform1i(gl.getUniformLocation(this.sliceProg, 'uTex'), 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.sliceVBO);
      const aPos = gl.getAttribLocation(this.sliceProg, 'aPos');
      const aUv = gl.getAttribLocation(this.sliceProg, 'aUv');
      gl.enableVertexAttribArray(aPos);
      gl.enableVertexAttribArray(aUv);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 20, 0);
      gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 20, 12);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.disableVertexAttribArray(aPos);
      gl.disableVertexAttribArray(aUv);

      gl.depthMask(true);
      this._drawLines(this.sliceBorderVBO, 8);
    }
  }

  _drawLines(vbo, count) {
    const gl = this.gl;
    gl.useProgram(this.lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, 'uViewProj'), false, this.vpMat);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    const aPos = gl.getAttribLocation(this.lineProg, 'aPos');
    const aColor = gl.getAttribLocation(this.lineProg, 'aColor');
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aColor);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 24, 0);
    gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 24, 12);
    gl.drawArrays(gl.LINES, 0, count);
    gl.disableVertexAttribArray(aPos);
    gl.disableVertexAttribArray(aColor);
  }

  _emitTelemetry(buildMs = null) {
    const prims = this.renderMode === 'surface'
      ? `${(this.faceCount * 2).toLocaleString()} tris`
      : `${this.pointCount.toLocaleString()} pts`;
    const parts = [this.isWebGL2 ? 'WebGL2' : 'WebGL1', prims];
    if (buildMs !== null) parts.push(`mesh ${buildMs.toFixed(0)} ms`);
    if (this._fps > 0) parts.push(`${this._fps} fps`);
    this.onTelemetry(parts.join(' · '));
  }

  _startLoop() {
    const tick = (now) => {
      const dpr = this._resize();
      const camMoving = this._stepCamera();

      if (this._needsRender || camMoving) {
        this._needsRender = false;
        this._render(dpr);
        this._frames++;
        if (now - this._lastFpsTime >= 600) {
          this._fps = Math.round((this._frames * 1000) / (now - this._lastFpsTime));
          this._frames = 0;
          this._lastFpsTime = now;
          if (this.hasData) this._emitTelemetry();
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}
