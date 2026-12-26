/**
 * GLSL shaders, CPU voxel surface mesher with 4-corner AO, stride downsampler,
 * point-cloud extractor, and shared worker palette for Porepath's 3D & 2D views.
 */

export const MAX_MESH_BYTES = 384 * 1024 * 1024;

// Worker palette for parallel Z-slab partition outlines (shared by 3D & 2D views)
export const WORKER_PALETTE = [
  [0.22, 0.74, 0.97], // sky
  [0.65, 0.55, 0.98], // violet
  [0.20, 0.83, 0.60], // emerald
  [0.98, 0.44, 0.52], // rose
  [0.98, 0.80, 0.08], // yellow
  [0.51, 0.55, 0.97], // indigo
  [0.64, 0.90, 0.21], // lime
  [0.98, 0.57, 0.24], // orange
];

// --- GLSL Shaders (ES 1.00 — compatible with WebGL1 & WebGL2) ---
export const SURFACE_VS = `
  attribute vec3 aPos;
  attribute vec3 aMeta; // x = normalIdx (0..5), y = class (1 or 2), z = ao (0..1)

  uniform mat4 uViewProj;
  uniform vec3 uShape;
  uniform float uScale;
  uniform float uStride;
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

    vec3 voxelPos = min(aPos * uStride, uShape);
    vec3 world = (voxelPos - uShape * 0.5) * uScale;
    vVoxelPos = voxelPos;
    vNormal = decodeNormal(aMeta.x);
    vClass = cls;
    vAO = aMeta.z;
    vWorldPos = world;
    gl_Position = uViewProj * vec4(world, 1.0);
  }
`;

export const SURFACE_FS = `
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

    if (!gl_FrontFacing) {
      color *= 0.62;
    }

    gl_FragColor = vec4(color, 1.0);
  }
`;

export const POINTS_VS = `
  attribute vec4 aPoint; // xyz = voxel center (in strided grid), w = class (1 or 2)

  uniform mat4 uViewProj;
  uniform mat4 uView;
  uniform vec3 uShape;
  uniform float uScale;
  uniform float uStride;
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
    vec3 voxelPos = min(aPoint.xyz * uStride, uShape);
    bool visible = (cls >= 1.5 && uShowSpanning > 0.5) || (cls < 1.5 && uShowIsolated > 0.5);
    bool inClip =
      voxelPos.x >= uClipMin.x && voxelPos.x <= uClipMax.x &&
      voxelPos.y >= uClipMin.y && voxelPos.y <= uClipMax.y &&
      voxelPos.z >= uClipMin.z && voxelPos.z <= uClipMax.z;

    if (!visible || !inClip) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }

    vec3 world = (voxelPos - uShape * 0.5) * uScale;
    vec4 viewPos = uView * vec4(world, 1.0);
    float dist = max(-viewPos.z, 0.5);
    gl_Position = uViewProj * vec4(world, 1.0);
    gl_PointSize = clamp(uPointSize * uPixelRatio * (2.6 / dist), 1.5, 18.0);
    vClass = cls;
    vDepthFade = clamp(1.22 - dist * 0.12, 0.45, 1.05);
  }
`;

export const POINTS_FS = `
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

export const LINE_VS = `
  attribute vec3 aPos;
  attribute vec3 aColor;
  uniform mat4 uViewProj;
  varying vec3 vColor;
  void main() {
    vColor = aColor;
    gl_Position = uViewProj * vec4(aPos, 1.0);
  }
`;

export const LINE_FS = `
  precision mediump float;
  uniform float uAlpha;
  varying vec3 vColor;
  void main() {
    gl_FragColor = vec4(vColor, uAlpha);
  }
`;

export const SLICE_VS = `
  attribute vec3 aPos;
  attribute vec2 aUv;
  uniform mat4 uViewProj;
  varying vec2 vUv;
  void main() {
    vUv = aUv;
    gl_Position = uViewProj * vec4(aPos, 1.0);
  }
`;

export const SLICE_FS = `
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

export function downsampleVolume(volume, shape, stride) {
  if (stride <= 1) return { vol: volume, dims: shape };
  const [Z, Y, X] = shape;
  const sZ = Math.ceil(Z / stride);
  const sY = Math.ceil(Y / stride);
  const sX = Math.ceil(X / stride);
  const out = new Uint8Array(sZ * sY * sX);
  const strideZ = Y * X;
  let dst = 0;
  for (let z = 0; z < sZ; z++) {
    const zOff = z * stride * strideZ;
    for (let y = 0; y < sY; y++) {
      const yOff = zOff + y * stride * X;
      for (let x = 0; x < sX; x++) {
        out[dst++] = volume[yOff + x * stride];
      }
    }
  }
  return { vol: out, dims: [sZ, sY, sX] };
}

export function countExposedFaces(vol, dims) {
  const [Z, Y, X] = dims;
  const strideZ = Y * X;
  let faceCount = 0;
  let pointCount = 0;
  for (let z = 0; z < Z; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < Y; y++) {
      const yOff = zOff + y * X;
      for (let x = 0; x < X; x++) {
        const v = vol[yOff + x];
        if (v !== 1 && v !== 2) continue;
        pointCount++;
        if (x + 1 >= X || vol[yOff + x + 1] !== v) faceCount++;
        if (x - 1 < 0  || vol[yOff + x - 1] !== v) faceCount++;
        if (y + 1 >= Y || vol[yOff + X + x] !== v) faceCount++;
        if (y - 1 < 0  || vol[yOff - X + x] !== v) faceCount++;
        if (z + 1 >= Z || vol[yOff + strideZ + x] !== v) faceCount++;
        if (z - 1 < 0  || vol[yOff - strideZ + x] !== v) faceCount++;
      }
    }
  }
  return { faceCount, pointCount };
}

export function buildSurfaceMesh(vol, dims, faceCount, useUint32Indices) {
  const [Z, Y, X] = dims;
  const strideZ = Y * X;
  const at = (x, y, z) => {
    if (x < 0 || x >= X || y < 0 || y >= Y || z < 0 || z >= Z) return 0;
    return vol[z * strideZ + y * X + x];
  };

  const floatsPerVert = 6; // x, y, z, normalIdx, class, ao
  const vertsPerFace = useUint32Indices ? 4 : 6;
  const vertices = new Float32Array(faceCount * vertsPerFace * floatsPerVert);
  const indices = useUint32Indices ? new Uint32Array(faceCount * 6) : null;

  let vPtr = 0;
  let iPtr = 0;
  let vBase = 0;
  const aoCorner = [0, 0, 0, 0];

  for (let z = 0; z < Z; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < Y; y++) {
      const yOff = zOff + y * X;
      for (let x = 0; x < X; x++) {
        const v = vol[yOff + x];
        if (v !== 1 && v !== 2) continue;

        for (let f = 0; f < 6; f++) {
          const face = FACES[f];
          const nx = x + face.dir[0];
          const ny = y + face.dir[1];
          const nz = z + face.dir[2];
          if (at(nx, ny, nz) === v) continue;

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

  return { vertices, indices, faceCount, useUint32Indices };
}

export function buildPointCloud(vol, dims, pointCount) {
  const [Z, Y, X] = dims;
  const strideZ = Y * X;
  const points = new Float32Array(pointCount * 4);
  let pPtr = 0;
  for (let z = 0; z < Z; z++) {
    const zOff = z * strideZ;
    for (let y = 0; y < Y; y++) {
      const yOff = zOff + y * X;
      for (let x = 0; x < X; x++) {
        const v = vol[yOff + x];
        if (v !== 1 && v !== 2) continue;
        points[pPtr++] = x + 0.5;
        points[pPtr++] = y + 0.5;
        points[pPtr++] = z + 0.5;
        points[pPtr++] = v;
      }
    }
  }
  return points;
}

// --- Minimal 4x4 Matrix Math (column-major Float32Array) ---
export function mat4Perspective(out, fovy, aspect, near, far) {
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

export function mat4LookAt(out, eye, center, up) {
  let zx = eye[0] - center[0];
  let zy = eye[1] - center[1];
  let zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz);
  if (len > 0) { zx /= len; zy /= len; zz /= len; }

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len > 0) { xx /= len; xy /= len; xz /= len; }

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

export function mat4Multiply(out, a, b) {
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

// --- CPU Overlay Geometry Builders ---
export function buildBoundingBoxGeometry(shape, scale) {
  const [Z, Y, X] = shape;
  const hx = X * 0.5 * scale, hy = Y * 0.5 * scale, hz = Z * 0.5 * scale;
  const s = [0.27, 0.36, 0.48];
  const cx = [0.97, 0.44, 0.44];
  const cy = [0.20, 0.83, 0.60];
  const cz = [0.22, 0.74, 0.97];
  const segs = [
    [-hx, -hy, -hz, ...cx,  hx, -hy, -hz, ...cx],
    [-hx, -hy, -hz, ...cy, -hx,  hy, -hz, ...cy],
    [-hx, -hy, -hz, ...cz, -hx, -hy,  hz, ...cz],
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
  return { vertices: new Float32Array(segs.flat()), vertCount: segs.length * 2 };
}

export function buildSlabOverlayGeometry(shape, scale, meta) {
  const [Z, Y, X] = shape;
  const depth = meta.depth;
  const slabs = meta.slabs || (depth > 0 ? Math.ceil(Z / depth) : 0);
  const workers = Math.max(1, meta.workers || 1);
  if (!(depth > 0 && slabs > 1)) {
    return { quads: null, quadVertCount: 0, lines: null, lineVertCount: 0 };
  }
  const hx = X * 0.5 * scale, hy = Y * 0.5 * scale;
  const quads = [];
  const lines = [];
  for (let k = 1; k < slabs; k++) {
    const zVoxel = k * depth;
    if (zVoxel >= Z) break;
    const wz = (zVoxel - Z * 0.5) * scale;
    const c = WORKER_PALETTE[(k % workers) % WORKER_PALETTE.length];
    const p0 = [-hx, -hy, wz], p1 = [hx, -hy, wz], p2 = [hx, hy, wz], p3 = [-hx, hy, wz];
    quads.push(...p0, ...c, ...p1, ...c, ...p2, ...c, ...p0, ...c, ...p2, ...c, ...p3, ...c);
    lines.push(...p0, ...c, ...p1, ...c, ...p1, ...c, ...p2, ...c, ...p2, ...c, ...p3, ...c, ...p3, ...c, ...p0, ...c);
  }
  return {
    quads: new Float32Array(quads),
    quadVertCount: quads.length / 6,
    lines: new Float32Array(lines),
    lineVertCount: lines.length / 6,
  };
}

export function buildSlicePlaneData(axis, index, volume, shape, scale, showSpanning, showIsolated) {
  const [Z, Y, X] = shape;
  const strideZ = Y * X;
  const w = axis === 'x' ? Y : X;
  const h = axis === 'z' ? Y : Z;

  const rgba = new Uint8Array(w * h * 4);
  let ptr = 0;
  for (let row = 0; row < h; row++) {
    for (let col = 0; col < w; col++) {
      let v = 0;
      if (axis === 'z') v = volume[index * strideZ + row * X + col];
      else if (axis === 'y') v = volume[row * strideZ + index * X + col];
      else v = volume[row * strideZ + col * X + index];

      if (v === 2 && showSpanning) {
        rgba[ptr++] = 45;  rgba[ptr++] = 212; rgba[ptr++] = 191; rgba[ptr++] = 225;
      } else if (v === 1 && showIsolated) {
        rgba[ptr++] = 245; rgba[ptr++] = 158; rgba[ptr++] = 11;  rgba[ptr++] = 215;
      } else if (v === 2 || v === 1) {
        rgba[ptr++] = 18;  rgba[ptr++] = 28;  rgba[ptr++] = 44;  rgba[ptr++] = 74;
      } else {
        rgba[ptr++] = 11;  rgba[ptr++] = 20;  rgba[ptr++] = 35;  rgba[ptr++] = 82;
      }
    }
  }

  const hx = X * 0.5 * scale, hy = Y * 0.5 * scale, hz = Z * 0.5 * scale;
  let p0, p1, p2, p3;
  if (axis === 'z') {
    const wz = (index + 0.5 - Z * 0.5) * scale;
    p0 = [-hx, -hy, wz]; p1 = [hx, -hy, wz]; p2 = [hx, hy, wz]; p3 = [-hx, hy, wz];
  } else if (axis === 'y') {
    const wy = (index + 0.5 - Y * 0.5) * scale;
    p0 = [-hx, wy, -hz]; p1 = [hx, wy, -hz]; p2 = [hx, wy, hz]; p3 = [-hx, wy, hz];
  } else {
    const wx = (index + 0.5 - X * 0.5) * scale;
    p0 = [wx, -hy, -hz]; p1 = [wx, hy, -hz]; p2 = [wx, hy, hz]; p3 = [wx, -hy, hz];
  }

  const quad = new Float32Array([
    ...p0, 0, 0, ...p1, 1, 0, ...p2, 1, 1,
    ...p0, 0, 0, ...p2, 1, 1, ...p3, 0, 1,
  ]);
  const c = !showSpanning && showIsolated ? [0.96, 0.62, 0.04] : [0.18, 0.83, 0.75];
  const border = new Float32Array([
    ...p0, ...c, ...p1, ...c, ...p1, ...c, ...p2, ...c,
    ...p2, ...c, ...p3, ...c, ...p3, ...c, ...p0, ...c,
  ]);

  return { w, h, rgba, quad, border };
}
