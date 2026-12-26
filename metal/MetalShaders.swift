import CryptoKit
import Foundation
import Metal

struct VolumeParams {
    var Z: UInt32
    var Y: UInt32
    var X: UInt32
    var XY: UInt32
    var inputOffset: UInt32
}

// Compile-time tile dimensions for the tiled SIMD-ballot kernel.
// TILE_X must equal 32 (Apple Silicon SIMD width).
let kTileX = 32
let kTileY = 8
let kTileZ = 4

let metalShaderSource: String = """
#include <metal_stdlib>
using namespace metal;

constant uint INVALID_LABEL = 0xFFFFFFFFu;
constant uint TILE_X = 32u;
constant uint TILE_Y = 8u;
constant uint TILE_Z = 4u;
constant uint TILE_VOXELS = TILE_X * TILE_Y * TILE_Z;

struct VolumeParams {
    uint Z;
    uint Y;
    uint X;
    uint XY;
    uint inputOffset;
};

// stats buffer layout (5 x atomic_uint):
//   stats[0] = invalidFlag (non-zero if any input byte > 1)
//   stats[1] = foreground low 32
//   stats[2] = foreground high 32
//   stats[3] = spanning low 32
//   stats[4] = spanning high 32

inline void atomic_add_u64(device atomic_uint* pair, uint val) {
    if (val == 0u) return;
    uint old = atomic_fetch_add_explicit(&pair[0], val, memory_order_relaxed);
    if (old + val < old) {
        atomic_fetch_add_explicit(&pair[1], 1u, memory_order_relaxed);
    }
}

inline uint find_root_compress(device atomic_uint* parent, uint x) {
    uint p = atomic_load_explicit(&parent[x], memory_order_relaxed);
    while (p != x) {
        uint gp = atomic_load_explicit(&parent[p], memory_order_relaxed);
        if (gp != p) {
            atomic_fetch_min_explicit(&parent[x], gp, memory_order_relaxed);
        }
        x = gp;
        p = atomic_load_explicit(&parent[x], memory_order_relaxed);
    }
    return x;
}

inline void union_nodes(device atomic_uint* parent, uint a, uint b) {
    while (true) {
        a = find_root_compress(parent, a);
        b = find_root_compress(parent, b);
        if (a == b) return;
        if (a < b) {
            uint tmp = a;
            a = b;
            b = tmp;
        }
        uint expected = a;
        if (atomic_compare_exchange_weak_explicit(
                &parent[a], &expected, b,
                memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
        a = expected;
    }
}

// Convergent root lookup on an immutable post-stitch union-find forest.
// Compresses the starting node so subsequent threads in the same tile resolve in 1 load.
inline uint find_root_static(device atomic_uint* parent, uint start) {
    uint next = atomic_load_explicit(&parent[start], memory_order_relaxed);
    if (next == start) return start;
    uint cur = next;
    next = atomic_load_explicit(&parent[cur], memory_order_relaxed);
    while (next != cur) {
        cur = next;
        next = atomic_load_explicit(&parent[cur], memory_order_relaxed);
    }
    atomic_store_explicit(&parent[start], cur, memory_order_relaxed);
    return cur;
}

inline uint tile_find_compress(threadgroup atomic_uint* tp, uint x) {
    uint p = atomic_load_explicit(&tp[x], memory_order_relaxed);
    while (p != x) {
        uint gp = atomic_load_explicit(&tp[p], memory_order_relaxed);
        if (gp != p) {
            atomic_fetch_min_explicit(&tp[x], gp, memory_order_relaxed);
        }
        x = gp;
        p = atomic_load_explicit(&tp[x], memory_order_relaxed);
    }
    return x;
}

inline void tile_union(threadgroup atomic_uint* tp, uint a, uint b) {
    while (true) {
        a = tile_find_compress(tp, a);
        b = tile_find_compress(tp, b);
        if (a == b) return;
        if (a < b) {
            uint tmp = a;
            a = b;
            b = tmp;
        }
        uint expected = a;
        if (atomic_compare_exchange_weak_explicit(
                &tp[a], &expected, b,
                memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
        a = expected;
    }
}

// ---------------------------------------------------------------------------
// Pass 1: Tiled SIMD-Ballot + Shared-Memory 3D Union-Find
// ---------------------------------------------------------------------------
// Each (32, 8, 1) threadgroup labels a 32x8x4 tile entirely in 4 KB shared memory:
//   1a. Fused binary validation (v > 1), SIMD-ballot X-run coalescing (0 atomics).
//   1b. -Y and -Z unions with overlap-run-start deduplication (1 atomic per overlap run).
//   1c. Local flatten + single coalesced global parent[] write for pore voxels only
//       (downstream kernels guard on volume[idx] != 0, skipping 80%+ solid-rock writes).
kernel void tile_label(
    device const uchar* volume [[buffer(0)]],
    device uint* parent [[buffer(1)]],
    device atomic_uint* stats [[buffer(2)]],
    constant VolumeParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint tileParent[TILE_VOXELS];
    threadgroup uint rowMask[TILE_Z * TILE_Y];
    threadgroup uint simdAny[TILE_Y];

    const uint lx = lid.x; // 0..31 == thread_index_in_simdgroup
    const uint ly = lid.y; // 0..7
    const uint x0 = tgid.x * TILE_X;
    const uint y0 = tgid.y * TILE_Y;
    const uint z0 = tgid.z * TILE_Z;

    const uint gx = x0 + lx;
    const uint gy = y0 + ly;
    const bool xyValid = (gx < p.X) && (gy < p.Y);
    const uint baseXY = gy * p.X + gx;

    uchar poreBits = 0;
    uint rowAny = 0u;
    uint masks[TILE_Z];
    ushort runRoots[TILE_Z];
    bool anyInvalid = false;

    const device uchar* vol = volume + size_t(p.inputOffset);

    for (uint lz = 0; lz < TILE_Z; ++lz) {
        uint gz = z0 + lz;
        uchar v = 0;
        if (xyValid && gz < p.Z) {
            v = vol[gz * p.XY + baseXY];
        }
        if (v > 1) anyInvalid = true;
        bool isPore = (v != 0);
        if (isPore) poreBits |= uchar(1u << lz);

        uint mask = (uint)uint64_t(simd_ballot(isPore));
        masks[lz] = mask;
        rowAny |= mask;
        if (lx == 0) {
            rowMask[lz * TILE_Y + ly] = mask;
        }

        if (isPore) {
            uint localRow = (lz * TILE_Y + ly) * TILE_X;
            uint zerosBelow = (~mask) & ((1u << lx) - 1u);
            uint runStart = 32u - clz(zerosBelow);
            uint rRoot = localRow + runStart;
            runRoots[lz] = ushort(rRoot);
            atomic_store_explicit(&tileParent[localRow + lx], rRoot, memory_order_relaxed);
        }
    }

    if (simd_any(anyInvalid) && lx == 0) {
        atomic_store_explicit(&stats[0], 1u, memory_order_relaxed);
    }
    if (lx == 0) {
        simdAny[ly] = rowAny;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Uniformly exit early on pure-rock tiles (zero pores in all 1024 voxels)
    uint tileOr = simdAny[0] | simdAny[1] | simdAny[2] | simdAny[3]
                | simdAny[4] | simdAny[5] | simdAny[6] | simdAny[7];
    if (tileOr == 0u) return;

    // Step 1b: -Y and -Z unions inside shared memory with overlap-run-start dedup
    for (uint lz = 0; lz < TILE_Z; ++lz) {
        uint mask = masks[lz];
        if (mask == 0u) continue;
        uint myRoot = uint(runRoots[lz]);

        if (ly > 0) {
            uint prevMaskY = rowMask[lz * TILE_Y + (ly - 1u)];
            uint overlapY = mask & prevMaskY;
            uint unionY = overlapY & ~(overlapY << 1u);
            if ((unionY >> lx) & 1u) {
                uint nbIdx = (lz * TILE_Y + (ly - 1u)) * TILE_X + lx;
                tile_union(tileParent, myRoot, nbIdx);
            }
        }

        if (lz > 0) {
            uint prevMaskZ = rowMask[(lz - 1u) * TILE_Y + ly];
            uint overlapZ = mask & prevMaskZ;
            uint unionZ = overlapZ & ~(overlapZ << 1u);
            if ((unionZ >> lx) & 1u) {
                uint nbIdx = ((lz - 1u) * TILE_Y + ly) * TILE_X + lx;
                tile_union(tileParent, myRoot, nbIdx);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1c: Flatten locally and write canonical global tile root for pore voxels
    if (xyValid && poreBits != 0) {
        for (uint lz = 0; lz < TILE_Z; ++lz) {
            uint gz = z0 + lz;
            if (gz >= p.Z) break;
            if ((poreBits >> lz) & 1u) {
                uint gIdx = gz * p.XY + baseXY;
                uint r = uint(runRoots[lz]);
                uint next = atomic_load_explicit(&tileParent[r], memory_order_relaxed);
                while (next != r) {
                    r = next;
                    next = atomic_load_explicit(&tileParent[r], memory_order_relaxed);
                }
                uint lrx = r & 31u;
                uint lry = (r >> 5u) & 7u;
                uint lrz = r >> 8u;
                parent[gIdx] = (z0 + lrz) * p.XY + (y0 + lry) * p.X + (x0 + lrx);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Concurrent Boundary-Only Global Stitch (volume-guarded + SIMD dedup)
// ---------------------------------------------------------------------------

inline void stitch_pair(
    device const uchar* volume,
    device atomic_uint* parent,
    constant VolumeParams& p,
    bool inBounds,
    uint idx,
    uint nbOffset,
    uint lane
) {
    uint rA = INVALID_LABEL;
    uint rB = INVALID_LABEL;
    if (inBounds) {
        const device uchar* vol = volume + size_t(p.inputOffset);
        if (vol[idx] != 0 && vol[idx - nbOffset] != 0) {
            rA = atomic_load_explicit(&parent[idx], memory_order_relaxed);
            rB = atomic_load_explicit(&parent[idx - nbOffset], memory_order_relaxed);
        }
    }
    bool active = (rA != INVALID_LABEL && rB != INVALID_LABEL && rA != rB);
    uint prevRA = simd_shuffle_up(rA, 1);
    uint prevRB = simd_shuffle_up(rB, 1);

    if (active && !(lane > 0 && prevRA == rA && prevRB == rB)) {
        union_nodes(parent, rA, rB);
    }
}

// Stitch Y tile boundaries (y = (tgid.y + 1) * TILE_Y vs y - 1)
// Threadgroup: (32, 1, 8), Grid TG: ((X+31)/32, (Y-1)/TILE_Y, (Z+7)/8)
kernel void stitch_y(
    device const uchar* volume [[buffer(0)]],
    device atomic_uint* parent [[buffer(1)]],
    constant VolumeParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint gx = tgid.x * 32u + lid.x;
    uint gy = (tgid.y + 1u) * TILE_Y;
    uint gz = tgid.z * 8u + lid.z;
    bool inBounds = (gx < p.X && gy < p.Y && gz < p.Z);
    uint idx = inBounds ? (gz * p.XY + gy * p.X + gx) : 0u;
    stitch_pair(volume, parent, p, inBounds, idx, p.X, lid.x);
}

// Stitch Z tile boundaries (z = (tgid.z + 1) * TILE_Z vs z - 1)
// Threadgroup: (32, 8, 1), Grid TG: ((X+31)/32, (Y+7)/8, (Z-1)/TILE_Z)
kernel void stitch_z(
    device const uchar* volume [[buffer(0)]],
    device atomic_uint* parent [[buffer(1)]],
    constant VolumeParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint gx = tgid.x * 32u + lid.x;
    uint gy = tgid.y * 8u + lid.y;
    uint gz = (tgid.z + 1u) * TILE_Z;
    bool inBounds = (gx < p.X && gy < p.Y && gz < p.Z);
    uint idx = inBounds ? (gz * p.XY + gy * p.X + gx) : 0u;
    stitch_pair(volume, parent, p, inBounds, idx, p.XY, lid.x);
}

// Stitch X tile boundaries (x = (tgid.x + 1) * TILE_X vs x - 1)
// lid.x maps along Y for SIMD deduplication along Y.
// Threadgroup: (32, 8, 1), Grid TG: ((X-1)/TILE_X, (Y+31)/32, (Z+7)/8)
kernel void stitch_x(
    device const uchar* volume [[buffer(0)]],
    device atomic_uint* parent [[buffer(1)]],
    constant VolumeParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint gx = (tgid.x + 1u) * TILE_X;
    uint gy = tgid.y * 32u + lid.x;
    uint gz = tgid.z * 8u + lid.y;
    bool inBounds = (gx < p.X && gy < p.Y && gz < p.Z);
    uint idx = inBounds ? (gz * p.XY + gy * p.X + gx) : 0u;
    stitch_pair(volume, parent, p, inBounds, idx, 1u, lid.x);
}

// ---------------------------------------------------------------------------
// Pass 3: Face marking, face extraction, and spanning-root seeding
// ---------------------------------------------------------------------------

// Whole-volume face marking with non-atomic bit-test guard before atomic_fetch_or.
kernel void mark_faces(
    device const uchar* volume [[buffer(0)]],
    device atomic_uint* parent [[buffer(1)]],
    device atomic_uint* flags [[buffer(2)]],
    constant VolumeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.X || gid.y >= p.Y) return;
    const device uchar* vol = volume + size_t(p.inputOffset);
    uint xyIdx = gid.y * p.X + gid.x;

    if (vol[xyIdx] != 0) {
        uint rTop = atomic_load_explicit(&parent[xyIdx], memory_order_relaxed);
        uint root = find_root_static(parent, rTop);
        uint word = root >> 4u;
        uint bit = 1u << ((root & 15u) * 2u);
        if ((atomic_load_explicit(&flags[word], memory_order_relaxed) & bit) == 0u) {
            atomic_fetch_or_explicit(&flags[word], bit, memory_order_relaxed);
        }
    }

    uint botIdx = (p.Z - 1u) * p.XY + xyIdx;
    if (vol[botIdx] != 0) {
        uint rBot = atomic_load_explicit(&parent[botIdx], memory_order_relaxed);
        uint root = find_root_static(parent, rBot);
        uint word = root >> 4u;
        uint bit = 2u << ((root & 15u) * 2u);
        if ((atomic_load_explicit(&flags[word], memory_order_relaxed) & bit) == 0u) {
            atomic_fetch_or_explicit(&flags[word], bit, memory_order_relaxed);
        }
    }
}

// Slabbed mode Pass 1: extract canonical local roots on z=0 and z=Z-1 faces.
kernel void extract_faces(
    device const uchar* volume [[buffer(0)]],
    device atomic_uint* parent [[buffer(1)]],
    device uint* topFace [[buffer(2)]],
    device uint* botFace [[buffer(3)]],
    constant VolumeParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.X || gid.y >= p.Y) return;
    const device uchar* vol = volume + size_t(p.inputOffset);
    uint xyIdx = gid.y * p.X + gid.x;

    if (vol[xyIdx] != 0) {
        uint rTop = atomic_load_explicit(&parent[xyIdx], memory_order_relaxed);
        topFace[xyIdx] = find_root_static(parent, rTop);
    } else {
        topFace[xyIdx] = INVALID_LABEL;
    }

    uint botIdx = (p.Z - 1u) * p.XY + xyIdx;
    if (vol[botIdx] != 0) {
        uint rBot = atomic_load_explicit(&parent[botIdx], memory_order_relaxed);
        botFace[xyIdx] = find_root_static(parent, rBot);
    } else {
        botFace[xyIdx] = INVALID_LABEL;
    }
}

// Slabbed mode Pass 2: mark the known spanning canonical local roots in flags (bits = 3).
kernel void mark_spanning_roots(
    device const uint* roots [[buffer(0)]],
    device atomic_uint* flags [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uint root = roots[gid];
    uint word = root >> 4u;
    uint bits = 3u << ((root & 15u) * 2u);
    atomic_fetch_or_explicit(&flags[word], bits, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Pass 4: Fused flatten-free classify + GPU (foreground, spanning) reduction
// ---------------------------------------------------------------------------
// Volume-guarded (skips parent[] loads on rock voxels), 1-entry register cache
// (lastR -> lastOut), path-compresses tile roots on first visit, and reduces
// (foreground, spanning) via simd_sum + threadgroup reduction into stats[1..4].
kernel void classify_output(
    device const uchar* volume [[buffer(0)]],
    device atomic_uint* parent [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device uchar* output [[buffer(3)]],
    device atomic_uint* stats [[buffer(4)]],
    constant VolumeParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    const uint lx = lid.x;
    const uint ly = lid.y;
    const uint gx = tgid.x * 32u + lx;
    const uint gy = tgid.y * 8u + ly;
    const uint z0 = tgid.z * TILE_Z;
    const bool xyValid = (gx < p.X) && (gy < p.Y);
    const uint baseXY = gy * p.X + gx;

    uint myFg = 0u;
    uint mySp = 0u;
    uint lastR = INVALID_LABEL;
    uchar lastOut = 0;

    if (xyValid) {
        const device uchar* vol = volume + size_t(p.inputOffset);
        for (uint lz = 0; lz < TILE_Z; ++lz) {
            uint gz = z0 + lz;
            if (gz >= p.Z) break;
            uint gIdx = gz * p.XY + baseXY;
            uchar outVal = 0;
            if (vol[gIdx] != 0) {
                uint r = atomic_load_explicit(&parent[gIdx], memory_order_relaxed);
                if (r == lastR) {
                    outVal = lastOut;
                } else {
                    uint root = find_root_static(parent, r);
                    uint word = flags[root >> 4u];
                    uint shift = (root & 15u) * 2u;
                    uint f = (word >> shift) & 3u;
                    outVal = (f == 3u) ? 2 : 1;
                    lastR = r;
                    lastOut = outVal;
                }
                myFg += 1u;
                mySp += (outVal == 2) ? 1u : 0u;
            }
            output[gIdx] = outVal;
        }
    }

    uint simdFg = simd_sum(myFg);
    uint simdSp = simd_sum(mySp);
    threadgroup uint tgFg[8];
    threadgroup uint tgSp[8];
    if (lx == 0) {
        tgFg[ly] = simdFg;
        tgSp[ly] = simdSp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ly == 0) {
        uint f = (lx < 8) ? tgFg[lx] : 0u;
        uint s = (lx < 8) ? tgSp[lx] : 0u;
        uint totFg = simd_sum(f);
        uint totSp = simd_sum(s);
        if (lx == 0) {
            atomic_add_u64(&stats[1], totFg);
            atomic_add_u64(&stats[3], totSp);
        }
    }
}
"""

struct MetalPipelines {
    let tileLabel: MTLComputePipelineState
    let stitchY: MTLComputePipelineState
    let stitchZ: MTLComputePipelineState
    let stitchX: MTLComputePipelineState
    let markFaces: MTLComputePipelineState
    let extractFaces: MTLComputePipelineState
    let markSpanningRoots: MTLComputePipelineState
    let classifyOutput: MTLComputePipelineState
    let h6TileLabel: MTLComputePipelineState
    let h6StitchY: MTLComputePipelineState
    let h6StitchZ: MTLComputePipelineState
    let h6StitchX: MTLComputePipelineState
    let h6StitchMulti: MTLComputePipelineState
    let h6MarkFaces: MTLComputePipelineState
    let h6MarkTileRoots: MTLComputePipelineState
    let h6ClassifyBit: MTLComputePipelineState
    let h6PackU8ToBit: MTLComputePipelineState
    let h6ClassifyU8: MTLComputePipelineState
}

private func computeCacheKey(deviceName: String, source: String) -> String {
    let osVer = ProcessInfo.processInfo.operatingSystemVersionString
    let payload = "v3|\(deviceName)|\(osVer)|\(source)"
    let digest = SHA256.hash(data: Data(payload.utf8))
    return digest.prefix(8).map { String(format: "%02x", $0) }.joined()
}

private func resolveBinaryArchiveURL(cacheKey: String) -> URL? {
    let fm = FileManager.default
    let filename = "metal_\(cacheKey).metallib"

    var candidateDirs: [URL] = []
    if let envDir = ProcessInfo.processInfo.environment["PORE_METAL_CACHE_DIR"], !envDir.isEmpty {
        candidateDirs.append(URL(fileURLWithPath: envDir, isDirectory: true))
    } else {
        if let home = ProcessInfo.processInfo.environment["HOME"], !home.isEmpty {
            candidateDirs.append(
                URL(fileURLWithPath: home, isDirectory: true)
                    .appendingPathComponent(".cache/porepath", isDirectory: true)
            )
        }
        candidateDirs.append(
            URL(fileURLWithPath: "/tmp", isDirectory: true)
                .appendingPathComponent("porepath_cache_\(getuid())", isDirectory: true)
        )
    }

    for dir in candidateDirs {
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            if fm.isWritableFile(atPath: dir.path) {
                return dir.appendingPathComponent(filename)
            }
        } catch {
            continue
        }
    }
    return nil
}

func buildMetalPipelines(device: MTLDevice) throws -> MetalPipelines {
    let combinedSource = metalShaderSource + "\n" + h6ShaderSource
    let library = try device.makeLibrary(source: combinedSource, options: nil)
    let cacheKey = computeCacheKey(deviceName: device.name, source: combinedSource)
    let archiveURL = resolveBinaryArchiveURL(cacheKey: cacheKey)

    let kernelNames = [
        "tile_label",
        "stitch_y",
        "stitch_z",
        "stitch_x",
        "mark_faces",
        "extract_faces",
        "mark_spanning_roots",
        "classify_output",
        "h6_tile_label",
        "h6_stitch_y",
        "h6_stitch_z",
        "h6_stitch_x",
        "h6_stitch_multi",
        "h6_mark_faces",
        "h6_mark_tile_roots",
        "h6_classify_bit",
        "h6_pack_u8_to_bit",
        "h6_classify_u8",
    ]

    var loadedArchive: MTLBinaryArchive? = nil
    if let url = archiveURL, FileManager.default.fileExists(atPath: url.path) {
        let desc = MTLBinaryArchiveDescriptor()
        desc.url = url
        loadedArchive = try? device.makeBinaryArchive(descriptor: desc)
    }

    var descriptors: [String: MTLComputePipelineDescriptor] = [:]
    var psos: [String: MTLComputePipelineState] = [:]
    var cacheMiss = (loadedArchive == nil)

    for name in kernelNames {
        guard let fn = library.makeFunction(name: name) else {
            throw PoreMetalError.runtime("Missing Metal kernel function '\(name)'")
        }
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = fn
        if let arch = loadedArchive {
            desc.binaryArchives = [arch]
        }
        descriptors[name] = desc

        if loadedArchive != nil {
            if let pso = try? device.makeComputePipelineState(
                descriptor: desc, options: .failOnBinaryArchiveMiss, reflection: nil
            ) {
                psos[name] = pso
                continue
            }
            cacheMiss = true
        }
        psos[name] = try device.makeComputePipelineState(descriptor: desc, options: [], reflection: nil)
    }

    if cacheMiss, let url = archiveURL {
        let outDesc = MTLBinaryArchiveDescriptor()
        if let outArch = try? device.makeBinaryArchive(descriptor: outDesc) {
            var allAdded = true
            for name in kernelNames {
                if let d = descriptors[name] {
                    do {
                        try outArch.addComputePipelineFunctions(descriptor: d)
                    } catch {
                        allAdded = false
                        break
                    }
                }
            }
            if allAdded {
                let tmpURL = url.deletingLastPathComponent()
                    .appendingPathComponent(".\(url.lastPathComponent).tmp.\(getpid())")
                if (try? outArch.serialize(to: tmpURL)) != nil {
                    _ = rename(tmpURL.path, url.path)
                    try? FileManager.default.removeItem(at: tmpURL)
                }
            }
        }
    }

    return MetalPipelines(
        tileLabel: psos["tile_label"]!,
        stitchY: psos["stitch_y"]!,
        stitchZ: psos["stitch_z"]!,
        stitchX: psos["stitch_x"]!,
        markFaces: psos["mark_faces"]!,
        extractFaces: psos["extract_faces"]!,
        markSpanningRoots: psos["mark_spanning_roots"]!,
        classifyOutput: psos["classify_output"]!,
        h6TileLabel: psos["h6_tile_label"]!,
        h6StitchY: psos["h6_stitch_y"]!,
        h6StitchZ: psos["h6_stitch_z"]!,
        h6StitchX: psos["h6_stitch_x"]!,
        h6StitchMulti: psos["h6_stitch_multi"]!,
        h6MarkFaces: psos["h6_mark_faces"]!,
        h6MarkTileRoots: psos["h6_mark_tile_roots"]!,
        h6ClassifyBit: psos["h6_classify_bit"]!,
        h6PackU8ToBit: psos["h6_pack_u8_to_bit"]!,
        h6ClassifyU8: psos["h6_classify_u8"]!
    )
}
