import Foundation

struct H6Params {
    var Z, Y, X, W32: UInt32
    var BZ, BY, BX, BXY: UInt32
    var numBlocks, extraCap, tileRootsCap, bzStart: UInt32
    var lastMaskLo, lastMaskHi, W64, bzEnd: UInt32
}

let kH6TileX = 32
let kH6TileY = 8
let kH6TileZ = 2

let h6ShaderSource: String = """
// ===========================================================================
// Exact 6-Connected Hybrid 2x2x2 Block Union-Find (H6-BUF)
// ===========================================================================
// ufParent[b] encoding (for numBlocks + extraCap < 2^31):
//   bit 31 == 1: multi-comp block (k >= 2), bits 0..30 = slot in ufParent[numBlocks..]
//   bit 31 == 0: k == 1 block or extra slot node, bits 0..30 = parent node index
//
// Cache-line-padded stats[] layout (128B stride = 32 uints per counter):
//   stats[0]        = invalidFlag (u8 > 1)
//   stats[32..33]   = foreground (u64)
//   stats[64..65]   = spanning (u64)
//   stats[96]       = extraCount (claimed extra slots for k >= 2 blocks)
//   stats[128]      = multiCount (k >= 2 blocks recorded in multiBlocks[])
//   stats[160]      = tileRootsCount (k == 1 tile roots recorded in tileRoots[])

constant uint H6_MULTI_BIT   = 0x80000000u;
constant uint H6_NODE_MASK   = 0x7FFFFFFFu;
constant uint H6_STAT_FG     = 32u;
constant uint H6_STAT_SP     = 64u;
constant uint H6_STAT_EXTRA  = 96u;
constant uint H6_STAT_MULTI  = 128u;
constant uint H6_STAT_TROOTS = 160u;

constant uint H6_BTILE_X = 32u;
constant uint H6_BTILE_Y = 8u;
constant uint H6_BTILE_Z = 2u;
constant uint H6_BTILE_BLOCKS = H6_BTILE_X * H6_BTILE_Y * H6_BTILE_Z;

struct H6Params {
    uint Z, Y, X, W32;
    uint BZ, BY, BX, BXY;
    uint numBlocks, extraCap, tileRootsCap, bzStart;
    uint lastMaskLo, lastMaskHi, W64, bzEnd;
};

// Number of 6-connected components (0..4) for each 8-bit 2x2x2 block pattern
// where bit = (lz << 2) | (ly << 1) | lx.
constant uchar H6_LUT_NCOMP[256] = {
    0,1,1,1,1,1,2,1,1,2,1,1,1,1,1,1, 1,1,2,1,2,1,3,1,2,2,2,1,2,1,2,1,
    1,2,1,1,2,2,2,1,2,3,1,1,2,2,1,1, 1,1,1,1,2,1,2,1,2,2,1,1,2,1,1,1,
    1,2,2,2,1,1,2,1,2,3,2,2,1,1,1,1, 1,1,2,1,1,1,2,1,2,2,2,1,1,1,1,1,
    2,3,2,2,2,2,2,1,3,4,2,2,2,2,1,1, 1,1,1,1,1,1,1,1,2,2,1,1,1,1,1,1,
    1,2,2,2,2,2,3,2,1,2,1,1,1,1,1,1, 2,2,3,2,3,2,4,2,2,2,2,1,2,1,2,1,
    1,2,1,1,2,2,2,1,1,2,1,1,1,1,1,1, 1,1,1,1,2,1,2,1,1,1,1,1,1,1,1,1,
    1,2,2,2,1,1,2,1,1,2,1,1,1,1,1,1, 1,1,2,1,1,1,2,1,1,1,1,1,1,1,1,1,
    1,2,1,1,1,1,1,1,1,2,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
};

// 8 x 2-bit local component IDs (0..3) for each voxel 0..7 in pattern m.
constant ushort H6_LUT_COMP_MAP[256] = {
    0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0010u,0x0000u, 0x0000u,0x0040u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x0000u,0x0100u,0x0000u,0x0100u,0x0000u,0x0210u,0x0000u, 0x0100u,0x0040u,0x0100u,0x0000u,0x0100u,0x0000u,0x0100u,0x0000u,
    0x0000u,0x0400u,0x0000u,0x0000u,0x0400u,0x0400u,0x0010u,0x0000u, 0x0400u,0x0840u,0x0000u,0x0000u,0x0400u,0x0400u,0x0000u,0x0000u,
    0x0000u,0x0000u,0x0000u,0x0000u,0x0500u,0x0000u,0x0010u,0x0000u, 0x0500u,0x0040u,0x0000u,0x0000u,0x0500u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x1000u,0x1000u,0x1000u,0x0000u,0x0000u,0x1010u,0x0000u, 0x1000u,0x2040u,0x1000u,0x1000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x0000u,0x1100u,0x0000u,0x0000u,0x0000u,0x1110u,0x0000u, 0x1100u,0x0040u,0x1100u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x1000u,0x2400u,0x1000u,0x1000u,0x0400u,0x0400u,0x1010u,0x0000u, 0x2400u,0x3840u,0x1000u,0x1000u,0x0400u,0x0400u,0x0000u,0x0000u,
    0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u, 0x1500u,0x0040u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x8010u,0x4000u, 0x0000u,0x4040u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x4000u,0x4000u,0x8100u,0x4000u,0x8100u,0x4000u,0xc210u,0x4000u, 0x0100u,0x4040u,0x0100u,0x0000u,0x0100u,0x0000u,0x0100u,0x0000u,
    0x0000u,0x4400u,0x0000u,0x0000u,0x4400u,0x4400u,0x0010u,0x0000u, 0x0000u,0x4440u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x0000u,0x0000u,0x0000u,0x4500u,0x0000u,0x0010u,0x0000u, 0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x5000u,0x5000u,0x5000u,0x0000u,0x0000u,0x5010u,0x0000u, 0x0000u,0x5040u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x0000u,0x5100u,0x0000u,0x0000u,0x0000u,0x5110u,0x0000u, 0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x5400u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u, 0x0000u,0x5440u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
    0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u, 0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,0x0000u,
};

inline uint h6_word32_mask(uint w32, constant H6Params& p) {
    if (w32 + 2u == p.W32) return p.lastMaskLo;
    if (w32 + 1u == p.W32) return p.lastMaskHi;
    return 0xFFFFFFFFu;
}

inline uint h6_load_word32(
    device const uint* bits,
    uint z, uint y, uint w32, uint mask32,
    constant H6Params& p
) {
    if (z >= p.Z || y >= p.Y) return 0u;
    return bits[(z * p.Y + y) * p.W32 + w32] & mask32;
}

inline uint h6_extract_mask32(uint w00, uint w01, uint w10, uint w11, uint shift) {
    return ((w00 >> shift) & 3u)
         | (((w01 >> shift) & 3u) << 2u)
         | (((w10 >> shift) & 3u) << 4u)
         | (((w11 >> shift) & 3u) << 6u);
}

inline uint h6_load_block_mask(
    device const uint* bits,
    uint bz, uint by, uint bx,
    constant H6Params& p
) {
    uint z0 = bz * 2u;
    uint y0 = by * 2u;
    uint w32 = bx >> 4u;
    uint shift = (bx & 15u) * 2u;
    uint m32 = h6_word32_mask(w32, p);
    uint w00 = h6_load_word32(bits, z0,      y0,      w32, m32, p);
    uint w01 = h6_load_word32(bits, z0,      y0 + 1u, w32, m32, p);
    uint w10 = h6_load_word32(bits, z0 + 1u, y0,      w32, m32, p);
    uint w11 = h6_load_word32(bits, z0 + 1u, y0 + 1u, w32, m32, p);
    return h6_extract_mask32(w00, w01, w10, w11, shift);
}

inline uint find_root_ro(device const uint* parent, uint start) {
    uint cur = start;
    uint next = parent[cur];
    while (next != cur) {
        cur = next;
        next = parent[cur];
    }
    return cur;
}

inline uint h6_spread16(uint x) {
    uint v = x & 0xFFFFu;
    v = (v | (v << 8u)) & 0x00FF00FFu;
    v = (v | (v << 4u)) & 0x0F0F0F0Fu;
    v = (v | (v << 2u)) & 0x33333333u;
    v = (v | (v << 1u)) & 0x55555555u;
    return v;
}

inline uint h6_pack_row32(uint spanMask, uint bitShift, uint lx) {
    uint e = uint(uint64_t(simd_ballot(((spanMask >> bitShift) & 1u) != 0u)));
    uint o = uint(uint64_t(simd_ballot(((spanMask >> (bitShift + 1u)) & 1u) != 0u)));
    if ((lx & 15u) != 0u) return 0u;
    uint sh = lx & 16u;
    return h6_spread16(e >> sh) | (h6_spread16(o >> sh) << 1u);
}

inline uint h6_block_span_mask(
    uint mask,
    uint b,
    bool fastTileSpan,
    device const uint* ufParent,
    device const uint* flags,
    device const uint* spanBits,
    thread uint& lastR,
    thread bool& lastSpan
) {
    uint v = ufParent[b];
    if ((v & H6_MULTI_BIT) == 0u) {
        bool isSpan;
        if (v == lastR) {
            isSpan = lastSpan;
        } else {
            if (fastTileSpan) {
                isSpan = ((spanBits[v >> 5u] >> (v & 31u)) & 1u) != 0u;
            } else {
                uint root = find_root_ro(ufParent, v);
                isSpan = (((flags[root >> 4u] >> ((root & 15u) * 2u)) & 3u) == 3u);
            }
            lastR = v;
            lastSpan = isSpan;
        }
        return isSpan ? mask : 0u;
    }

    uint slot = v & H6_NODE_MASK;
    uint k = uint(H6_LUT_NCOMP[mask]);
    uint compSpan = 0u;
    for (uint c = 0u; c < k; ++c) {
        uint root = find_root_ro(ufParent, slot + c);
        if (((flags[root >> 4u] >> ((root & 15u) * 2u)) & 3u) == 3u) {
            compSpan |= (1u << c);
        }
    }
    if (compSpan == 0u) return 0u;
    uint spanMask = 0u;
    ushort cmap = H6_LUT_COMP_MAP[mask];
    uint m = mask;
    while (m != 0u) {
        uint bit = ctz(m);
        m &= m - 1u;
        uint c = (uint(cmap) >> (bit * 2u)) & 3u;
        if ((compSpan >> c) & 1u) spanMask |= (1u << bit);
    }
    return spanMask;
}

inline void h6_reduce_stats(
    uint myFg, uint mySp, uint lx, uint ly,
    threadgroup uint* tgFg, threadgroup uint* tgSp,
    device atomic_uint* stats
) {
    uint simdFg = simd_sum(myFg);
    uint simdSp = simd_sum(mySp);
    if (lx == 0u) {
        tgFg[ly] = simdFg;
        tgSp[ly] = simdSp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ly == 0u) {
        uint f = (lx < 8u) ? tgFg[lx] : 0u;
        uint s = (lx < 8u) ? tgSp[lx] : 0u;
        uint totFg = simd_sum(f);
        uint totSp = simd_sum(s);
        if (lx == 0u) {
            if (totFg != 0u) atomic_add_u64(&stats[H6_STAT_FG], totFg);
            if (totSp != 0u) atomic_add_u64(&stats[H6_STAT_SP], totSp);
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 1: Fused Tiled 32x8x2 Block-UF (2.6 KB TG mem, 32-bit native ALU)
// ---------------------------------------------------------------------------
kernel void h6_tile_label(
    device const uint* bits [[buffer(0)]],
    device uint* ufParent [[buffer(1)]],
    device uint* multiBlocks [[buffer(2)]],
    device uint* tileRoots [[buffer(3)]],
    device atomic_uint* stats [[buffer(4)]],
    constant H6Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint tileParent[H6_BTILE_BLOCKS];
    threadgroup uchar tileMask[H6_BTILE_BLOCKS];
    threadgroup uint rowLinkMask[H6_BTILE_Z * H6_BTILE_Y];
    threadgroup uint tileAny[H6_BTILE_Y];

    const uint lx = lid.x;
    const uint ly = lid.y;
    const uint w64 = tgid.x;
    const uint w32 = w64 * 2u + (lx >> 4u);
    const uint shift = (lx & 15u) * 2u;
    const uint m32 = h6_word32_mask(w32, p);

    const uint bx0 = w64 * H6_BTILE_X;
    const uint by0 = tgid.y * H6_BTILE_Y;
    const uint bz0 = tgid.z * H6_BTILE_Z;
    const uint bx = bx0 + lx;
    const uint by = by0 + ly;
    const uint y0 = by * 2u;
    const bool xyValid = (bx < p.BX) && (by < p.BY);

    uchar myMasks[H6_BTILE_Z];
    ushort myRunRoots[H6_BTILE_Z];
    uint myLinkMasks[H6_BTILE_Z];
    uint rowAny = 0u;

    for (uint lbz = 0u; lbz < H6_BTILE_Z; ++lbz) {
        uint bz = bz0 + lbz;
        uint localIdx = (lbz * H6_BTILE_Y + ly) * H6_BTILE_X + lx;
        uint w00 = 0u, w01 = 0u, w10 = 0u, w11 = 0u;
        if (bz < p.BZ && by < p.BY) {
            uint z0 = bz * 2u;
            w00 = h6_load_word32(bits, z0,      y0,      w32, m32, p);
            w01 = h6_load_word32(bits, z0,      y0 + 1u, w32, m32, p);
            w10 = h6_load_word32(bits, z0 + 1u, y0,      w32, m32, p);
            w11 = h6_load_word32(bits, z0 + 1u, y0 + 1u, w32, m32, p);
        }
        if (simd_all((w00 | w01 | w10 | w11) == 0u)) {
            myMasks[lbz] = 0;
            myRunRoots[lbz] = 0xFFFFu;
            myLinkMasks[lbz] = 0u;
            tileMask[localIdx] = 0;
            if (lx == 0u) rowLinkMask[lbz * H6_BTILE_Y + ly] = 0u;
            continue;
        }

        uint mask = xyValid ? h6_extract_mask32(w00, w01, w10, w11, shift) : 0u;
        uint k = uint(H6_LUT_NCOMP[mask]);
        uchar singleMask = (k == 1u) ? uchar(mask) : 0;
        myMasks[lbz] = singleMask;
        tileMask[localIdx] = singleMask;
        rowAny |= uint(singleMask);

        uint mLeft = simd_shuffle_up(uint(singleMask), 1);
        bool linkLeft = (lx > 0u) && (singleMask != 0) && (mLeft != 0u)
                     && (((uint(singleMask) & 0x55u) & ((mLeft & 0xAAu) >> 1u)) != 0u);
        uint linkMask = uint(uint64_t(simd_ballot(linkLeft)));
        myLinkMasks[lbz] = linkMask;
        if (lx == 0u) rowLinkMask[lbz * H6_BTILE_Y + ly] = linkMask;

        if (k == 1u) {
            uint runStart = 31u - clz((~linkMask) & (0xFFFFFFFFu >> (31u - lx)));
            uint rRoot = (lbz * H6_BTILE_Y + ly) * H6_BTILE_X + runStart;
            myRunRoots[lbz] = ushort(rRoot);
            atomic_store_explicit(&tileParent[localIdx], rRoot, memory_order_relaxed);
        } else {
            myRunRoots[lbz] = 0xFFFFu;
            if (k >= 2u) {
                uint rel = atomic_fetch_add_explicit(&stats[H6_STAT_EXTRA], k, memory_order_relaxed);
                if (rel <= p.extraCap && k <= p.extraCap - rel) {
                    uint slot = p.numBlocks + rel;
                    uint b = bz * p.BXY + by * p.BX + bx;
                    ufParent[b] = H6_MULTI_BIT | slot;
                    for (uint c = 0u; c < k; ++c) {
                        ufParent[slot + c] = slot + c;
                    }
                    uint mIdx = atomic_fetch_add_explicit(&stats[H6_STAT_MULTI], 1u, memory_order_relaxed);
                    multiBlocks[mIdx] = b;
                }
            }
        }
    }

    uint simdOr = simd_or(rowAny);
    if (lx == 0u) tileAny[ly] = simdOr;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tileOr = tileAny[0] | tileAny[1] | tileAny[2] | tileAny[3]
                | tileAny[4] | tileAny[5] | tileAny[6] | tileAny[7];
    if (tileOr == 0u) return;

    // Step 1b: -Y and -Z unions in shared memory between k==1 blocks
    for (uint lbz = 0u; lbz < H6_BTILE_Z; ++lbz) {
        uint mask = uint(myMasks[lbz]);
        uint myRoot = uint(myRunRoots[lbz]);
        uint linkCur = myLinkMasks[lbz];

        if (ly > 0u) {
            uint nbLocal = (lbz * H6_BTILE_Y + (ly - 1u)) * H6_BTILE_X + lx;
            uint mUp = uint(tileMask[nbLocal]);
            bool tY = (mask != 0u) && (mUp != 0u) && (((mask & 0x33u) & ((mUp & 0xCCu) >> 2u)) != 0u);
            uint tYMask = uint(uint64_t(simd_ballot(tY)));
            uint fireY = tYMask & ~((tYMask << 1u) & linkCur & rowLinkMask[lbz * H6_BTILE_Y + (ly - 1u)]);
            if ((fireY >> lx) & 1u) tile_union(tileParent, myRoot, nbLocal);
        }

        if (lbz > 0u) {
            uint nbLocal = ly * H6_BTILE_X + lx;
            uint mBack = uint(tileMask[nbLocal]);
            bool tZ = (mask != 0u) && (mBack != 0u) && (((mask & 0x0Fu) & ((mBack & 0xF0u) >> 4u)) != 0u);
            uint tZMask = uint(uint64_t(simd_ballot(tZ)));
            uint fireZ = tZMask & ~((tZMask << 1u) & linkCur & rowLinkMask[ly]);
            if ((fireZ >> lx) & 1u) tile_union(tileParent, myRoot, nbLocal);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1c: Flatten locally, write canonical global tile roots, SIMD-batched tileRoots[]
    for (uint lbz = 0u; lbz < H6_BTILE_Z; ++lbz) {
        uint localIdx = (lbz * H6_BTILE_Y + ly) * H6_BTILE_X + lx;
        bool isRoot = false;
        uint gRoot = 0u;
        if (myMasks[lbz] != 0) {
            uint r = uint(myRunRoots[lbz]);
            uint next = atomic_load_explicit(&tileParent[r], memory_order_relaxed);
            while (next != r) {
                r = next;
                next = atomic_load_explicit(&tileParent[r], memory_order_relaxed);
            }
            gRoot = (bz0 + (r >> 8u)) * p.BXY + (by0 + ((r >> 5u) & 7u)) * p.BX + (bx0 + (r & 31u));
            ufParent[(bz0 + lbz) * p.BXY + by * p.BX + bx] = gRoot;
            isRoot = (r == localIdx);
        }
        uint rootBallot = uint(uint64_t(simd_ballot(isRoot)));
        if (rootBallot != 0u) {
            uint baseTr = 0u;
            if (lx == 0u) {
                baseTr = atomic_fetch_add_explicit(&stats[H6_STAT_TROOTS], popcount(rootBallot), memory_order_relaxed);
            }
            baseTr = simd_broadcast_first(baseTr);
            if (isRoot) {
                uint trIdx = baseTr + popcount(rootBallot & ((1u << lx) - 1u));
                if (trIdx < p.tileRootsCap) tileRoots[trIdx] = gRoot;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Seam Stitch (k==1 fast path) + Sparse Multi-Comp Stitch
// ---------------------------------------------------------------------------
inline void h6_seam_union_simd(
    device atomic_uint* ufParent, uint bCur, uint bNbr, bool active, uint lane
) {
    uint rA = INVALID_LABEL;
    uint rB = INVALID_LABEL;
    if (active) {
        uint pCur = atomic_load_explicit(&ufParent[bCur], memory_order_relaxed);
        uint pNbr = atomic_load_explicit(&ufParent[bNbr], memory_order_relaxed);
        if (((pCur | pNbr) & H6_MULTI_BIT) == 0u) {
            rA = pCur;
            rB = pNbr;
        }
    }
    uint prevRA = simd_shuffle_up(rA, 1);
    uint prevRB = simd_shuffle_up(rB, 1);
    if (rA != INVALID_LABEL && rA != rB && !(lane > 0u && prevRA == rA && prevRB == rB)) {
        union_nodes(ufParent, rA, rB);
    }
}

kernel void h6_stitch_y(
    device const uint* bits [[buffer(0)]],
    device atomic_uint* ufParent [[buffer(1)]],
    device atomic_uint* stats [[buffer(2)]],
    constant H6Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;

    const uint lx = lid.x;
    const uint w64 = tgid.x;
    const uint w32 = w64 * 2u + (lx >> 4u);
    const uint shift = (lx & 15u) * 2u;
    const uint m32 = h6_word32_mask(w32, p);
    const uint bx = w64 * H6_BTILE_X + lx;
    const uint by = (tgid.y + 1u) * H6_BTILE_Y;
    const uint bz = tgid.z * 8u + lid.z;
    if (by >= p.BY || bz >= p.BZ) return;

    const uint yCur = by * 2u;
    const uint z0 = bz * 2u;
    uint t0 = h6_load_word32(bits, z0,      yCur, w32, m32, p) & h6_load_word32(bits, z0,      yCur - 1u, w32, m32, p);
    uint t1 = h6_load_word32(bits, z0 + 1u, yCur, w32, m32, p) & h6_load_word32(bits, z0 + 1u, yCur - 1u, w32, m32, p);
    if (simd_all((t0 | t1) == 0u)) return;

    bool active = (bx < p.BX) && ((((t0 | t1) >> shift) & 3u) != 0u);
    uint bCur = bz * p.BXY + by * p.BX + bx;
    h6_seam_union_simd(ufParent, bCur, bCur - p.BX, active, lx);
}

kernel void h6_stitch_z(
    device const uint* bits [[buffer(0)]],
    device atomic_uint* ufParent [[buffer(1)]],
    device atomic_uint* stats [[buffer(2)]],
    constant H6Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;

    const uint lx = lid.x;
    const uint w64 = tgid.x;
    const uint w32 = w64 * 2u + (lx >> 4u);
    const uint shift = (lx & 15u) * 2u;
    const uint m32 = h6_word32_mask(w32, p);
    const uint bx = w64 * H6_BTILE_X + lx;
    const uint by = tgid.y * 8u + lid.y;
    const uint bz = (tgid.z + 1u) * H6_BTILE_Z;
    if (by >= p.BY || bz >= p.BZ) return;

    const uint zCur = bz * 2u;
    const uint y0 = by * 2u;
    uint t0 = h6_load_word32(bits, zCur, y0,      w32, m32, p) & h6_load_word32(bits, zCur - 1u, y0,      w32, m32, p);
    uint t1 = h6_load_word32(bits, zCur, y0 + 1u, w32, m32, p) & h6_load_word32(bits, zCur - 1u, y0 + 1u, w32, m32, p);
    if (simd_all((t0 | t1) == 0u)) return;

    bool active = (bx < p.BX) && ((((t0 | t1) >> shift) & 3u) != 0u);
    uint bCur = bz * p.BXY + by * p.BX + bx;
    h6_seam_union_simd(ufParent, bCur, bCur - p.BXY, active, lx);
}

kernel void h6_stitch_x(
    device const uint* bits [[buffer(0)]],
    device atomic_uint* ufParent [[buffer(1)]],
    device atomic_uint* stats [[buffer(2)]],
    constant H6Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;

    const uint lane = lid.x;
    const uint w64Cur = tgid.x + 1u;
    const uint w32Cur = w64Cur * 2u;
    const uint w32Left = w32Cur - 1u;
    const uint mCur32 = h6_word32_mask(w32Cur, p);
    const uint bx = w64Cur * H6_BTILE_X;
    const uint by = tgid.y * 32u + lane;
    const uint bz = tgid.z * 8u + lid.y;

    uint touchX = 0u;
    if (bx < p.BX && by < p.BY && bz < p.BZ) {
        uint z0 = bz * 2u;
        uint y0 = by * 2u;
        uint t00 = h6_load_word32(bits, z0,      y0,      w32Cur, mCur32, p) & (h6_load_word32(bits, z0,      y0,      w32Left, 0xFFFFFFFFu, p) >> 31u);
        uint t01 = h6_load_word32(bits, z0,      y0 + 1u, w32Cur, mCur32, p) & (h6_load_word32(bits, z0,      y0 + 1u, w32Left, 0xFFFFFFFFu, p) >> 31u);
        uint t10 = h6_load_word32(bits, z0 + 1u, y0,      w32Cur, mCur32, p) & (h6_load_word32(bits, z0 + 1u, y0,      w32Left, 0xFFFFFFFFu, p) >> 31u);
        uint t11 = h6_load_word32(bits, z0 + 1u, y0 + 1u, w32Cur, mCur32, p) & (h6_load_word32(bits, z0 + 1u, y0 + 1u, w32Left, 0xFFFFFFFFu, p) >> 31u);
        touchX = (t00 | t01 | t10 | t11) & 1u;
    }

    uint bCur = bz * p.BXY + by * p.BX + bx;
    h6_seam_union_simd(ufParent, bCur, bCur - 1u, touchX != 0u, lane);
}

inline void h6_union_multi_nbr(
    device atomic_uint* ufParent, uint curSlot, ushort curMap,
    uint bNbr, uint mNbr, uint touch, uint bitXor
) {
    if (touch == 0u) return;
    uint pNbr = atomic_load_explicit(&ufParent[bNbr], memory_order_relaxed);
    bool nbrMulti = (pNbr & H6_MULTI_BIT) != 0u;
    uint nbrSlot = pNbr & H6_NODE_MASK;
    ushort nbrMap = nbrMulti ? H6_LUT_COMP_MAP[mNbr] : 0u;

    uint t = touch;
    while (t != 0u) {
        uint bit = ctz(t);
        t &= t - 1u;
        uint nA = curSlot + ((uint(curMap) >> (bit * 2u)) & 3u);
        uint nB = nbrMulti ? (nbrSlot + ((uint(nbrMap) >> ((bit ^ bitXor) * 2u)) & 3u)) : pNbr;
        if (nA != nB) union_nodes(ufParent, nA, nB);
    }
}

kernel void h6_stitch_multi(
    device const uint* bits [[buffer(0)]],
    device atomic_uint* ufParent [[buffer(1)]],
    device const uint* multiBlocks [[buffer(2)]],
    device atomic_uint* stats [[buffer(3)]],
    constant H6Params& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;
    const uint count = atomic_load_explicit(&stats[H6_STAT_MULTI], memory_order_relaxed);

    for (uint i = gid; i < count; i += gridSize) {
        uint b = multiBlocks[i];
        uint bz = b / p.BXY;
        uint rem = b - bz * p.BXY;
        uint by = rem / p.BX;
        uint bx = rem - by * p.BX;

        uint mCur = h6_load_block_mask(bits, bz, by, bx, p);
        uint curSlot = atomic_load_explicit(&ufParent[b], memory_order_relaxed) & H6_NODE_MASK;
        ushort curMap = H6_LUT_COMP_MAP[mCur];

        if (bx > 0u) {
            uint mNbr = h6_load_block_mask(bits, bz, by, bx - 1u, p);
            h6_union_multi_nbr(ufParent, curSlot, curMap, b - 1u, mNbr, (mCur & 0x55u) & ((mNbr & 0xAAu) >> 1u), 1u);
        }
        if (bx + 1u < p.BX) {
            uint mNbr = h6_load_block_mask(bits, bz, by, bx + 1u, p);
            h6_union_multi_nbr(ufParent, curSlot, curMap, b + 1u, mNbr, (mCur & 0xAAu) & ((mNbr & 0x55u) << 1u), 1u);
        }
        if (by > 0u) {
            uint mNbr = h6_load_block_mask(bits, bz, by - 1u, bx, p);
            h6_union_multi_nbr(ufParent, curSlot, curMap, b - p.BX, mNbr, (mCur & 0x33u) & ((mNbr & 0xCCu) >> 2u), 2u);
        }
        if (by + 1u < p.BY) {
            uint mNbr = h6_load_block_mask(bits, bz, by + 1u, bx, p);
            h6_union_multi_nbr(ufParent, curSlot, curMap, b + p.BX, mNbr, (mCur & 0xCCu) & ((mNbr & 0x33u) << 2u), 2u);
        }
        if (bz > 0u) {
            uint mNbr = h6_load_block_mask(bits, bz - 1u, by, bx, p);
            h6_union_multi_nbr(ufParent, curSlot, curMap, b - p.BXY, mNbr, (mCur & 0x0Fu) & ((mNbr & 0xF0u) >> 4u), 4u);
        }
        if (bz + 1u < p.BZ) {
            uint mNbr = h6_load_block_mask(bits, bz + 1u, by, bx, p);
            h6_union_multi_nbr(ufParent, curSlot, curMap, b + p.BXY, mNbr, (mCur & 0xF0u) & ((mNbr & 0x0Fu) << 4u), 4u);
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 3a/3b: Mark Outer Z Faces + Populate 1-Bit SLC-Cached spanBits[]
// ---------------------------------------------------------------------------
inline void h6_mark_bit_flag(device atomic_uint* flags, uint root, uint bitVal) {
    uint word = root >> 4u;
    uint bit = bitVal << ((root & 15u) * 2u);
    if ((atomic_load_explicit(&flags[word], memory_order_relaxed) & bit) == 0u) {
        atomic_fetch_or_explicit(&flags[word], bit, memory_order_relaxed);
    }
}

inline void h6_mark_face_block(
    device const uint* bits, device const uint* ufParent, device atomic_uint* flags,
    uint zSlice, uint bz, uint by, uint bx, uint bitBase, uint flagBit, constant H6Params& p
) {
    uint w32 = bx >> 4u;
    uint shift = (bx & 15u) * 2u;
    uint m32 = h6_word32_mask(w32, p);
    uint y0 = by * 2u;
    uint t0 = h6_load_word32(bits, zSlice, y0,      w32, m32, p);
    uint t1 = h6_load_word32(bits, zSlice, y0 + 1u, w32, m32, p);
    uint face = ((t0 >> shift) & 3u) | (((t1 >> shift) & 3u) << 2u);
    if (face == 0u) return;

    uint b = bz * p.BXY + by * p.BX + bx;
    uint pv = ufParent[b];
    if ((pv & H6_MULTI_BIT) == 0u) {
        h6_mark_bit_flag(flags, find_root_ro(ufParent, pv), flagBit);
        return;
    }
    uint slot = pv & H6_NODE_MASK;
    ushort cmap = H6_LUT_COMP_MAP[h6_load_block_mask(bits, bz, by, bx, p)];
    uint f = face;
    while (f != 0u) {
        uint bit = ctz(f);
        f &= f - 1u;
        uint c = (uint(cmap) >> ((bit + bitBase) * 2u)) & 3u;
        h6_mark_bit_flag(flags, find_root_ro(ufParent, slot + c), flagBit);
    }
}

kernel void h6_mark_faces(
    device const uint* bits [[buffer(0)]],
    device const uint* ufParent [[buffer(1)]],
    device atomic_uint* flags [[buffer(2)]],
    device atomic_uint* stats [[buffer(3)]],
    constant H6Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;
    if (gid.x >= p.BX || gid.y >= p.BY) return;

    h6_mark_face_block(bits, ufParent, flags, 0u, 0u, gid.y, gid.x, 0u, 1u, p);
    h6_mark_face_block(bits, ufParent, flags, p.Z - 1u, p.BZ - 1u, gid.y, gid.x, ((p.Z & 1u) == 0u) ? 4u : 0u, 2u, p);
}

kernel void h6_mark_tile_roots(
    device const uint* ufParent [[buffer(0)]],
    device const uint* flags [[buffer(1)]],
    device atomic_uint* spanBits [[buffer(2)]],
    device const uint* tileRoots [[buffer(3)]],
    device atomic_uint* stats [[buffer(4)]],
    constant H6Params& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;
    const uint count = atomic_load_explicit(&stats[H6_STAT_TROOTS], memory_order_relaxed);
    if (count > p.tileRootsCap) return;

    for (uint i = gid; i < count; i += gridSize) {
        uint r = tileRoots[i];
        uint root = find_root_ro(ufParent, r);
        if (((flags[root >> 4u] >> ((root & 15u) * 2u)) & 3u) == 3u) {
            atomic_fetch_or_explicit(&spanBits[r >> 5u], 1u << (r & 31u), memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 4: Fused Bit-Packed Classify + Popcount (1-bit SLC-cached spanBits!)
// ---------------------------------------------------------------------------
kernel void h6_classify_bit(
    device const uint* bits [[buffer(0)]],
    device const uint* ufParent [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device const uint* spanBits [[buffer(3)]],
    device uint* outBitsU32 [[buffer(4)]],
    device atomic_uint* stats [[buffer(5)]],
    constant H6Params& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;
    const bool fastTileSpan = (atomic_load_explicit(&stats[H6_STAT_TROOTS], memory_order_relaxed) <= p.tileRootsCap);

    const uint lx = lid.x;
    const uint ly = lid.y;
    const uint w64 = tgid.x;
    const uint w32 = w64 * 2u + (lx >> 4u);
    const uint shift = (lx & 15u) * 2u;
    const uint m32 = h6_word32_mask(w32, p);
    const uint bx = w64 * 32u + lx;
    const uint by = tgid.y * 8u + ly;
    const uint bz0 = tgid.z * 16u;

    const uint y0 = by * 2u;
    const uint yStride = p.W32;
    const uint zStride = p.Y * yStride;

    uint myFg = 0u;
    uint mySp = 0u;
    uint lastR = INVALID_LABEL;
    bool lastSpan = false;

    if (by < p.BY) {
        const bool hasY1 = (y0 + 1u < p.Y);
        const bool isWordLeader = ((lx & 15u) == 0u);

        for (uint lbz = 0u; lbz < 16u; ++lbz) {
            uint bz = bz0 + lbz;
            if (bz >= p.BZ) break;
            uint z0 = bz * 2u;
            bool hasZ1 = (z0 + 1u < p.Z);

            uint w00 = h6_load_word32(bits, z0,      y0,      w32, m32, p);
            uint w01 = hasY1 ? h6_load_word32(bits, z0,      y0 + 1u, w32, m32, p) : 0u;
            uint w10 = hasZ1 ? h6_load_word32(bits, z0 + 1u, y0,      w32, m32, p) : 0u;
            uint w11 = (hasZ1 && hasY1) ? h6_load_word32(bits, z0 + 1u, y0 + 1u, w32, m32, p) : 0u;

            uint base00 = z0 * zStride + y0 * yStride + w32;

            if (simd_all((w00 | w01 | w10 | w11) == 0u)) {
                if (isWordLeader) {
                    outBitsU32[base00] = 0u;
                    if (hasY1) outBitsU32[base00 + yStride] = 0u;
                    if (hasZ1) {
                        outBitsU32[base00 + zStride] = 0u;
                        if (hasY1) outBitsU32[base00 + zStride + yStride] = 0u;
                    }
                }
                continue;
            }

            uint mask = (bx < p.BX) ? h6_extract_mask32(w00, w01, w10, w11, shift) : 0u;
            uint spanMask = 0u;
            if (mask != 0u) {
                uint b = bz * p.BXY + by * p.BX + bx;
                spanMask = h6_block_span_mask(mask, b, fastTileSpan, ufParent, flags, spanBits, lastR, lastSpan);
            }

            uint o00 = 0u, o01 = 0u, o10 = 0u, o11 = 0u;
            if (simd_all(spanMask == mask)) {
                o00 = w00; o01 = w01; o10 = w10; o11 = w11;
                if (isWordLeader) {
                    uint cnt = popcount(w00) + popcount(w01) + popcount(w10) + popcount(w11);
                    myFg += cnt;
                    mySp += cnt;
                }
            } else if (simd_all(spanMask == 0u)) {
                if (isWordLeader) {
                    myFg += popcount(w00) + popcount(w01) + popcount(w10) + popcount(w11);
                }
            } else {
                o00 = h6_pack_row32(spanMask, 0u, lx);
                o01 = hasY1 ? h6_pack_row32(spanMask, 2u, lx) : 0u;
                o10 = hasZ1 ? h6_pack_row32(spanMask, 4u, lx) : 0u;
                o11 = (hasZ1 && hasY1) ? h6_pack_row32(spanMask, 6u, lx) : 0u;
                if (isWordLeader) {
                    myFg += popcount(w00) + popcount(w01) + popcount(w10) + popcount(w11);
                    mySp += popcount(o00) + popcount(o01) + popcount(o10) + popcount(o11);
                }
            }

            if (isWordLeader) {
                outBitsU32[base00] = o00;
                if (hasY1) outBitsU32[base00 + yStride] = o01;
                if (hasZ1) {
                    outBitsU32[base00 + zStride] = o10;
                    if (hasY1) outBitsU32[base00 + zStride + yStride] = o11;
                }
            }
        }
    }

    threadgroup uint tgFg[8];
    threadgroup uint tgSp[8];
    h6_reduce_stats(myFg, mySp, lx, ly, tgFg, tgSp, stats);
}

// ---------------------------------------------------------------------------
// u8 <-> 1-bit Bridge Kernels for H6-BUF Whole-Volume u8 Mode
// ---------------------------------------------------------------------------
kernel void h6_pack_u8_to_bit(
    device const uchar* volume [[buffer(0)]],
    device uint* outBitsU32 [[buffer(1)]],
    device atomic_uint* stats [[buffer(2)]],
    constant VolumeParams& vp [[buffer(3)]],
    constant uint2& packMeta [[buffer(4)]], // .x = w32, .y = dstZOffset
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    const uint lx = lid.x;
    const uint ly = lid.y;
    const uint wIdx = tgid.x;
    const uint gy = tgid.y * 8u + ly;
    const uint gz = tgid.z;
    if (gy >= vp.Y || gz >= vp.Z) return;

    const uint gx = wIdx * 32u + lx;
    uchar v = 0;
    if (gx < vp.X) {
        v = volume[size_t(vp.inputOffset) + size_t(gz) * size_t(vp.XY) + size_t(gy) * size_t(vp.X) + size_t(gx)];
    }
    if (simd_any(v > 1) && lx == 0u) {
        atomic_store_explicit(&stats[0], 1u, memory_order_relaxed);
    }
    uint word = uint(uint64_t(simd_ballot(v != 0)));
    if (lx == 0u) {
        outBitsU32[((packMeta.y + gz) * vp.Y + gy) * packMeta.x + wIdx] = word;
    }
}

kernel void h6_classify_u8(
    device const uint* bits [[buffer(0)]],
    device const uint* ufParent [[buffer(1)]],
    device const uint* flags [[buffer(2)]],
    device const uint* spanBits [[buffer(3)]],
    device uchar* output [[buffer(4)]],
    device atomic_uint* stats [[buffer(5)]],
    constant H6Params& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    if (atomic_load_explicit(&stats[H6_STAT_EXTRA], memory_order_relaxed) > p.extraCap) return;
    const bool fastTileSpan = (atomic_load_explicit(&stats[H6_STAT_TROOTS], memory_order_relaxed) <= p.tileRootsCap);

    const uint lx = lid.x;
    const uint ly = lid.y;
    const uint w64 = tgid.x;
    const uint w32 = w64 * 2u + (lx >> 4u);
    const uint shift = (lx & 15u) * 2u;
    const uint m32 = h6_word32_mask(w32, p);
    const uint bx = w64 * 32u + lx;
    const uint by = tgid.y * 8u + ly;
    const uint bz0 = p.bzStart + tgid.z * 4u;

    const uint y0 = by * 2u;
    const uint x0 = bx * 2u;
    const size_t rowStride = size_t(p.X);
    const size_t sliceStride = size_t(p.Y) * rowStride;

    uint myFg = 0u;
    uint mySp = 0u;
    uint lastR = INVALID_LABEL;
    bool lastSpan = false;

    if (by < p.BY && x0 < p.X) {
        const bool hasX1 = (x0 + 1u < p.X);
        const bool hasY1 = (y0 + 1u < p.Y);

        for (uint lbz = 0u; lbz < 4u; ++lbz) {
            uint bz = bz0 + lbz;
            if (bz >= p.bzEnd) break;
            uint z0 = bz * 2u;
            uint outZ0 = (bz - p.bzStart) * 2u;
            bool hasZ1 = (z0 + 1u < p.Z);

            uint w00 = h6_load_word32(bits, z0,      y0,      w32, m32, p);
            uint w01 = hasY1 ? h6_load_word32(bits, z0,      y0 + 1u, w32, m32, p) : 0u;
            uint w10 = hasZ1 ? h6_load_word32(bits, z0 + 1u, y0,      w32, m32, p) : 0u;
            uint w11 = (hasZ1 && hasY1) ? h6_load_word32(bits, z0 + 1u, y0 + 1u, w32, m32, p) : 0u;

            uint mask = h6_extract_mask32(w00, w01, w10, w11, shift);
            uint spanMask = 0u;
            if (mask != 0u) {
                myFg += popcount(mask);
                uint b = bz * p.BXY + by * p.BX + bx;
                spanMask = h6_block_span_mask(mask, b, fastTileSpan, ufParent, flags, spanBits, lastR, lastSpan);
                mySp += popcount(spanMask);
            }

            size_t base00 = size_t(outZ0) * sliceStride + size_t(y0) * rowStride + size_t(x0);
            output[base00] = uchar(((mask >> 0u) & 1u) + ((spanMask >> 0u) & 1u));
            if (hasX1) output[base00 + 1u] = uchar(((mask >> 1u) & 1u) + ((spanMask >> 1u) & 1u));
            if (hasY1) {
                size_t base01 = base00 + rowStride;
                output[base01] = uchar(((mask >> 2u) & 1u) + ((spanMask >> 2u) & 1u));
                if (hasX1) output[base01 + 1u] = uchar(((mask >> 3u) & 1u) + ((spanMask >> 3u) & 1u));
            }
            if (hasZ1) {
                size_t base10 = base00 + sliceStride;
                output[base10] = uchar(((mask >> 4u) & 1u) + ((spanMask >> 4u) & 1u));
                if (hasX1) output[base10 + 1u] = uchar(((mask >> 5u) & 1u) + ((spanMask >> 5u) & 1u));
                if (hasY1) {
                    size_t base11 = base10 + rowStride;
                    output[base11] = uchar(((mask >> 6u) & 1u) + ((spanMask >> 6u) & 1u));
                    if (hasX1) output[base11 + 1u] = uchar(((mask >> 7u) & 1u) + ((spanMask >> 7u) & 1u));
                }
            }
        }
    }

    threadgroup uint tgFg[8];
    threadgroup uint tgSp[8];
    h6_reduce_stats(myFg, mySp, lx, ly, tgFg, tgSp, stats);
}
"""
