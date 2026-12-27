# `pore-metal` — Native Apple Metal Compute Engine

Swift + Apple Metal GPU backend for exact 6-connected 3D spanning-pore detection. Supports both native 1-bit bit-packed (`H6-BUF`) and `uint8` volumes (whole-volume and bounded-RAM slabbed out-of-core), `MTLBinaryArchive` runtime pipeline caching (requiring only macOS Command Line Tools `swiftc`, no Xcode `metallib` toolchain), and a persistent C-ABI shared library (`libpore_metal.dylib`).

## Build & Test

From the `porepath/` repository root:

```sh
make -C metal        # builds ./metal/pore-metal and ./metal/libpore_metal.dylib
make -C metal test   # runs correctness, H6-BUF, slabbed, C-ABI, and GPU stress tests via uv
make -C metal clean  # removes ./metal/pore-metal and ./metal/libpore_metal.dylib
```

## CLI

```sh
./metal/pore-metal [--bitpacked] INPUT Z Y X OUTPUT [--depth D] [--json]
```

### `uint8` Mode (default)

- **Input (`INPUT.raw`)**: `Z * Y * X` raw `uint8` bytes in C order `(z, y, x)` (`x` fastest). `0` = solid rock, `1` = pore. Validated on the GPU (`v > 1` fails with non-zero exit status without writing output).
- **Output (`OUTPUT.bin`)**: same layout and size (`uint8` bytes):
  - `0` — solid rock
  - `1` — pore not belonging to any spanning component
  - `2` — pore belonging to any 6-connected component touching both `z = 0` and `z = Z - 1` (including dead-end side branches)
- **`--depth D`**: Optional slab depth `D` for out-of-core slabbed execution. When omitted (`0`), volumes `>= 2M` voxels that fit in GPU working-set budget run whole-volume `H6-BUF` (streaming `u8` pack and double-buffered async `u8` classify/write when `Z*Y*X > 128 MiB`, keeping RAM bounded on 537M-voxel `berea.raw`). Smaller volumes use the `32x8x4` voxel-UF solver; volumes exceeding the H6 budget automatically fall back to slabbed out-of-core mode.

### Native 1-Bit Mode (`--bitpacked`)

- **Input (`INPUT.bit`)**: `Z * Y * W64` little-endian `uint64` words (`W64 = (X + 63) / 64`), bit `x & 63` in word `x >> 6` = `1` for pore, `0` for rock. Tail padding bits (`x >= X`) are masked off on read.
- **Output (`OUTPUT.bit`)**: same layout and size; bit = `1` iff the voxel belongs to a spanning pore network, `0` otherwise. Tail padding bits (`x >= X`) are guaranteed `0`.
- `--depth` is not supported with `--bitpacked` (`H6-BUF` solves whole-volume in a single pass up to 30-bit block indices).

### Options & Environment

- **`--json`**: Emits one JSON object to `stdout` with GPU-computed counts and timings:
  ```json
  {
    "device": "Apple M1",
    "shape": [300, 288, 288],
    "foreground": 3650119,
    "spanning": 3641318,
    "compile_ms": 2.610,
    "read_ms": 0.042,
    "gpu_ms": 5.110,
    "write_ms": 0.390,
    "slabs": 1,
    "depth": 300
  }
  ```
- `PORE_METAL_TIMING=1` prints per-phase timings to `stderr`.
- `PORE_METAL_H6_PROFILE=1` profiles individual `H6-BUF` passes to `stderr`.
- `PORE_METAL_H6_U8=0|1` overrides automatic `H6-BUF` selection for `uint8` mode (`--depth 0`).
- `PORE_METAL_CACHE_DIR` overrides the `MTLBinaryArchive` disk cache location (defaults to `~/.cache/porepath/`, falling back to `/tmp/porepath_cache_<uid>/`).

## GPU Algorithms

### Exact 6-Connected Hybrid `2x2x2` Block Union-Find (`H6-BUF`)

Compresses the 3D voxel grid by 8x into `2x2x2` blocks (`BZ x BY x BX`) while preserving exact 6-connectivity:

- **Single-component blocks (`k == 1`, >99.7% of pore blocks in real rock)** occupy one slot in `ufParent[b]` (`bit 31 == 0`).
- **Multi-component blocks (`k >= 2`, up to 4 components in a `2x2x2` cube)** store `0x80000000 | slot` in `ufParent[b]` and allocate `k` nodes in `ufParent[numBlocks + ...]`, recording `b` in a sparse `multiBlocks[]` list. If the initial `extraCap` overflows (e.g. percolation-threshold `random.bit` with 39.5% multi-comp blocks), `H6Engine` retries once with exact `extraCount`.
- All passes run inside one blit encoder + one serial compute encoder (eliminating inter-encoder drains):
  1. **`h6_tile_label`**: `32x8x2` block tiles (`64x16x4` voxels) in 2.6 KB shared memory with `simd_ballot` X-run coalescing, bitwise overlap-run dedup for `-Y`/`-Z` shared-memory union-find, local flatten, and SIMD-batched recording of canonical `tileRoots[]`.
  2. **`h6_stitch_y`, `h6_stitch_z`, `h6_stitch_x`, `h6_stitch_multi`**: Seam-only global union-find for `k == 1` boundaries with `simd_shuffle_up` pair dedup, followed by sparse exact 6-neighbor face stitching for `multiBlocks[]`.
  3. **`h6_mark_faces` + `h6_mark_tile_roots`**: Marks `z = 0` and `z = Z - 1` roots in 2-bit `flags[]`, then populates a 1-bit SLC-cached `spanBits[]` bitset (8.4 MiB on 537M `berea.bit`) for all spanning `tileRoots[]`.
  4. **`h6_classify_bit` / `h6_classify_u8`**: Fused classification + 64-bit `(foreground, spanning)` reduction using 1-bit `spanBits[]` lookups (`16` block Z-slices per threadgroup in bit-packed mode), with a `simd_all` fast path that copies input words directly when a full 64-voxel strip is spanning or non-spanning.

### Voxel-Level `32x8x4` Tile Union-Find & Slabbed Out-of-Core Mode

Used for small `< 2M` voxel `u8` inputs, explicit `--depth D` slabbed solves, and volumes exceeding the whole-volume `H6-BUF` budget:

- Maps `INPUT.raw` via `mmap` + page-aligned `device.makeBuffer(bytesNoCopy:)` (zero-copy unified memory) and reuses a bounded `parentBuffer` across slabs.
- Pass 1 pipelines GPU slab labeling (`tile_label`, `stitch_{y,z,x}`, `extract_faces`) with CPU boundary-face compaction and flat union-find stitching (`SlabStitcher`).
- Pass 2 re-labels each slab, seeds only spanning boundary roots (`mark_spanning_roots`), classifies on GPU (`classify_output`), and double-buffers async sequential disk writes overlapped with GPU execution.

## Persistent C-ABI (`libpore_metal.dylib`)

See [`pore_metal.h`](pore_metal.h) for full declarations. The library keeps `MTLDevice`, `MTLCommandQueue`, compiled pipelines, and reusable GPU scratch buffers alive across calls and serializes GPU execution with an internal lock.

Exported symbols:

- `pore_metal_init()` — Eagerly initializes Metal device and pipelines (optional; lazy-init is automatic).
- `pore_metal_last_error()` — Returns thread-local UTF-8 description of the last error.
- `pore_metal_solve(...)` — File-to-file `uint8` solve (whole-volume `H6-BUF`, voxel-UF, or slabbed).
- `pore_metal_solve_buffer(...)` — In-memory `uint8` buffer solve.
- `pore_metal_solve_bit(...)` — File-to-file native 1-bit `H6-BUF` solve.
- `pore_metal_solve_bit_buffer(...)` — In-memory native 1-bit `uint64_t` buffer `H6-BUF` solve.
- `pore_metal_label_slab(...)` / `pore_metal_classify_slab(...)` — Single-slab GPU APIs for hybrid CPU + GPU slab scheduling.

Return codes: `0` = OK, `1` = invalid argument, `2` = I/O error, `3` = non-binary input, `4` = Metal device/memory error, `5` = runtime error.

## Files

- `MetalShaders.swift` — Voxel-level MSL kernels + `MTLBinaryArchive` disk cache.
- `H6Shaders.swift` — `H6-BUF` MSL kernels (`h6_tile_label`, seam/multi stitch, face/spanBits marking, bit/u8 classify, u8-to-bit packer).
- `H6Engine.swift` — `H6-BUF` host orchestration (native 1-bit file/buffer, overflow reallocation, streamed `u8` whole-volume mode).
- `SlabSupport.swift` — CPU face stitching (`SlabStitcher`, `RootMap`, union-find), `MappedInputFile`, and POSIX file I/O helpers.
- `PoreMetalEngine.swift` — Persistent `PoreMetalEngine` (device/pipeline init, buffer reuse, auto solver routing, slabbed out-of-core and single-slab APIs).
- `PoreMetalCAPI.swift` — `@_cdecl` C-ABI exports compiled into `libpore_metal.dylib`.
- `pore_metal.h` — C header matching `libpore_metal.dylib`.
- `main.swift` — Thin CLI wrapper compiled into `pore-metal`.
