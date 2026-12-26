# `pore-metal` — Native Apple Metal Compute Engine

Swift + Apple Metal GPU backend for exact 6-connected 3D spanning-pore detection. Supports both whole-volume and bounded-RAM slabbed out-of-core execution, `MTLBinaryArchive` runtime pipeline caching (requiring only macOS Command Line Tools `swiftc`, no Xcode `metallib` toolchain), and a persistent C-ABI shared library (`libpore_metal.dylib`) for zero-startup Python integration and hybrid CPU + GPU slab scheduling.

## Build & Test

From the `porepath/` repository root:

```sh
make -C metal        # builds ./metal/pore-metal and ./metal/libpore_metal.dylib
make -C metal test   # runs correctness, slabbed, C-ABI, and GPU stress tests via uv
make -C metal clean  # removes ./metal/pore-metal and ./metal/libpore_metal.dylib
```

## CLI

```sh
./metal/pore-metal INPUT.raw Z Y X OUTPUT.bin [--depth D] [--json]
```

- **Input (`INPUT.raw`)**: `Z * Y * X` raw `uint8` bytes in C order `(z, y, x)` (`x` fastest). `0` = solid rock, `1` = pore. Validated on the GPU during Pass 1 (`v > 1` fails with non-zero exit status without writing output).
- **Output (`OUTPUT.bin`)**: same layout and size (`uint8` bytes):
  - `0` — solid rock
  - `1` — pore not belonging to any spanning component
  - `2` — pore belonging to any 6-connected component touching both `z = 0` and `z = Z - 1` (including dead-end side branches)
- **`--depth D`**: Optional slab depth `D` for out-of-core slabbed execution. When omitted (or `0`), whole-volume mode runs if `parentBuffer` fits within the device working-set budget (`min(maxBufferLength, max(256 MiB, recommendedMaxWorkingSetSize / 4))` and `<= 2^32 - 2` voxels); larger volumes automatically switch to slabbed mode targeting ~128 MiB `parentBuffer` (e.g., `D = 64` on `1024 x 724 x 724` Berea).
- **`--json`**: Emits one JSON object to `stdout` with GPU-computed counts and timings:
  ```json
  {
    "device": "Apple M1",
    "shape": [300, 288, 288],
    "foreground": 3650119,
    "spanning": 3641318,
    "compile_ms": 2.610,
    "read_ms": 0.180,
    "gpu_ms": 23.840,
    "write_ms": 19.450,
    "slabs": 1,
    "depth": 300
  }
  ```
- Set `PORE_METAL_TIMING=1` to print per-phase timings to `stderr`.
- Set `PORE_METAL_CACHE_DIR` to override the `MTLBinaryArchive` disk cache location (defaults to `~/.cache/porepath/`, falling back to `/tmp/porepath_cache_<uid>/` and silently continuing if unwritable).

## GPU Algorithm

All kernels use native 3D/2D grids with zero integer divisions and zero 32-bit stride-wrap loops:

1. **`tile_label`**: Each `(32, 8, 1)` threadgroup processes a `32 x 8 x 4` tile in 4 KB shared memory:
   - Fused binary validation (`v > 1`) via `simd_any`.
   - Branchless 32-lane `simd_ballot` X-run coalescing (`runStart = 32 - clz((~mask) & ((1 << lx) - 1))`) with zero atomics.
   - Pure-rock tile early exit via race-free shared reduction.
   - `-Y` and `-Z` shared-memory union-find deduplicated to one union per overlap run (`overlap & ~(overlap << 1)`).
   - Local flatten + single coalesced global `parent[]` write for pore voxels only (skips ~80%+ solid-rock DRAM writes).
2. **`stitch_y`, `stitch_z`, `stitch_x`** (concurrent compute encoder): Volume-guarded boundary-only global union-find across tile seams with `simd_shuffle_up` `(rootA, rootB)` pair deduplication.
3. **`mark_faces`** (whole-volume) / **`extract_faces`** (slabbed): Resolves canonical roots on `z = 0` and `z = Z - 1` faces. `mark_faces` guards `atomic_fetch_or` with a non-atomic bit test.
4. **`classify_output`**: Fused flatten-free classification (eliminates a full-volume `flatten_labels` pass) with volume guard, 1-entry register cache, convergent root path compression, and `simd_sum` + threadgroup reduction into 64-bit `(foreground, spanning)` GPU atomics.

### Slabbed Out-of-Core Mode

- Maps `INPUT.raw` via `mmap` + page-aligned `device.makeBuffer(bytesNoCopy:)` (zero-copy unified memory) and reuses a single bounded `parentBuffer` across all slabs (bypassing the 4 GiB `MTLDevice.maxBufferLength` limit and keeping RSS < 100 MiB on 537M-voxel `berea.raw`).
- Pass 1 pipelines GPU slab labeling with CPU boundary-face compaction and flat union-find stitching. Only distinct boundary roots are tracked (strictly interior components are guaranteed non-spanning).
- Pass 2 re-labels each slab (deterministic minimum-voxel canonical roots), seeds only that slab's spanning boundary roots, classifies on GPU, and double-buffers async sequential disk writes overlapped with GPU execution.

## Persistent C-ABI (`libpore_metal.dylib`)

See [`pore_metal.h`](pore_metal.h) for full declarations. The library keeps `MTLDevice`, `MTLCommandQueue`, pipelines, and reusable GPU scratch buffers alive across calls in-process (eliminating the ~55–65 ms Metal device/process startup penalty) and serializes GPU execution with an internal lock for thread safety.

Exported symbols:

- `int32_t pore_metal_init(void)` — Eagerly initializes Metal device and pipelines (optional; lazy-init happens automatically).
- `const char* pore_metal_last_error(void)` — Returns UTF-8 description of the last error.
- `int32_t pore_metal_solve(const char* input_path, uint32_t Z, uint32_t Y, uint32_t X, const char* output_path, uint32_t depth, PoreMetalStats* out_stats)` — File-to-file solve (whole-volume or slabbed).
- `int32_t pore_metal_solve_buffer(const uint8_t* input, uint32_t Z, uint32_t Y, uint32_t X, uint8_t* output, uint32_t depth, PoreMetalStats* out_stats)` — In-memory buffer solve.
- `int32_t pore_metal_label_slab(const uint8_t* slab_input, uint32_t slab_z, uint32_t Y, uint32_t X, uint32_t* top_face_out, uint32_t* bottom_face_out, uint32_t* face_roots_out, uint32_t face_roots_cap, uint32_t* out_face_count, double* out_gpu_ms)` — Labels a single Z-slab on GPU and emits 1-based compact boundary IDs (`0` = rock) matching `engine.py`'s `Stitch` convention plus canonical `face_roots_out`.
- `int32_t pore_metal_classify_slab(const uint8_t* slab_input, uint32_t slab_z, uint32_t Y, uint32_t X, const uint32_t* face_roots, const uint8_t* accepted, uint32_t face_count, uint8_t* output, uint64_t* out_foreground, uint64_t* out_spanning, double* out_gpu_ms)` — Classifies a single Z-slab on GPU given `face_roots` and a boolean `accepted[face_count + 1]` LUT from CPU stitching.

Return codes: `0` = OK, `1` = invalid argument, `2` = I/O error, `3` = non-binary input, `4` = Metal device/memory error, `5` = runtime error.

## Files

- `MetalShaders.swift` — Embedded MSL kernels + `MTLBinaryArchive` disk cache.
- `SlabSupport.swift` — CPU face stitching (`SlabStitcher`, `RootMap`, union-find), `MappedInputFile`, `SlabSource`/`SlabSink`, and POSIX file I/O helpers.
- `PoreMetalEngine.swift` — Persistent `PoreMetalEngine` (whole-volume, slabbed out-of-core, single-slab APIs).
- `PoreMetalCAPI.swift` — `@_cdecl` C-ABI exports compiled into `libpore_metal.dylib`.
- `pore_metal.h` — C header matching `libpore_metal.dylib`.
- `main.swift` — Thin CLI wrapper compiled into `pore-metal`.
