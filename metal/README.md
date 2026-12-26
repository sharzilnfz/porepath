# `pore-metal` — Native Apple Metal Compute Baseline

Optional Swift + Metal GPU baseline for 3D six-neighbor connected-component spanning-pore detection. Metal compute shaders are embedded in `pore_metal.swift` and compiled at runtime via `MTLDevice.makeLibrary(source:options:)`, requiring only macOS Command Line Tools (`swiftc`) and no C++ or Xcode `metallib` toolchain.

## Build & Test

From the `porepath/` repository root:

```sh
make -C metal        # builds ./metal/pore-metal
make -C metal test   # runs standalone verification suite via uv
make -C metal clean  # removes ./metal/pore-metal
```

## CLI

```sh
./metal/pore-metal INPUT.raw Z Y X OUTPUT.bin
```

- **Input (`INPUT.raw`)**: `Z * Y * X` raw `uint8` bytes in C order `(z, y, x)` (`x` fastest). `0` = solid rock, `1` (any non-zero) = pore.
- **Output (`OUTPUT.bin`)**: same layout and size (`uint8` bytes):
  - `0` — solid rock
  - `1` — pore not belonging to any spanning component
  - `2` — pore belonging to any 6-connected component touching both `z = 0` and `z = Z - 1` (including dead-end side branches)
- Set `PORE_METAL_TIMING=1` to print per-phase timings (`compile`, `read`, `gpu`, `write`) to `stderr`.

## GPU Algorithm

Five compute passes in a single `MTLCommandBuffer` over unified memory (`storageModeShared` I/O buffer, `storageModePrivate` working buffers):

1. `init_labels`: assigns `parent[idx] = idx` for pore voxels and `0xFFFFFFFF` for solid voxels.
2. `union_neighbors`: each pore voxel checks its 3 backward 6-neighbors (`x-1`, `y-1`, `z-1`) and merges components using lock-free atomic CAS union-find (`memory_order_relaxed`, always linking larger root to smaller root) with `atomic_fetch_min` path halving.
3. `flatten_labels`: compresses every pore voxel directly to its canonical root.
4. `mark_faces`: scans only the `z = 0` and `z = Z - 1` faces (`Y * X` threads), setting a 2-bit flag per root (`bit 0` = touches `z = 0`, `bit 1` = touches `z = Z - 1`) in a packed `ceil(N / 16)` `atomic_uint` buffer. Naturally handles `Z = 1`.
5. `classify_output`: writes `0`, `1`, or `2` in-place back into the shared I/O buffer.

## Verified Performance (Apple M1, 7-core GPU)

| Volume | Porosity | GPU time |
|---|---|---|
| `128 x 128 x 128` (2.1M voxels) | `p = 0.32` | ~5–6 ms |
| `256 x 256 x 256` (16.8M voxels) | `p = 0.32` | ~39–45 ms |
| `256 x 256 x 256` (all-pore stress) | `p = 1.00` | ~52 ms |
| `512 x 512 x 512` (134.2M voxels) | `p = 0.32` | ~231 ms |

## Limitations

- **macOS + Metal only**: requires an Apple Metal-capable GPU; not portable to Linux/Windows.
- **32-bit voxel indexing**: total voxel count `N = Z * Y * X` must be `<= 2^32 - 2` (`4,294,967,294`, e.g. up to ~`1625^3`), because `0xFFFFFFFF` is reserved for solid voxels.
- **Single-buffer GPU memory limit**: total memory footprint is `~5.25 * N` bytes (`N` bytes shared I/O + `4 * N` bytes private labels + `N / 4` bytes private boundary flags). `4 * N` must not exceed `MTLDevice.maxBufferLength`, and large volumes (e.g. `1024^3` requires ~5.25 GB) can exceed available unified memory on 8 GB machines.
- **Per-invocation shader compile**: runtime MSL compilation adds ~2–20 ms startup latency per CLI invocation (amortized only for medium/large volumes).
- **Input format**: expects exact raw `uint8` binary size matching `Z * Y * X`; no header parsing or streaming/out-of-core tiling.
