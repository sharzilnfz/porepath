# What the M1 measurements show

Porepath achieves **6.13 billion voxels/s on Apple M1 CPU** (Blood 1-bit `solve-bit`) and **8.84 billion voxels/s on Apple M1 GPU** (Metal `H6-BUF` 1-bit), solving the full **537-million-voxel Berea sandstone scan in 87.5 ms on CPU** (`46.3 MiB` RSS; `32.2 MiB` at `w=4`) and **60.7 ms GPU / 81.2 ms C-ABI wall on Metal** (`82.1 MiB` RSS). In standard `u8` byte-per-voxel mode, `blood-native` and `adaptive` run **5.1x to 6.2x faster than whole-volume `cc3d`** through `porepath.py` (6.6x to 6.8x standalone) while cutting peak tree RSS by **4.9x to 9.2x**.

## 1-bit bit-packed & `H6-BUF` peak performance (N=5 warm medians, `/tmp` output)

Every 1-bit output was unpacked (`in.bit + out.span.bit -> u8`) and verified byte-for-byte against the exact `u8` reference SHA-256 (`font`: `28b1bd5f...`, `Berea128`: `85fb41fd...`, `random`: `8c84e74e...`, `berea` 537M: `9e351e8e716e7263ea531b5bdc56af8abe59298c0540796a59dd225841c0b12a`).

| Volume (`.bit` size) | Blood 1-bit (`solve-bit`) | Blood Gvox/s / RSS | Metal `H6-BUF` GPU | Metal C-ABI Wall / RSS | Speedup vs `cc3d` (`u8`) |
|---|---:|---|---:|---|---:|
| `font.bit` (3.30 MiB, 24.9M vox) | **4.20 ms** (`w=6, d=32`) | **5.93 Gvox/s** / **8.56 MiB** | 7.11 ms (`3.50 Gvox/s`) | 8.15 ms / 17.5 MiB | **24.0x** |
| `Berea128.bit` (8.48 MiB, 67.1M vox) | **11.04 ms** (`w=8, d=16`) | **6.08 Gvox/s** / **19.33 MiB** | **8.06 ms** (**8.33 Gvox/s**) | 11.05 ms / 22.7 MiB | **25.0x** (34x GPU) |
| `random.bit` (0.14 MiB, 0.88M vox) | 2.64 ms (`w=4, d=32`) | 0.34 Gvox/s / **6.16 MiB** | **1.39 ms** | **1.78 ms** / 14.5 MiB | **6.7x** (8.6x GPU) |
| `berea.bit` (67.88 MiB, 537M vox) | **87.52 ms** (`w=8, d=32`) | **6.13 Gvox/s** / **46.3 MiB** (`32.2` at `w=4`) | **60.73 ms** (**8.84 Gvox/s**) | **81.18 ms** / 82.1 MiB | **55.9x** vs old Metal |

Empirical `2x2x2` 6-connectivity sparsity enabling `H6-BUF`: 99.95% of `2x2x2` blocks on Fontainebleau (`1,540` multi-comp out of `3.11M`), 99.82% on Berea128 (`14,646` out of `8.39M`), and 99.77% on full 537M Berea (`155,327` out of `67.09M`) contain at most 1 component.

## Storage between passes (`u8` slab pipelines)

| Volume | Selective (Py+LZ4) | Blood Native | Adaptive (Blood) | Packed-All (LZ4) | Dense Labels (LZ4) | Dense / Best |
|---|---:|---:|---:|---:|---:|---:|
| [Fontainebleau](font.csv) | 76,796 B | 102,635 B | 49,389 B | 1,054,223 B | 3,623,047 B | **73.4x** (47.2x Py) |
| [Berea crop](berea.csv) | 436,467 B | 605,691 B | 605,691 B | 3,272,086 B | 10,697,723 B | **24.5x** |
| [Fragmented control](fragmented.csv) | 558,451 B | 697,282 B | **0 B** | 597,014 B | 787,170 B | **Adaptive drops to 0 B** |

On fragmented inputs near the 3D percolation threshold, `adaptive` detects high run density (`>0.08` runs/voxel or `<50%` dominant share) and drops interior run storage to **0 bytes**, recomputing only those slabs in Pass 2.

## Runtime and peak memory (`u8` through `porepath.py` CLI)

Milliseconds, median of 5 shuffled trials (`[min..max]`), `depth=32`. Multi-worker CPU and hybrid methods use 4 workers. Standalone native `pore-kernel solve` runs in **15.0 ms** (`font`, 10.0 MiB RSS), **40.7 to 43.1 ms** (`Berea128`, 21.9 MiB RSS), **3.6 ms** (`random`, 7.4 MiB RSS), and **326.6 ms** (`berea.raw`, 37.6 MiB RSS). Streamed whole-volume `H6-U8` Metal C-ABI solves `font.raw` in **8.42 ms GPU / 15.64 ms wall**, `Berea128.raw` in **20.39 ms GPU / 39.25 ms wall**, and 537M `berea.raw` in **150 ms GPU / 480.6 ms wall** (142.9 MiB RSS, 1 pass vs 16 slabs).

| Volume | `blood-native` (4w) | `adaptive` (4w) | `recompute` (4w) | `selective` (Py, 4w) | `metal` (GPU) | `hybrid` (CPU+GPU) | `compressed` (4w) | `reference` (`cc3d`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Fontainebleau](font.csv) | **19.9** [19.5..20.0] | 20.3 [20.0..21.1] | 27.3 [27.2..28.5] | 48.9 [47.7..50.1] | 86.5 [83.1..149.1] | 102.5 [101.4..108.9] | 77.4 [75.7..85.0] | 100.7 [97.7..108.9] |
| [Berea crop](berea.csv) | 46.6 [44.1..56.3] | **44.7** [44.1..50.0] | 62.0 [61.3..65.9] | 124.9 [124.0..127.4] | 124.6 [123.3..158.3] | 173.2 [159.5..196.7] | 251.6 [236.1..277.0] | 275.7 [269.1..287.9] |
| [Fragmented](fragmented.csv) | **7.7** [7.6..7.7] | 9.7 [9.5..9.9] | 9.6 [9.5..9.6] | 21.6 [21.4..22.2] | 50.5 [50.0..50.6] | 71.7 [71.4..74.4] | 15.2 [14.4..15.9] | 11.9 [11.9..12.5] |

## Parallel scaling and granularity

- **Strong scaling & M1 P-core/E-core knee ([font_cores.csv](font_cores.csv)):** `u8` `blood-native` runs `36.2 / 24.9 / 19.7 / 17.5 / 17.3 ms` at `1 / 2 / 4 / 6 / 8` workers (`2.09x` at 8w); 1-bit `solve-bit` with `Atomic<u64>` work-stealing scales cleanly across M1's 4P + 4E cores on 537M `berea.bit` (`124.7 ms` at 4w -> `100.4 ms` at 6w -> **87.5 ms** at 8w).
- **Weak scaling ([weak1.csv](weak1.csv), [weak2.csv](weak2.csv), [weak4.csv](weak4.csv)):** One fixed `32 x 724 x 724` Berea slab per worker runs in **27.3 / 32.6 / 45.2 ms** for `blood-native` at `1 / 2 / 4` workers (**60.4% weak efficiency**, **2.42x Gustafson scaled speedup**), compared to `63.9 / 85.4 / 126.8 ms` for Python `selective`.
- **Slab-depth granularity sweep ([berea_depth8.csv](berea_depth8.csv) to [berea_depth128.csv](berea_depth128.csv)):** On `Berea128` at 4 workers, `blood-native` runs `46.6 / 61.9 / 48.0 / 62.7 / 94.8 ms` with `2.68 / 1.10 / 0.58 / 0.51 / 0.47 MiB` retained at `d = 8 / 16 / 32 / 64 / 128`. `d = 32` (4 slabs matching 4 P-cores) sits at the sweet spot between parallel saturation and retained payload.

## Protocol and figures

Run `make reproduce && make reproduce-plots` on Apple Silicon to regenerate all 12 `u8` CSVs (420 verified trials, 100% SHA-256 matched against `reference`) into `out/` and fresh figures into `out/figures/`. Run `make plots` to regenerate the recorded figures in [results/figures/](figures/). Recorded on macOS 27.2.1, Apple M1 (4P+4E CPU, 7-core GPU, 8 GiB unified RAM), Blood 0.0.23 release mode, Swift/Metal WMO build, and Python 3.12 (`uv.lock`).
