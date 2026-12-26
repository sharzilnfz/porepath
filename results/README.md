# What the M1 measurements show

Porepath's native multithreaded SIMD Blood engine (`blood-native` and `adaptive`) runs **5.1x to 6.2x faster than whole-volume `cc3d`** through `porepath.py` (6.6x to 6.8x standalone) on sandstone while cutting peak tree RSS by **4.9x to 9.2x**. On the full **537-million-voxel Berea scan**, `pore-kernel solve` finishes in **338.9 ms at 37.6 MiB peak RSS** (13.6x smaller than the 512 MiB input volume).

## Storage between passes

| Volume | Selective (Py+LZ4) | Blood Native | Adaptive (Blood) | Packed-All (LZ4) | Dense Labels (LZ4) | Dense / Best |
|---|---:|---:|---:|---:|---:|---:|
| [Fontainebleau](font.csv) | 76,796 B | 102,635 B | 49,389 B | 1,054,223 B | 3,623,047 B | **73.4x** (47.2x Py) |
| [Berea crop](berea.csv) | 436,467 B | 605,691 B | 605,691 B | 3,272,086 B | 10,697,723 B | **24.5x** |
| [Fragmented control](fragmented.csv) | 558,451 B | 697,282 B | **0 B** | 597,014 B | 787,170 B | **Adaptive drops to 0 B** |

On fragmented inputs near the 3D percolation threshold, `adaptive` detects high run density (`>0.08` runs/voxel or `<50%` dominant share) and drops interior run storage to **0 bytes**, recomputing only those slabs in Pass 2.

## Runtime and peak memory (through `porepath.py` CLI)

Milliseconds, median of 5 shuffled trials (`[min..max]`), `depth=32`. Multi-worker CPU and hybrid methods use 4 workers. Standalone native `pore-kernel solve` avoids Python subprocess launch and runs in **15.2 ms** (`font`, 9.9 MiB RSS), **40.7 ms** (`Berea128`, 21.5 MiB RSS), **3.6 ms** (`random`, 7.4 MiB RSS), and **338.9 ms** (`berea.raw`, 37.6 MiB RSS).

| Volume | `blood-native` (4w) | `adaptive` (4w) | `recompute` (4w) | `selective` (Py, 4w) | `metal` (GPU) | `hybrid` (CPU+GPU) | `compressed` (4w) | `reference` (`cc3d`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Fontainebleau](font.csv) | **19.9** [19.5..20.0] | 20.3 [20.0..21.1] | 27.3 [27.2..28.5] | 48.9 [47.7..50.1] | 86.5 [83.1..149.1] | 102.5 [101.4..108.9] | 77.4 [75.7..85.0] | 100.7 [97.7..108.9] |
| [Berea crop](berea.csv) | 46.6 [44.1..56.3] | **44.7** [44.1..50.0] | 62.0 [61.3..65.9] | 124.9 [124.0..127.4] | 124.6 [123.3..158.3] | 173.2 [159.5..196.7] | 251.6 [236.1..277.0] | 275.7 [269.1..287.9] |
| [Fragmented](fragmented.csv) | **7.7** [7.6..7.7] | 9.7 [9.5..9.9] | 9.6 [9.5..9.6] | 21.6 [21.4..22.2] | 50.5 [50.0..50.6] | 71.7 [71.4..74.4] | 15.2 [14.4..15.9] | 11.9 [11.9..12.5] |

In-process Metal C-ABI (`libpore_metal.dylib` without fresh process startup) solves `random.raw` in **1.74 ms** (0.39 ms GPU), `font.raw` in **23.57 ms** (9.25 ms GPU), and `Berea128` in **94.07 ms** (22.43 ms GPU).

### Full 537-million-voxel Berea (`1024 x 724 x 724` = 512 MiB)

Both engines produced the exact output SHA-256 `9e351e8e716e7263ea531b5bdc56af8abe59298c0540796a59dd225841c0b12a` (`112,101,129` foreground voxels, `110,333,645` spanning voxels):

- **Blood Native (`w=4, d=32`):** **338.9 ms** `[337.2..347.9]` (wall 345.2 ms), **37.6 MiB** peak RSS (13.6x smaller than the 512 MiB input volume), `4.36 MB` retained exceptions, 1.58 billion voxels/s end-to-end.
- **Metal Auto-Slabbed (`slabs=16, d=64`):** **1,570.3 ms** (568.7 ms GPU), **91.2 MiB** host RSS, ~136 MiB reusable GPU buffer.

## Parallel scaling and granularity

- **Strong scaling & M1 P-core/E-core knee ([font_cores.csv](font_cores.csv)):** `blood-native` runs `36.2 / 24.9 / 19.7 / 17.5 / 17.3 ms` at `1 / 2 / 4 / 6 / 8` workers (`2.09x` at 8 workers, `1.84x` at 4 workers including ~4 ms subprocess launch). Python `selective` reaches `48.8 ms` at 4 workers and regresses to `49.9 ms` at 8 workers as slabs spill onto slower Icestorm E-cores.
- **Weak scaling ([weak1.csv](weak1.csv), [weak2.csv](weak2.csv), [weak4.csv](weak4.csv)):** One fixed `32 x 724 x 724` Berea slab per worker runs in **27.3 / 32.6 / 45.2 ms** for `blood-native` at `1 / 2 / 4` workers (**60.4% weak efficiency**, **2.42x Gustafson scaled speedup**), compared to `63.9 / 85.4 / 126.8 ms` for Python `selective`.
- **Slab-depth granularity sweep ([berea_depth8.csv](berea_depth8.csv) to [berea_depth128.csv](berea_depth128.csv)):** On `Berea128` at 4 workers, `blood-native` runs `46.6 / 61.9 / 48.0 / 62.7 / 94.8 ms` with `2.68 / 1.10 / 0.58 / 0.51 / 0.47 MiB` retained at `d = 8 / 16 / 32 / 64 / 128`. `d = 32` (4 slabs matching 4 P-cores) sits at the sweet spot between parallel saturation and retained payload.

## Protocol and figures

Run `make reproduce && make reproduce-plots` on Apple Silicon to regenerate all 12 CSVs (420 verified trials, 100% SHA-256 matched against `reference`) into `out/` and fresh figures into `out/figures/`. Run `make plots` to regenerate the recorded figures in [results/figures/](figures/). Recorded on macOS 27.2.1, Apple M1 (4P+4E CPU, 7-core GPU, 8 GiB unified RAM), Blood 0.0.23 release mode, Swift/Metal WMO build, and Python 3.12 (`uv.lock`).
