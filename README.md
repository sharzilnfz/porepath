# Porepath

**Which connected pores reach both faces of a rock?** Porepath computes an exact binary spanning-pore map on a segmented 3D scan using a native multithreaded SIMD Blood engine (`u8` and 1-bit bit-packed `solve-bit`), a Python/Blood slab pipeline, an **Exact 6-Connected Hybrid `2x2x2` Block Union-Find (`H6-BUF`)** Apple Metal GPU engine (`pore-metal` and `libpore_metal.dylib`), and a cooperative CPU+GPU hybrid scheduler.

![Fontainebleau sandstone in the Porepath viewer, with a 3D pore network and a 2D cross section](docs/images/fontainebleau.png)

In this 96³ Fontainebleau sample, **99.57% of pore voxels** belong to a network that reaches both Z faces. Teal shows those networks, including their branches. Amber shows pores in all other networks.

| Berea sandstone · 96³ | Fragmented control · 96³ |
| --- | --- |
| ![Berea cutaway with slab boundaries and a matching cross section](docs/images/berea.png) | ![Synthetic volume with small teal regions among mostly amber pores](docs/images/fragmented.png) |
| **90.02%** of pore voxels belong to spanning networks. The cutaway shows the boundaries between slabs. | **19.65%** belong to spanning networks, even though this sample has higher porosity than Berea. |

## Performance on an 8 GiB Apple M1

- **1-bit bit-packed mode (exact 6-connectivity):** Blood `solve-bit` solves the full **537-million-voxel Berea scan in 87.5 ms (6.13 Gvox/s)** at **46.3 MiB RSS** (`32.2 MiB` at `w=4`), Fontainebleau in **4.20 ms (5.93 Gvox/s, 8.56 MiB RSS)**, and Berea128 in **11.04 ms (6.08 Gvox/s)**. Apple Metal `H6-BUF` solves all 537M voxels in **ONE whole-volume GPU pass** in **60.7 ms GPU (8.84 Gvox/s)** and **81.2 ms C-ABI wall** (55.9x faster than the original Metal baseline).
- **`u8` byte-per-voxel mode:** Blood `blood-native`/`adaptive` runs **5.1x to 6.2x faster than whole-volume `cc3d`** through `porepath.py` (6.6x to 6.8x standalone), solving full 537M Berea in **326.6 ms at 37.6 MiB peak RSS** (13.6x smaller than the 512 MiB input). Streamed whole-volume `H6-U8` Metal solves 537M `berea.raw` in **150 ms GPU / 481 ms wall**.

<details>
<summary>View the benchmark dashboard for 420 verified trials</summary>

![Dashboard comparing retained labels, runtime, scaling and output verification by dataset](docs/images/benchmarks.png)

</details>

## Try the interactive demo

Install [uv](https://docs.astral.sh/uv/) and [Blood 0.0.23](https://github.com/anomalyco/blood/releases/tag/v0.0.23). On the tested M1, the compiler lives at `~/.blood/bin/blood` (override with `make BLOOD=/path/to/blood demo`).

```sh
uv sync --locked --python 3.12
make demo
open out/site/offline.html
```

`make demo` downloads checksum-verified public data, analyzes the 96³ Fontainebleau, Berea (when `data/Berea96.raw` is present), and Fragmented presets, bundles the verified benchmark CSVs, and builds `out/site/offline.html`. Drag to orbit, toggle `Slabs` (`S`) to inspect worker-colored Z-slab boundaries, click `Benchmarks` (`B`) for interactive scaling charts, switch presets in the topbar, or start the live local execution server with `make serve-live` at `http://127.0.0.1:8449`. See the [viewer guide](viewer/README.md).

## Analyze any volume (`u8` or 1-bit bit-packed)

```sh
make build
# Standard 1-byte-per-voxel mode (0=solid, 1=pore -> 0/1/2 output)
./pore-kernel solve data/font.raw 300 288 288 out/blood.bin 4 32 selective
uv run python porepath.py data/font.raw 300 288 288 --method blood-native --workers 4 --depth 32 --out out/full
uv run python porepath.py data/font.raw 300 288 288 --method reference --out out/ref
cmp out/full/volume.bin out/ref/volume.bin

# 1-bit row-aligned 64-bit mode (6.13 Gvox/s Blood CPU / 8.84 Gvox/s Metal H6-BUF)
./pore-kernel solve-bit data/berea.bit 1024 724 724 out/berea.span.bit 8 32 selective
./metal/pore-metal --bitpacked data/berea.bit 1024 724 724 out/berea_gpu.span.bit --json
cmp out/berea.span.bit out/berea_gpu.span.bit
uv run python porepath.py data/font.bit 300 288 288 --bitpacked --method blood-native --workers 6 --depth 32 --out out/font_bit
```

Standard `u8` input is headerless in Z, Y, X order with X fastest (`0` = solid, `1` = pore). Bit-packed `.bit` input packs 64 X-voxels per little-endian `u64` (`W = (X + 63) / 64` words per row, 8-byte aligned), and `.span.bit` outputs 1 bit per voxel where `in_bit + span_bit` reproduces the exact `0/1/2` classification losslessly.

## How the algorithms work

1. **Parallel SIMD & 1-bit Blood slab labeling.** Worker threads read positioned L2-resident strips in [kernel/solve.blood](kernel/solve.blood) (`u8`) or [kernel/solve_bit.blood](kernel/solve_bit.blood) (1-bit), extract runs via `std.simd.u8x16` ([kernel/ccl.blood](kernel/ccl.blood)) or bit-parallel `m & ~((m << 1) | prev)` 64-bit masks + NEON `u8x16.popcount` ([kernel/bit_ccl.blood](kernel/bit_ccl.blood)), and resolve 6-connected components via depth-1 zero-store union-find with `Atomic<u64>` work-stealing across M1 P-cores and E-cores.
2. **Dominant omission and adaptive gating.** Each slab makes its most frequent local label by run count the default and retains only delta-varint exception runs. In `adaptive` mode, fragmented slabs (`>0.08` runs/voxel or `<50%` dominant share) retain 0 interior bytes and recompute in Pass 2.
3. **Exact 6-Connected Hybrid `2x2x2` Block Union-Find (`H6-BUF`) on Metal GPU.** Empirical analysis shows 99.77% to 99.95% of `2x2x2` blocks in permeable sandstone have at most one 6-connected component. [metal/H6Shaders.swift](metal/H6Shaders.swift) and [metal/H6Engine.swift](metal/H6Engine.swift) collapse every single-component block to 1 UF node (`8x` fewer nodes) while redirecting the rare 0.05% to 0.23% multi-component blocks (and up to 39.5% on random percolation volumes) via bit-31 into an exact overflow table driven by a 256-pattern constant LUT, fitting all 537M voxels of Berea in one whole-volume GPU pass.
4. **Streaming reconstruction.** Pass 2 rereads input in 512 KiB L2-resident chunks, paints all pore voxels with the default label's final status, flips only differing exception runs, tallies counts in registers, and writes output in parallel.

## Methods and reproduction

| CLI method | Computation |
|---|---|
| `blood-native` | All-Blood multithreaded SIMD engine (`u8` or `--bitpacked` 1-bit) |
| `adaptive` | All-Blood engine with run-density gate (0 retained bytes on fragmented slabs; `u8` or `--bitpacked`) |
| `recompute` | All-Blood engine retaining 0 interior bytes (`u8` or `--bitpacked`) |
| `selective` | Python scheduler + Blood single-slab subprocess + delta/byte-shuffle LZ4 codec |
| `packed-all` | Python scheduler + Blood + LZ4 codec keeping every run |
| `all-runs` | Python scheduler + Blood retaining raw run triples |
| `compressed` | `cc3d` per slab, narrowest unsigned label type, LZ4 |
| `reference` | Whole-volume `cc3d` + intersection of outer Z faces |
| `metal` | [Swift/Metal](metal/README.md) `H6-BUF` (`--bitpacked` & `u8` >= 2M vox), auto-slabbed + C-ABI dylib |
| `hybrid` | Cooperative Apple Silicon UMA scheduler (Metal GPU + Blood CPU workers) |

```sh
make check
make gpu && make -C metal test
make reproduce
make reproduce-plots
uv run python check_view.py
```

`make reproduce` runs all 420 `u8` benchmark trials into `out/` (leaving `results/` untouched) across Fontainebleau, Berea128, Fragmented control, P-core/E-core (`1..8` workers), slab depth (`8..128`), and weak scaling (`weak1/2/4`). See [results/README.md](results/README.md) and [results/figures/](results/figures/).

## Prior work and data

[Doube (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8074980/), [LSL3D (2022)](https://doi.org/10.1007/978-3-031-13324-4_12), [Allegretti et al. BUF/BKE (2020)](https://doi.org/10.1109/TPDS.2019.2958901), [PoreSpy](https://porespy.org/examples/filters/reference/trim_nonpercolating_paths.html), [cc3d](https://seunglab.org/connected-components-3d/docs/api/), and [tilewise-ccl](https://pypi.org/project/tilewise-ccl/) cover related 3D CCL and spanning-pore methods. Benchmark scans come from [Andrä et al. (2013)](https://doi.org/10.1016/j.cageo.2012.09.005) via [drp-benchmarks](https://github.com/fkrzikalla/drp-benchmarks).
