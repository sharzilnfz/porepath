# Porepath

**Which connected pores reach both faces of a rock?** Porepath computes an exact binary spanning-pore map on a segmented 3D scan using a native multithreaded SIMD Blood engine (`blood-native` and `adaptive`), a Python/Blood slab pipeline, an auto-slabbed Apple Metal GPU engine (`pore-metal` and `libpore_metal.dylib`), and a cooperative CPU+GPU hybrid scheduler.

Teal marks every pore component touching both Z faces, including branches. Amber marks isolated or dead-end pore space. On an 8 GiB Apple M1, Porepath solves the full **537-million-voxel Berea sandstone scan in 339 ms at 37.6 MiB peak RSS** (13.6x smaller than the 512 MiB input volume). Across the timed sandstone CSV benchmarks, `blood-native` and `adaptive` run **5.1x to 6.2x faster than whole-volume `cc3d`** through `porepath.py` (6.6x to 6.8x standalone) while cutting peak tree RSS by **4.9x to 9.2x** and matching the reference output byte for byte.

## Try the interactive demo

Install [uv](https://docs.astral.sh/uv/) and [Blood 0.0.23](https://github.com/anomalyco/blood/releases/tag/v0.0.23). On the tested M1, the compiler lives at `~/.blood/bin/blood` (override with `make BLOOD=/path/to/blood demo`).

```sh
uv sync --locked --python 3.12
make demo
open out/site/offline.html
```

`make demo` downloads checksum-verified public data, analyzes the 96³ Fontainebleau, Berea (when `data/Berea96.raw` is present), and Fragmented presets, bundles the verified benchmark CSVs, and builds `out/site/offline.html`. Drag to orbit, toggle `Slabs` (`S`) to inspect worker-colored Z-slab boundaries, click `Benchmarks` (`B`) for interactive scaling charts, switch presets in the topbar, or start the live local execution server with `make serve-live` at `http://127.0.0.1:8449`. See the [viewer guide](viewer/README.md).

## Analyze any volume

```sh
make build
./pore-kernel solve data/font.raw 300 288 288 out/blood.bin 4 32 selective
uv run python porepath.py data/font.raw 300 288 288 --method blood-native --workers 4 --depth 32 --out out/full
uv run python porepath.py data/font.raw 300 288 288 --method reference --out out/ref
cmp out/full/volume.bin out/ref/volume.bin
```

Input is an immutable, headerless byte per voxel in Z, Y, X order with X fastest (`0` = solid, `1` = pore). Output receives `result.json` (including per-phase timings `scan_s`, `stitch_s`, `resolve_s`, `render_s`, `write_s`) and `volume.bin` (`0` = rock, `1` = non-spanning pore, `2` = spanning pore).

## How the algorithm works

1. **Parallel SIMD slab labeling.** Worker threads read positioned L2-resident strips in [kernel/solve.blood](kernel/solve.blood), scan 32 bytes per step with `std.simd.u8x16` in [kernel/ccl.blood](kernel/ccl.blood), pack runs as `(len << 32) | start`, and resolve 6-connected components via union-find.
2. **Dominant omission and adaptive gating.** Each slab makes its most frequent local label by run count the default and retains only delta-varint exception runs. In `adaptive` mode, fragmented slabs (`>0.08` runs/voxel or `<50%` dominant share) retain 0 interior bytes and recompute in Pass 2 instead of materializing large run tables.
3. **Boundary stitching.** Adjacent slab faces are joined by union-find; only global roots touching both outer Z faces qualify.
4. **Streaming reconstruction.** Pass 2 rereads input in 512 KiB L2-resident chunks, paints all pore voxels with the default label's final status, flips only differing exception runs, tallies counts in registers, and writes output in parallel.

## Methods and reproduction

| CLI method | Computation |
|---|---|
| `blood-native` | All-Blood multithreaded SIMD engine (`std.tasks` + L2 streaming + selective exceptions) |
| `adaptive` | All-Blood engine with run-density gate (0 retained bytes on fragmented slabs) |
| `recompute` | All-Blood engine retaining 0 interior bytes (recomputes Pass 2) |
| `selective` | Python scheduler + Blood single-slab subprocess + delta/byte-shuffle LZ4 codec |
| `packed-all` | Python scheduler + Blood + LZ4 codec keeping every run |
| `all-runs` | Python scheduler + Blood retaining raw run triples |
| `compressed` | `cc3d` per slab, narrowest unsigned label type, LZ4 |
| `reference` | Whole-volume `cc3d` + intersection of outer Z faces |
| `metal` | [Swift/Metal](metal/README.md) `32x8x4` SIMD-ballot tile UF, auto-slabbed + C-ABI dylib |
| `hybrid` | Cooperative Apple Silicon UMA scheduler (Metal GPU + Blood CPU workers) |

```sh
make check
make gpu && make -C metal test
make reproduce
make reproduce-plots
uv run python check_view.py
```

`make reproduce` runs all 420 benchmark trials into `out/` (leaving `results/` untouched) across Fontainebleau, Berea128, Fragmented control, P-core/E-core (`1..8` workers), slab depth (`8..128`), and weak scaling (`weak1/2/4`). `make reproduce-plots` plots `out/*.csv` into `out/figures/`; `make plots` regenerates [results/figures/](results/figures/) from the recorded CSVs in [results/README.md](results/README.md).

## Prior work and data

[Doube (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8074980/), [LSL3D (2022)](https://doi.org/10.1007/978-3-031-13324-4_12), [PoreSpy](https://porespy.org/examples/filters/reference/trim_nonpercolating_paths.html), [cc3d](https://seunglab.org/connected-components-3d/docs/api/), and [tilewise-ccl](https://pypi.org/project/tilewise-ccl/) cover related 3D CCL and spanning-pore methods. Benchmark scans come from [Andrä et al. (2013)](https://doi.org/10.1016/j.cageo.2012.09.005) via [drp-benchmarks](https://github.com/fkrzikalla/drp-benchmarks).
