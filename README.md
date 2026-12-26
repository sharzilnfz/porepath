# Porepath

**Which connected pores reach both faces of a rock?** Porepath computes an exact binary membership map on a segmented 3D scan. Its Blood kernel and parallel Python scheduler run on a laptop. A separate Metal implementation uses the Apple GPU.

A researcher can screen a sample before modeling transport. Teal marks every region that touches both Z faces, including branches. Amber marks all other pore space. The result describes the supplied segmentation and direction. Permeability and flow rate require a physical model.

## Try a real scan

Install [uv](https://docs.astral.sh/uv/) and [Blood 0.0.23](https://github.com/anomalyco/blood/releases/tag/v0.0.23). On the tested M1, the compiler lives at `~/.blood/bin/blood`. To override it, use `make BLOOD=/path/to/blood demo`.

```sh
uv sync --locked --python 3.12
make demo
open out/site/offline.html
```

The first run downloads a checksum-verified 1.1 MB public scan. The viewer shows its central 96³ crop, analyzed with the **crop boundaries** as inlet and outlet. The crop and full scan answer different questions. Drag to orbit, switch between pore classes, and move the orthogonal slice. Use `make serve` for HTTP at http://127.0.0.1:8449. See the [viewer guide](viewer/README.md).

## Analyze another volume

```sh
make build
uv run python porepath.py data/font.raw 300 288 288 --workers 4 --depth 32 --out out/full
uv run python porepath.py data/font.raw 300 288 288 --method reference --out out/ref
cmp out/full/volume.bin out/ref/volume.bin
```

Input is an immutable, headerless byte per voxel in Z, Y, X order with X fastest. Zero means solid, one means pore. Pre-segment grayscale scans first. The output directory receives `result.json` and a same-size `volume.bin` where 0 means rock, 1 means non-spanning pore and 2 means spanning pore. For small results run `uv run python make_view.py out/full out/inspect` with your own result folder. Offline export requires at most 8 MiB of classified voxels. Large meshes need a crop. The analysis runs independently of WebGL.

## What the algorithm does

1. Independent Blood processes read positioned slices of the input. [The kernel](kernel/main.blood) groups consecutive pore voxels along X. Overlaps with the previous row and plane determine connectivity by union-find. Only face neighbors count.
2. [The scheduler](engine.py) joins neighboring slab faces. A local label's global root must occur on both outer faces to qualify.
3. In each slab the most frequent label **by run count** becomes the default. [The codec](codec.py) records only other runs, delta-encodes starts, packs byte planes and compresses with LZ4.
4. Reopen the original mask. Give all pore voxels the default label's final status. Change a retained run only if its status differs. Every pore voxel belongs to one run. Every omitted run has the default status, so this is lossless even if the dominant region reaches neither face.

The method trades a second input read for a smaller retained label representation. It still scans the entire input and writes every output byte. Concurrent workers bound active slab count. Their transient run tables, face arrays, the global merge graph and retained data can still grow. Fragmented inputs can exhaust memory. Start with one worker and shallow slabs when uncertain.

## Compare methods

| CLI method | Computation |
|---|---|
| `selective` | Blood, omit the dominant label, pack exceptions |
| `packed-all` | Same Blood kernel and codec, keep every run |
| `all-runs` | Blood, retain every uncompressed run triple |
| `compressed` | cc3d per slab, narrowest unsigned label type, LZ4 |
| `reference` | Whole-volume cc3d plus intersection of face labels |
| `metal` | [Swift and Apple Metal](metal/README.md), whole-volume GPU union-find |

```sh
make check
make benchmark
# Optional Apple GPU, with Xcode command line tools
make gpu
make -C metal test
uv run python porepath.py data/font.raw 300 288 288 --method metal --out out/gpu
make reproduce
```

`make benchmark` runs the CPU study. `make reproduce` runs the full M1 matrix, downloads the Berea scan, generates a fragmented control and repeats a fixed slab for weak scaling. It writes CSVs to `out/` and leaves the [recorded results](results/README.md) untouched. Reserve about 1 GB of working disk space. Whole-volume Metal needs roughly 5.25 bytes per voxel plus overhead in unified memory. Metal and WebGL do different jobs. The GPU is optional for analysis.

For the viewer smoke test run `uv run playwright install chromium`, then `uv run python check_view.py` after `make demo`. Set `CHROMIUM` to use an existing executable.

## Prior work and data

[Doube](https://pmc.ncbi.nlm.nih.gov/articles/PMC8074980/) describes parallel 3D labeling. [LSL3D](https://doi.org/10.1007/978-3-031-13324-4_12) exploits runs. [PoreSpy](https://porespy.org/examples/filters/reference/trim_nonpercolating_paths.html) computes this kind of spanning mask. [cc3d](https://seunglab.org/connected-components-3d/docs/api/) offers compressed stacks, and [tilewise-ccl](https://pypi.org/project/tilewise-ccl/) can relabel tiles. Porepath investigates the cost of omitting one local label for binary reconstruction. Publication priority remains open. The LZ4 comparison is our implementation, not a benchmark against Crackle or all of these projects.

[Andrä et al.](https://doi.org/10.1016/j.cageo.2012.09.005) provide the [benchmark data](https://github.com/fkrzikalla/drp-benchmarks). The importer treats stored value zero as foreground for Fontainebleau Exxon and Berea Stanford. Check phase definitions and orientation before a scientific interpretation. Raw scans and generated volumes remain local.
