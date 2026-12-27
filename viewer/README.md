# Porepath WebGL Viewer

Run `make demo` at the repository root to build `out/site/`, then open `out/site/offline.html` directly in a WebGL browser or serve `out/site/` over HTTP.

## Bundling Presets & Benchmark Charts

`make_view.py` builds a static site plus a self-contained `offline.html` from any result directory, collects `results/*.csv` into `benchmarks.json`, and supports multi-rock presets:

```bash
uv run python make_view.py out/demo out/site \
  --preset Berea=out/demo_berea \
  --preset Fragmented=out/demo_frag
```

When the primary volume exceeds 8 MiB, `make_view.py` warns on `stderr` and skips `offline.html` while still producing the HTTP static site.

## Optional Live Execution Server (`serve_live.py`)

Serve `out/site` with the local live bridge to run Porepath from the browser:

```bash
uv run python serve_live.py --site out/site --port 8449
```

When `./api/live` responds, the viewer reveals a **Run Live** button in the top bar that executes `porepath.py` against whitelisted local datasets (`Fontainebleau`, `Berea96`, `random`, `font`), verifies the output SHA-256 against the reference solution, records a session comparison table, and loads the volume into the 3D viewport.

## Expected Data Contract

On load (and when clicking **Reload**), the viewer fetches relative `./result.json` and `./volume.bin`:

- `GET ./result.json` — includes `shape`, `foreground`, `spanning`, `seconds`, `workers`, `method`, `name`, plus optional telemetry (`depth`, `slabs`, `runs`, `local_components`, `spanning_networks`, `retained_run_bytes`, `corrected_voxels`, `scan_s`, `stitch_s`, `resolve_s`, `render_s`, `write_s`, `adaptive_recompute_slabs`).
- `GET ./volume.bin` — raw unsigned 8-bit bytes in C-order (`[z][y][x]`, length `Z * Y * X`):
  - `0` — Rock (solid matrix)
  - `1` — Isolated / non-spanning pore (warm amber)
  - `2` — Spanning / percolating pore (teal)

Large volumes whose full-resolution voxel mesh exceeds 384 MiB (such as full `300×288×288` Fontainebleau) automatically fall back to a `2×` stride-downsampled 3D preview while keeping all 2D orthogonal slices at full native resolution.

## Controls & Shortcuts

- **3D Viewport**: Left-drag to orbit, Right-drag or `Shift`+drag to pan (orthonormal camera axes including Top view), Scroll/pinch to zoom.
- **Hotkeys**: `1`–`4` / `R` camera presets, `S` toggle parallel Z-slab seam planes, `B` open Benchmarks & Scaling charts, `[` / `]` step slices, `Space` play/pause slice sweep.
- **2D Slice & Profile**: Switch `Z`/`Y`/`X` axes, hover to inspect `(x, y, z)` coordinates, click or drag directly on the Axis Pore Profile sparkline to scrub slices, or enable **Sync 3D clipping plane**.
