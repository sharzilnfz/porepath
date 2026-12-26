# Porepath WebGL viewer

Run `make demo` at the repository root. Open `out/site/offline.html` in a WebGL browser. For the HTTP version run `make serve` and open http://127.0.0.1:8449.

## Expected Data Contract

On load (and when clicking **Reload**), the viewer fetches:

- `GET /result.json`
  ```json
  {
    "shape": [96, 96, 96],
    "foreground": 214320,
    "spanning": 168400,
    "seconds": 0.412,
    "workers": 8,
    "method": "parallel_union_find",
    "name": "sandstone_96"
  }
  ```
- `GET /volume.bin` — raw unsigned 8-bit bytes in C-order (`[z][y][x]`, length `Z * Y * X`):
  - `0` — Rock (solid matrix)
  - `1` — Isolated / disconnected pore (warm amber)
  - `2` — Spanning / percolating pore (teal)

All displayed metrics, composition bars, and per-slice axis profiles are computed directly from `result.json` and `volume.bin`. If `volume.bin` counts disagree with `result.json`, the inspector displays a diagnostic warning.

## Loading Another Pair from Disk

Click **Load Local Pair** in the top bar (or drag and drop files anywhere onto the workspace) and provide both a `.json` result file and its matching `.bin` volume file—either selected together or dropped one after the other.

## Controls & Shortcuts

- **3D Viewport**
  - Left-drag: Orbit camera
  - Right-drag or `Shift` + drag: Pan
  - Scroll / pinch: Zoom
  - `1` / `2` / `3` / `4` / `R`: Iso / Front / Top / Side / Reset camera
  - Switch between **Voxel Mesh** (surface-culled with 4-corner ambient occlusion) and **Point Cloud**
  - Filter **All Pores**, **Spanning**, or **Isolated**
  - Toggle **Box** (wireframe bounds + RGB axes) and **3D Slice** (embedded orthogonal slice plane)
- **2D Slice & Clipping**
  - Switch orthogonal axis (`Z`, `Y`, `X`), scrub slices, or sweep with `Space`
  - `[` / `]`: Step previous / next slice
  - Hover the 2D slice canvas to inspect exact `(x, y, z)` coordinates and voxel class
  - Enable **Sync 3D clipping plane to active 2D slice** or adjust independent `X`, `Y`, `Z` clipping ranges
