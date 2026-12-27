"""Build a static directory and portable offline HTML with presets & benchmarks."""

import argparse
import csv
import json
import re
import shutil
import sys
from base64 import b64encode
from pathlib import Path

MAX_OFFLINE_BYTES = 8 * 1024**2
LOCAL_IMPORT_RE = re.compile(r"""(\bfrom\s+|\bimport\s+)(['"])\./([^'"]+\.js)\2""")

BENCH_NAMES = {
    "font": "Fontainebleau (300×288×288)",
    "font_cores": "Fontainebleau P/E-core sweep (1..8w)",
    "berea": "Berea crop (128×724×724)",
    "fragmented": "Fragmented control (96³)",
    "weak1": "Weak scaling 1w (32×724²)",
    "weak2": "Weak scaling 2w (64×724²)",
    "weak4": "Weak scaling 4w (128×724²)",
    "berea_depth8": "Berea granularity d=8 (16 slabs)",
    "berea_depth16": "Berea granularity d=16 (8 slabs)",
    "berea_depth32": "Berea granularity d=32 (4 slabs)",
    "berea_depth64": "Berea granularity d=64 (2 slabs)",
    "berea_depth128": "Berea granularity d=128 (1 slab)",
}


def _safe_script_json(obj, **kwargs) -> str:
    """Serialize JSON safely for inline <script> blocks (blocks </script> XSS)."""
    raw = json.dumps(obj, **kwargs)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "preset"


def _parse_float(val: str):
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_int(val: str):
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


def collect_benchmarks(results_dir: Path | None) -> dict | None:
    if not results_dir or not results_dir.is_dir():
        return None
    csv_files = sorted(results_dir.glob("*.csv"))
    if not csv_files:
        return None

    datasets = {}
    for path in csv_files:
        rows = []
        with path.open(newline="", encoding="utf-8") as fh:
            for raw in csv.DictReader(fh):
                sec = _parse_float(raw.get("seconds", ""))
                if sec is None:
                    continue
                rows.append(
                    {
                        "round": _parse_int(raw.get("round", "")) or 1,
                        "method": (raw.get("method") or "").strip(),
                        "workers": _parse_int(raw.get("workers", "")) or 1,
                        "depth": _parse_int(raw.get("depth", "")),
                        "seconds": sec,
                        "wall_seconds": _parse_float(raw.get("wall_seconds", "")),
                        "peak_rss_mb": _parse_float(raw.get("peak_rss_mb", "")),
                        "retained_run_bytes": _parse_int(
                            raw.get("retained_run_bytes", "")
                        ),
                        "foreground": _parse_int(raw.get("foreground", "")),
                        "spanning": _parse_int(raw.get("spanning", "")),
                        "sha256": (raw.get("sha256") or "").strip(),
                        "verified": (raw.get("verified") or "").strip().lower()
                        == "true",
                    }
                )
        if rows:
            stem = path.stem
            datasets[stem] = {
                "name": BENCH_NAMES.get(stem, stem),
                "rows": rows,
            }

    if not datasets:
        return None
    return {
        "generated_from": [p.name for p in csv_files],
        "datasets": datasets,
    }


def _parse_preset_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected NAME=DIR for --preset, got: {spec!r}")
    label, folder = spec.split("=", 1)
    label = label.strip()
    path = Path(folder.strip())
    if not label:
        raise ValueError(f"Empty preset name in: {spec!r}")
    return label, path


def _bundle_inline_js(js_dir: Path, entry: str = "app.js") -> str:
    """Rewrite local ./foo.js ES module imports to base64 data URIs in topological order."""
    sources: dict[str, str] = {
        p.name: p.read_text(encoding="utf-8") for p in sorted(js_dir.glob("*.js"))
    }
    if entry not in sources:
        raise FileNotFoundError(f"Missing JS entry point: {js_dir / entry}")

    deps: dict[str, list[str]] = {}
    for name, code in sources.items():
        found = []
        for match in LOCAL_IMPORT_RE.finditer(code):
            dep = match.group(3)
            if dep not in sources:
                raise FileNotFoundError(
                    f"Module {name!r} imports missing local module {dep!r}"
                )
            if dep not in found:
                found.append(dep)
        deps[name] = found

    order: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(mod: str):
        if mod in visited:
            return
        if mod in visiting:
            raise ValueError(f"Circular JS module import involving {mod!r}")
        visiting.add(mod)
        for dep in deps[mod]:
            visit(dep)
        visiting.remove(mod)
        visited.add(mod)
        order.append(mod)

    visit(entry)

    data_uris: dict[str, str] = {}

    def rewrite(code: str) -> str:
        return LOCAL_IMPORT_RE.sub(
            lambda m: f"{m.group(1)}{_safe_script_json(data_uris[m.group(3)])}",
            code,
        )

    for mod in order:
        rewritten = rewrite(sources[mod])
        if mod == entry:
            return rewritten
        data_uris[mod] = (
            "data:text/javascript;base64," + b64encode(rewritten.encode("utf-8")).decode()
        )

    raise RuntimeError(f"Entry module {entry!r} was not emitted")


def bundle(
    result: Path,
    site: Path,
    presets: list[tuple[str, Path]] | None = None,
    results_dir: Path | None = None,
):
    src = Path(__file__).resolve().parent / "viewer"
    site.mkdir(exist_ok=True, parents=True)

    js_dest = site / "js"
    if js_dest.exists():
        shutil.rmtree(js_dest)

    for path in (src / "index.html", src / "styles.css", *src.rglob("*.js")):
        dest = site / path.relative_to(src)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)

    for name in ("result.json", "volume.bin"):
        shutil.copyfile(result / name, site / name)

    primary_meta = json.loads((result / "result.json").read_text(encoding="utf-8"))
    primary_label = str(primary_meta.get("name") or result.name)

    preset_entries = [
        {
            "id": "primary",
            "label": primary_label,
            "result": "./result.json",
            "volume": "./volume.bin",
            "shape": primary_meta.get("shape"),
            "method": primary_meta.get("method"),
        }
    ]
    offline_preset_sources: list[tuple[dict, Path]] = [(preset_entries[0], result)]

    presets_root = site / "presets"
    if presets_root.exists():
        shutil.rmtree(presets_root)

    seen_ids = {"primary"}
    for label, pdir in presets or []:
        if not (pdir / "result.json").is_file() or not (pdir / "volume.bin").is_file():
            print(
                f"Warning: skipping preset {label!r} ({pdir}): missing result.json or volume.bin",
                file=sys.stderr,
            )
            continue
        pid = _slug(label)
        while pid in seen_ids:
            pid += "-2"
        seen_ids.add(pid)
        dest_dir = presets_root / pid
        dest_dir.mkdir(exist_ok=True, parents=True)
        for name in ("result.json", "volume.bin"):
            shutil.copyfile(pdir / name, dest_dir / name)
        pmeta = json.loads((pdir / "result.json").read_text(encoding="utf-8"))
        entry = {
            "id": pid,
            "label": label,
            "result": f"./presets/{pid}/result.json",
            "volume": f"./presets/{pid}/volume.bin",
            "shape": pmeta.get("shape"),
            "method": pmeta.get("method"),
        }
        preset_entries.append(entry)
        offline_preset_sources.append((entry, pdir))

    (site / "presets.json").write_text(
        json.dumps({"presets": preset_entries}, indent=2) + "\n", encoding="utf-8"
    )

    if results_dir is None:
        default_results = Path(__file__).resolve().parent / "results"
        if default_results.is_dir():
            results_dir = default_results
    benchmarks = collect_benchmarks(results_dir)
    bench_file = site / "benchmarks.json"
    if benchmarks is not None:
        bench_file.write_text(
            json.dumps(benchmarks, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    else:
        bench_file.unlink(missing_ok=True)

    offline = site / "offline.html"
    offline.unlink(missing_ok=True)
    vol_size = (result / "volume.bin").stat().st_size
    if vol_size > MAX_OFFLINE_BYTES:
        print(
            f"Warning: skipping offline.html because volume.bin is "
            f"{vol_size / (1024**2):.1f} MiB (limit {MAX_OFFLINE_BYTES // (1024**2)} MiB).",
            file=sys.stderr,
        )
        return

    # Data URLs keep the original ES module scopes when opened via file://.
    app = _bundle_inline_js(src / "js", "app.js")

    html = (
        (src / "index.html")
        .read_text(encoding="utf-8")
        .replace(
            '<link rel="stylesheet" href="styles.css" />',
            "<style>" + (src / "styles.css").read_text(encoding="utf-8") + "</style>",
        )
    )

    embedded = {
        key: b64encode((result / name).read_bytes()).decode()
        for key, name in [("metadata", "result.json"), ("payload", "volume.bin")]
    }
    preamble = ["globalThis.porepathData=" + _safe_script_json(embedded) + ";"]

    if benchmarks is not None:
        preamble.append(
            "globalThis.porepathBenchmarks="
            + _safe_script_json(benchmarks, separators=(",", ":"))
            + ";"
        )

    if len(offline_preset_sources) > 1:
        embedded_presets = []
        used_bytes = vol_size
        for entry, pdir in offline_preset_sources:
            if entry["id"] == "primary":
                embedded_presets.append(
                    {
                        "id": entry["id"],
                        "label": entry["label"],
                        "shape": entry["shape"],
                        "method": entry["method"],
                        "usePrimaryData": True,
                    }
                )
                continue
            psize = (pdir / "volume.bin").stat().st_size
            if used_bytes + psize > MAX_OFFLINE_BYTES:
                print(
                    f"Warning: omitting preset {entry['label']!r} from offline.html "
                    f"(would exceed {MAX_OFFLINE_BYTES // (1024**2)} MiB offline budget).",
                    file=sys.stderr,
                )
                continue
            used_bytes += psize
            embedded_presets.append(
                {
                    "id": entry["id"],
                    "label": entry["label"],
                    "shape": entry["shape"],
                    "method": entry["method"],
                    "metadata": b64encode((pdir / "result.json").read_bytes()).decode(),
                    "payload": b64encode((pdir / "volume.bin").read_bytes()).decode(),
                }
            )
        if len(embedded_presets) > 1:
            preamble.append(
                "globalThis.porepathPresets="
                + _safe_script_json(embedded_presets)
                + ";"
            )

    app = "\n".join(preamble) + "\n" + app
    html = html.replace(
        '<script type="module" src="js/app.js"></script>',
        '<script type="module">' + app + "</script>",
    )
    offline.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("site", type=Path)
    parser.add_argument(
        "--preset",
        "--presets",
        dest="presets",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Additional result directory to bundle as a one-click preset",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Directory of benchmark CSVs (defaults to repo results/ if present)",
    )
    cfg = parser.parse_args()
    parsed_presets = [_parse_preset_arg(s) for s in cfg.presets]
    bundle(cfg.result, cfg.site, presets=parsed_presets, results_dir=cfg.results)
