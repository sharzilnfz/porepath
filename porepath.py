"""Command line entry point. Coordinates are always Z, Y, X."""

import argparse
import ctypes
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from engine import (
    ROOT,
    PoreMetalStats,
    analyze,
    analyze_hybrid,
    check_metal_rc,
    load_metal_lib,
)

ALL_METHODS = (
    "blood-native",
    "adaptive",
    "recompute",
    "selective",
    "packed-all",
    "all-runs",
    "reference",
    "metal",
    "hybrid",
    "compressed",
)

SINGLE_WORKER_METHODS = frozenset({"reference", "metal"})

BLOOD_NATIVE_METHODS = {
    "blood-native": "selective",
    "adaptive": "adaptive",
    "recompute": "recompute",
}


def reference(file, shape, output):
    import cc3d

    raw = np.fromfile(file, dtype=np.uint8).reshape(shape)
    if raw.max() > 1:
        raise ValueError("Expected binary input")
    labels, n = cc3d.connected_components(raw, connectivity=6, return_N=True)
    through = np.intersect1d(labels[0], labels[-1])
    lut = np.ones(n + 1, dtype=np.uint8)
    lut[through] = 2
    lut[0] = 0
    classified = lut[labels]
    classified.tofile(output)
    return {
        "foreground": int(np.count_nonzero(raw)),
        "spanning": int(np.count_nonzero(classified == 2)),
    }


def _run_blood_native(file, shape, target, depth, workers, mode, bitpacked=False):
    z, y, x = shape
    subcmd = "solve-bit" if bitpacked else "solve"
    cmd = [
        str(ROOT / "pore-kernel"),
        subcmd,
        str(file),
        str(z),
        str(y),
        str(x),
        str(target),
        str(workers),
        str(depth),
        mode,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise ValueError(
            proc.stderr.strip() or f"pore-kernel {subcmd} failed ({proc.returncode})"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    data.pop("seconds", None)
    return data


def _format_metal_stats(fg, sp, slabs, depth, gpu_ms, read_ms, write_ms):
    return {
        "foreground": int(fg),
        "spanning": int(sp),
        "slabs": int(slabs),
        "metal_depth": int(depth) if slabs > 1 else None,
        "gpu_s": round(float(gpu_ms) / 1000.0, 6),
        "read_s": round(float(read_ms) / 1000.0, 6),
        "write_s": round(float(write_ms) / 1000.0, 6),
    }


def _run_metal(file, shape, target, depth=0, bitpacked=False):
    z, y, x = shape
    lib = load_metal_lib()
    if lib is not None:
        st = PoreMetalStats()
        if bitpacked:
            rc = lib.pore_metal_solve_bit(
                str(file).encode("utf-8"),
                z,
                y,
                x,
                str(target).encode("utf-8"),
                ctypes.byref(st),
            )
        else:
            rc = lib.pore_metal_solve(
                str(file).encode("utf-8"),
                z,
                y,
                x,
                str(target).encode("utf-8"),
                depth,
                ctypes.byref(st),
            )
        check_metal_rc(lib, rc)
        return _format_metal_stats(
            st.foreground,
            st.spanning,
            st.slabs,
            st.depth,
            st.gpu_ms,
            st.read_ms,
            st.write_ms,
        )
    cmd = [str(ROOT / "metal/pore-metal")]
    if bitpacked:
        cmd.append("--bitpacked")
    cmd.extend([str(file), str(z), str(y), str(x), str(target), "--json"])
    if depth > 0 and not bitpacked:
        cmd.extend(["--depth", str(depth)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise ValueError(
            proc.stderr.strip() or f"pore-metal failed ({proc.returncode})"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return _format_metal_stats(
        data["foreground"],
        data["spanning"],
        data.get("slabs", 1),
        data.get("depth", 0),
        data.get("gpu_ms", 0.0),
        data.get("read_ms", 0.0),
        data.get("write_ms", 0.0),
    )


def bitpacked_byte_size(shape):
    z, y, x = shape
    return z * y * ((x + 63) // 64) * 8


def run(file, shape, folder, method="selective", workers=2, depth=32, bitpacked=False):
    expected_bytes = bitpacked_byte_size(shape) if bitpacked else math.prod(shape)
    if min(*shape, workers, depth) < 1 or expected_bytes != file.stat().st_size:
        raise ValueError(
            "Expected positive dimensions and matching input byte length"
        )
    out_name = "volume.span.bit" if bitpacked else "volume.bin"
    folder.mkdir(exist_ok=True, parents=True)
    if any(
        (folder / name).resolve() == file.resolve()
        for name in (out_name, "result.json")
    ):
        raise ValueError("Select an output folder distinct from the input")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp) / out_name
        start = time.perf_counter()
        if bitpacked:
            if method == "metal":
                stats = _run_metal(file, shape, target, depth=0, bitpacked=True)
                reported_depth = stats.pop("metal_depth", None)
            elif method in BLOOD_NATIVE_METHODS:
                stats = _run_blood_native(
                    file,
                    shape,
                    target,
                    depth,
                    workers,
                    BLOOD_NATIVE_METHODS[method],
                    bitpacked=True,
                )
                reported_depth = depth
            else:
                raise ValueError(
                    "--bitpacked supports blood-native, adaptive, recompute, and metal"
                )
        elif method == "reference":
            stats = reference(file, shape, target)
            reported_depth = None
        elif method == "metal":
            stats = _run_metal(file, shape, target, depth=0)
            reported_depth = stats.pop("metal_depth", None)
        elif method in BLOOD_NATIVE_METHODS:
            stats = _run_blood_native(
                file, shape, target, depth, workers, BLOOD_NATIVE_METHODS[method]
            )
            reported_depth = depth
        elif method == "hybrid":
            stats = analyze_hybrid(file, shape, target, depth, workers)
            reported_depth = depth
        else:
            stats = analyze(file, shape, target, depth, workers, method)
            reported_depth = depth
        elapsed = time.perf_counter() - start
        if target.stat().st_size != expected_bytes:
            raise RuntimeError("Incomplete classification")
        result = dict(
            name=file.stem,
            shape=list(shape),
            seconds=elapsed,
            method=method,
            bitpacked=bitpacked,
            workers=1 if method in SINGLE_WORKER_METHODS else workers,
            depth=reported_depth,
            **stats,
        )
        info = Path(tmp) / "result.json"
        info.write_text(json.dumps(result, indent=2) + "\n")
        target.replace(folder / out_name)
        info.replace(folder / "result.json")
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("shape", nargs=3, type=int, metavar="N", help="Z Y X")
    cli.add_argument("--out", type=Path, default=Path("out/latest"))
    cli.add_argument("--depth", type=int, default=32)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--method", choices=ALL_METHODS, default="selective")
    cli.add_argument(
        "--bitpacked",
        action="store_true",
        help="Read 64-bit row-aligned 1-bit input and write 1-bit spanning output",
    )
    cfg = cli.parse_args()
    try:
        print(
            json.dumps(
                run(
                    cfg.input,
                    cfg.shape,
                    cfg.out,
                    cfg.method,
                    cfg.workers,
                    cfg.depth,
                    bitpacked=cfg.bitpacked,
                )
            )
        )
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
