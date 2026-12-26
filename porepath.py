"""Command line entry point. Coordinates are always Z, Y, X."""

import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import cc3d
import numpy as np

from engine import ROOT, analyze


def reference(file, shape, output):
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


def run(file, shape, folder, method="selective", workers=2, depth=32):
    if min(*shape, workers, depth) < 1 or math.prod(shape) != file.stat().st_size:
        raise ValueError("Expected positive dimensions and one byte per voxel")
    folder.mkdir(exist_ok=True, parents=True)
    if any(
        (folder / name).resolve() == file.resolve()
        for name in ("volume.bin", "result.json")
    ):
        raise ValueError("Select an output folder distinct from the input")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp) / "volume.bin"
        start = time.perf_counter()
        if method == "reference":
            stats = reference(file, shape, target)
        elif method == "metal":
            subprocess.run(
                [ROOT / "metal/pore-metal", file, *map(str, shape), target], check=True
            )
            a = np.memmap(target, dtype=np.uint8, mode="r", shape=shape)
            stats = {
                "foreground": int(np.count_nonzero(a)),
                "spanning": sum(int(np.count_nonzero(layer == 2)) for layer in a),
            }
            del a
        else:
            stats = analyze(file, shape, target, depth, workers, method)
        elapsed = time.perf_counter() - start
        if target.stat().st_size != math.prod(shape):
            raise RuntimeError("Incomplete classification")
        result = dict(
            name=file.stem,
            shape=list(shape),
            seconds=elapsed,
            method=method,
            workers=workers
            if method in ("selective", "packed-all", "all-runs", "compressed")
            else 1,
            depth=None if method in ("reference", "metal") else depth,
            **stats,
        )
        info = Path(tmp) / "result.json"
        info.write_text(json.dumps(result, indent=2) + "\n")
        target.replace(folder / "volume.bin")
        info.replace(folder / "result.json")
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("shape", nargs=3, type=int, metavar="N", help="Z Y X")
    cli.add_argument("--out", type=Path, default=Path("out/latest"))
    cli.add_argument("--depth", type=int, default=32)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument(
        "--method",
        choices=[
            "selective",
            "packed-all",
            "all-runs",
            "reference",
            "compressed",
            "metal",
        ],
        default="selective",
    )
    cfg = cli.parse_args()
    try:
        print(
            json.dumps(
                run(cfg.input, cfg.shape, cfg.out, cfg.method, cfg.workers, cfg.depth)
            )
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
