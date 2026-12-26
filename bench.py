"""Benchmark driver for porepath methods (fresh subprocesses, interleaved rounds).

Peak RSS is sampled every 10 ms via psutil and summed across the child process
tree (can miss sub-10 ms spikes and double-count shared/COW pages).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from porepath import ALL_METHODS, SINGLE_WORKER_METHODS

CSV_FIELDS = (
    "round",
    "method",
    "workers",
    "depth",
    "seconds",
    "wall_seconds",
    "peak_rss_bytes",
    "peak_rss_mb",
    "retained_run_bytes",
    "foreground",
    "spanning",
    "sha256",
    "verified",
    "scan_s",
    "stitch_s",
    "render_s",
    "write_s",
)
SAMPLE_S = 0.01


def _sha256(path: Path, expected_bytes: int) -> str:
    h, total = hashlib.sha256(), 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            total += len(chunk)
    if total != expected_bytes:
        raise RuntimeError(f"{path.name}: expected {expected_bytes} bytes, got {total}")
    return h.hexdigest()


def _tree_rss(pid: int) -> int:
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def run_once(
    cli: Path,
    inp: Path,
    dims: tuple[int, int, int],
    method: str,
    workers: int,
    depth: int,
) -> dict[str, object]:
    z, y, x = dims
    with tempfile.TemporaryDirectory(prefix="porepath_bench_") as tmp_s:
        tmp = Path(tmp_s)
        cmd = [
            sys.executable,
            str(cli),
            str(inp),
            str(z),
            str(y),
            str(x),
            "--out",
            tmp_s,
            "--method",
            method,
            "--workers",
            str(workers),
            "--depth",
            str(depth),
        ]
        log_path = tmp / "proc.log"
        t0 = time.perf_counter()
        with log_path.open("wb") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            peak_rss = 0
            while True:
                peak_rss = max(peak_rss, _tree_rss(proc.pid))
                if proc.poll() is not None:
                    break
                time.sleep(SAMPLE_S)
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"{method}(w={workers}) failed (rc={proc.returncode}):\n{log_path.read_text(errors='replace')[-1000:]}"
            )
        res = json.loads((tmp / "result.json").read_text())
        ret = res.get("retained_run_bytes")
        res_depth = res.get("depth")
        return {
            "method": res.get("method", method),
            "workers": int(res.get("workers", workers)),
            "depth": "" if res_depth is None else int(res_depth),
            "seconds": float(res["seconds"]),
            "wall_seconds": round(wall_s, 6),
            "peak_rss_bytes": peak_rss,
            "peak_rss_mb": round(peak_rss / 1_048_576, 2),
            "retained_run_bytes": "" if ret is None else int(ret),
            "foreground": int(res["foreground"]),
            "spanning": int(res["spanning"]),
            "sha256": _sha256(tmp / "volume.bin", z * y * x),
            "scan_s": res.get("scan_s", ""),
            "stitch_s": res.get("stitch_s", ""),
            "render_s": res.get("render_s", ""),
            "write_s": res.get("write_s", ""),
        }


def _med_range(vals: list[float], fmt: str) -> str:
    return f"{statistics.median(vals):{fmt}} [{min(vals):{fmt}}..{max(vals):{fmt}}]"


def print_summary(
    rows: list[dict[str, object]], order: list[tuple[str, int]], ref_sha: str
) -> None:
    hdr = f"{'method':<12} {'w':>2} {'n':>3}  {'seconds (med [min..max])':<27} {'peak_rss_mb (med [min..max])':<29} {'retained_mb':<22}"
    print(f"{hdr}\n{'-' * len(hdr)}")
    for method, workers in order:
        grp = [r for r in rows if r["method"] == method and r["workers"] == workers]
        if not grp:
            continue
        sec_s = _med_range([float(r["seconds"]) for r in grp], ".4f")
        rss_s = _med_range([float(r["peak_rss_mb"]) for r in grp], ".2f")
        ret = [
            int(r["retained_run_bytes"]) / 1_048_576
            for r in grp
            if r["retained_run_bytes"] != ""
        ]
        print(
            f"{method:<12} {workers:>2} {len(grp):>3}  {sec_s:<27} {rss_s:<29} {_med_range(ret, '.2f') if ret else '-':<22}"
        )
    print(
        f"\nVerified all runs byte-for-byte against reference sha256={ref_sha[:16]}..."
    )
    print(
        "Note: peak_rss_mb is sampled every 10 ms and summed across the child tree (may miss brief spikes or double-count shared/COW pages)."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Benchmark porepath methods in fresh subprocesses."
    )
    ap.add_argument("input", type=Path)
    for dim in ("z", "y", "x"):
        ap.add_argument(dim, type=int)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--depth", type=int, default=32)
    ap.add_argument(
        "--methods",
        nargs="+",
        choices=ALL_METHODS,
        default=["selective", "packed-all", "compressed", "reference"],
    )
    ap.add_argument("--csv", type=Path, default=Path("out/bench.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--cli", type=Path, default=Path(__file__).resolve().with_name("porepath.py")
    )
    args = ap.parse_args(argv)

    if min(args.repeat, args.depth, *args.workers, args.z, args.y, args.x) < 1:
        ap.error("repeat, dimensions, workers and depth must be positive")
    if args.input.resolve() == args.csv.resolve():
        ap.error("CSV path must differ from input")
    dims = (args.z, args.y, args.x)
    order = list(
        dict.fromkeys(
            (m, w)
            for m in args.methods
            for w in ([1] if m in SINGLE_WORKER_METHODS else args.workers)
        )
    )
    ref_sha = (
        None
        if "reference" in args.methods
        else str(
            run_once(args.cli, args.input, dims, "reference", 1, args.depth)["sha256"]
        )
    )

    rng, rows = random.Random(args.seed), []
    for rnd in range(1, args.repeat + 1):
        tasks = list(order)
        rng.shuffle(tasks)
        round_rows = []
        for method, workers in tasks:
            row = run_once(args.cli, args.input, dims, method, workers, args.depth)
            row["round"] = rnd
            if method == "reference" and ref_sha is None:
                ref_sha = str(row["sha256"])
            round_rows.append(row)
        for row in round_rows:
            if row["sha256"] != ref_sha:
                raise RuntimeError(
                    f"Digest mismatch round {rnd} {row['method']}(w={row['workers']}): {row['sha256']} != {ref_sha}"
                )
            row["verified"] = True
            rows.append(row)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert ref_sha is not None
    print_summary(rows, order, ref_sha)
    print(f"Raw CSV written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
