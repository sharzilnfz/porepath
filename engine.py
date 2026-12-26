"""Slab scheduling, boundary equivalences and dominant-component exceptions."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cc3d
import lz4.frame
import numpy as np

import codec

ROOT = Path(__file__).resolve().parent


@dataclass
class Slab:
    start: int
    size: int
    count: int
    dominant: int
    exceptions: np.ndarray | bytes
    base: int = 0
    dense: bool = False


def face(runs, offset, area):
    # Nonoverlapping half-open intervals. Adjacent intervals share an endpoint.
    delta = np.zeros(area + 1, dtype=np.uint32)
    start, length, label = runs.T
    idx = start - offset
    delta[idx] = label
    delta[idx + length] -= label
    return np.cumsum(delta[:-1], dtype=np.uint32)


def scan(file, shape, span, method):
    y, x = shape[1:]
    start, size = span
    area = y * x
    if method == "compressed":
        with open(file, "rb") as f:
            f.seek(start)
            raw = np.fromfile(f, np.uint8, count=size)
        if raw.size != size or raw.max() > 1:
            raise ValueError("Expected binary input")
        labels, count = cc3d.connected_components(
            raw.reshape(-1, y, x),
            connectivity=6,
            return_N=True,
            out_dtype=np.uint32,
        )
        dtype = np.min_scalar_type(count)
        payload = lz4.frame.compress(labels.astype(dtype))
        return (
            Slab(start, size, count, 0, payload, dense=True),
            labels[0].flatten(),
            labels[-1].flatten(),
            0,
        )
    cmd = [ROOT / "pore-kernel", str(x), str(y), str(size)]
    with open(file, "rb") as f:
        f.seek(start)
        proc = subprocess.run(cmd, stdin=f, capture_output=True, check=False)
        if proc.returncode:
            raise ValueError(proc.stderr.decode().strip() or "Blood kernel failed")
        buf = proc.stdout
    count, nruns = map(int, np.frombuffer(buf, dtype="<u4", count=2))
    runs = np.frombuffer(buf, dtype="<u4", offset=8).reshape(nruns, 3)
    top = face(runs[: np.searchsorted(runs[:, 0], area)], 0, area)
    bottom = face(runs[np.searchsorted(runs[:, 0], size - area) :], size - area, area)
    dominant = 0
    retained = runs
    if count and method == "selective":
        # Maximize omitted records, not necessarily omitted voxels.
        dominant = int(np.bincount(runs[:, 2]).argmax())
        retained = runs[runs[:, 2] != dominant]
    if method in ("selective", "packed-all"):
        retained = codec.encode(retained)
    return Slab(start, size, count, dominant, retained), top, bottom, nruns


class Stitch:
    def __init__(self):
        self.parent = {}

    def root(self, a):
        while a in self.parent:
            b = self.parent[a]
            self.parent[a] = self.parent.get(b, b)
            a = self.parent[a]
        return a

    def join(self, left, right):
        both = (left != 0) & (right != 0)
        # Deduplicate matching face pairs before entering Python.
        pairs = np.unique((left[both].astype(np.uint64) << 32) | right[both])
        for p in pairs.tolist():
            a, b = self.root(p >> 32), self.root(p & 0xFFFFFFFF)
            if a != b:
                self.parent[max(a, b)] = min(a, b)

    def roots(self, face):
        return {self.root(i) for i in np.unique(face).tolist() if i}


def render(file, slab, accepted):
    # The input supplies all positions for free. Only runs whose final status
    # differs from the most frequent label require a correction.
    if slab.dense:
        ids = np.frombuffer(
            lz4.frame.decompress(slab.exceptions), np.min_scalar_type(slab.count)
        )
        colors = 1 + accepted.astype(np.uint8)
        colors[0] = 0
        return colors[ids], 0
    with open(file, "rb") as f:
        f.seek(slab.start)
        out = np.fromfile(f, dtype=np.uint8, count=slab.size)
        if out.size != slab.size:
            raise ValueError("Input changed during reconstruction")
    keep = bool(accepted[slab.dominant])
    if keep:
        out *= 2
    patch = (
        codec.decode(slab.exceptions)
        if isinstance(slab.exceptions, bytes)
        else slab.exceptions
    )
    if len(patch):
        patch = patch[accepted[patch[:, 2]] != keep]
    touched = int(patch[:, 1].sum())
    if len(patch):
        # Use interval assignments on sparse slabs and vectorized prefix sums
        # when Python loop overhead would dominate.
        if len(patch) < max(64, slab.size // 1024):
            for i, n, _ in patch.tolist():
                out[i : i + n] = 1 if keep else 2
        else:
            delta = np.zeros(slab.size + 1, dtype=np.uint8)
            delta[patch[:, 0]] = 1
            delta[patch[:, 0] + patch[:, 1]] -= 1
            np.cumsum(delta[:-1], dtype=np.uint8, out=delta[:-1])
            if keep:
                out -= delta[:-1]
            else:
                out += delta[:-1]
    return out, touched


def bounded(pool, fn, items, workers):
    # Avoid retaining one future (and its dense faces) per slab.
    from collections import deque

    it = iter(items)
    pending = deque()
    for _ in range(workers):
        if (job := next(it, None)) is not None:
            pending.append(pool.submit(fn, job))
    while pending:
        yield pending.popleft().result()
        if (job := next(it, None)) is not None:
            pending.append(pool.submit(fn, job))


def analyze(file, shape, output, depth, workers, method):
    z, y, x = shape
    area = x * y
    if min(z, y, x, depth, workers) < 1 or area * min(depth, z) >= 2**32:
        raise ValueError(
            "Positive dimensions, fewer than 2^32 voxels per slab required"
        )
    if method not in {"selective", "packed-all", "all-runs", "compressed"}:
        raise ValueError(method)
    spans = [(k * area, min(depth, z - k) * area) for k in range(0, z, depth)]
    slabs = []
    stitch = Stitch()
    previous = None
    count = runs = total = touched = spanning = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def work(span):
            return scan(file, shape, span, method)

        for slab, top, bottom, n in bounded(pool, work, spans, workers):
            if count + slab.count >= 2**32:
                raise OverflowError("Too many components")
            slab.base = count
            top[top != 0] += count
            bottom[bottom != 0] += count
            if previous is not None:
                stitch.join(previous, top)
            else:
                inlet = top
            previous = bottom
            slabs.append(slab)
            count += slab.count
            runs += n
        through = stitch.roots(inlet) & stitch.roots(previous)
        # Only roots that actually touch both outer faces can qualify.
        accepted = np.zeros(count + 1, dtype=bool)
        for a in through:
            accepted[a] = True
        for a in stitch.parent:
            accepted[a] = stitch.root(a) in through

        def paint(s):
            status = accepted[s.base : s.base + s.count + 1].copy()
            status[0] = False
            return render(file, s, status)

        with open(output, "wb") as f:
            for arr, fixed in bounded(pool, paint, slabs, workers):
                pores = int(np.count_nonzero(arr))
                total += pores
                spanning += int(arr.sum()) - pores
                touched += fixed
                f.write(arr)
    return {
        "foreground": total,
        "spanning": spanning,
        "corrected_voxels": touched,
        "runs": runs,
        "retained_run_bytes": sum(memoryview(s.exceptions).nbytes for s in slabs),
        "spanning_networks": len(through),
        "local_components": count,
        "slabs": len(slabs),
    }
