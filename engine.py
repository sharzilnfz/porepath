"""Slab scheduling, boundary equivalences, selective reconstruction and hybrid CPU+GPU."""

import contextlib
import ctypes
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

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
    gpu_roots: np.ndarray | None = None
    slab_z: int = 0


class PoreMetalStats(ctypes.Structure):
    _fields_ = [
        ("foreground", ctypes.c_uint64),
        ("spanning", ctypes.c_uint64),
        ("compile_ms", ctypes.c_double),
        ("read_ms", ctypes.c_double),
        ("gpu_ms", ctypes.c_double),
        ("write_ms", ctypes.c_double),
        ("slabs", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
    ]


_METAL_LOCK = threading.Lock()
_METAL_LIB = None


def check_metal_rc(lib, rc):
    if rc == 0:
        return
    err = lib.pore_metal_last_error()
    msg = err.decode("utf-8", errors="replace") if err else f"Metal error {rc}"
    raise ValueError(msg)


def load_metal_lib():
    global _METAL_LIB
    if sys.platform != "darwin":
        return None
    with _METAL_LOCK:
        if _METAL_LIB is not None:
            return _METAL_LIB
        path = ROOT / "metal/libpore_metal.dylib"
        if not path.is_file():
            return None
        try:
            lib = ctypes.CDLL(str(path))
        except OSError:
            return None
        lib.pore_metal_init.argtypes = []
        lib.pore_metal_init.restype = ctypes.c_int32
        lib.pore_metal_last_error.argtypes = []
        lib.pore_metal_last_error.restype = ctypes.c_char_p
        lib.pore_metal_solve.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(PoreMetalStats),
        ]
        lib.pore_metal_solve.restype = ctypes.c_int32
        lib.pore_metal_solve_buffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(PoreMetalStats),
        ]
        lib.pore_metal_solve_buffer.restype = ctypes.c_int32
        lib.pore_metal_solve_bit.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.POINTER(PoreMetalStats),
        ]
        lib.pore_metal_solve_bit.restype = ctypes.c_int32
        lib.pore_metal_solve_bit_buffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(PoreMetalStats),
        ]
        lib.pore_metal_solve_bit_buffer.restype = ctypes.c_int32
        lib.pore_metal_label_slab.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.pore_metal_label_slab.restype = ctypes.c_int32
        lib.pore_metal_classify_slab.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.pore_metal_classify_slab.restype = ctypes.c_int32
        if lib.pore_metal_init() != 0:
            return None
        _METAL_LIB = lib
        return lib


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
        import cc3d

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
        dominant = int(np.bincount(runs[:, 2]).argmax())
        retained = runs[runs[:, 2] != dominant]
    if method in ("selective", "packed-all"):
        retained = codec.encode(retained)
    return Slab(start, size, count, dominant, retained), top, bottom, nruns


def scan_metal_slab(lib, raw_mmap, shape, span):
    y, x = shape[1:]
    start, size = span
    area = y * x
    slab_z = size // area
    slab_view = np.ascontiguousarray(raw_mmap[start : start + size])
    if slab_view.size != size:
        raise ValueError("Input changed or truncated before GPU slab scan")
    top = np.empty(area, dtype=np.uint32)
    bottom = np.empty(area, dtype=np.uint32)
    roots_cap = max(1, 2 * area)
    roots = np.empty(roots_cap, dtype=np.uint32)
    face_count = ctypes.c_uint32(0)
    gpu_ms = ctypes.c_double(0.0)
    rc = lib.pore_metal_label_slab(
        slab_view.ctypes.data,
        slab_z,
        y,
        x,
        top.ctypes.data,
        bottom.ctypes.data,
        roots.ctypes.data,
        roots_cap,
        ctypes.byref(face_count),
        ctypes.byref(gpu_ms),
    )
    check_metal_rc(lib, rc)
    count = int(face_count.value)
    slab = Slab(
        start=start,
        size=size,
        count=count,
        dominant=0,
        exceptions=b"",
        gpu_roots=roots[:count].copy(),
        slab_z=slab_z,
    )
    return slab, top, bottom, 0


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
        pairs = np.unique((left[both].astype(np.uint64) << 32) | right[both])
        for p in pairs.tolist():
            a, b = self.root(p >> 32), self.root(p & 0xFFFFFFFF)
            if a != b:
                self.parent[max(a, b)] = min(a, b)

    def roots(self, face_arr):
        return {self.root(i) for i in np.unique(face_arr).tolist() if i}


def render(file, slab, accepted):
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
        # Keep the slice loop up to 1/32 density to avoid GIL-locked uint8 cumsum.
        if len(patch) < max(64, slab.size // 32):
            val = 1 if keep else 2
            for i, n, _ in patch.tolist():
                out[i : i + n] = val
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


def render_metal_slab(lib, raw_mmap, shape, slab, accepted):
    y, x = shape[1:]
    slab_view = np.ascontiguousarray(raw_mmap[slab.start : slab.start + slab.size])
    if slab_view.size != slab.size:
        raise ValueError("Input changed during reconstruction")
    out = np.empty(slab.size, dtype=np.uint8)
    acc_u8 = np.ascontiguousarray(accepted, dtype=np.uint8)
    roots = np.ascontiguousarray(slab.gpu_roots, dtype=np.uint32)
    fg = ctypes.c_uint64(0)
    sp = ctypes.c_uint64(0)
    gpu_ms = ctypes.c_double(0.0)
    rc = lib.pore_metal_classify_slab(
        slab_view.ctypes.data,
        slab.slab_z,
        y,
        x,
        roots.ctypes.data if roots.size else 0,
        acc_u8.ctypes.data,
        slab.count,
        out.ctypes.data,
        ctypes.byref(fg),
        ctypes.byref(sp),
        ctypes.byref(gpu_ms),
    )
    check_metal_rc(lib, rc)
    return out, 0, int(fg.value), int(sp.value)


def bounded(pool, fn, items, workers):
    it = iter(items)
    pending = deque()
    for _ in range(workers):
        if (job := next(it, None)) is not None:
            pending.append(pool.submit(fn, job))
    while pending:
        yield pending.popleft().result()
        if (job := next(it, None)) is not None:
            pending.append(pool.submit(fn, job))


def _make_spans(shape, depth, workers):
    z, y, x = shape
    area = x * y
    if min(z, y, x, depth, workers) < 1 or area * min(depth, z) >= 2**32:
        raise ValueError(
            "Positive dimensions, fewer than 2^32 voxels per slab required"
        )
    return [(k * area, min(depth, z - k) * area) for k in range(0, z, depth)]


def _stitch_and_resolve(slab_stream):
    slabs = []
    stitch = Stitch()
    previous = inlet = None
    count = runs = 0
    stitch_s = 0.0
    for slab, top, bottom, n in slab_stream:
        t_st = time.perf_counter()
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
        stitch_s += time.perf_counter() - t_st
        slabs.append(slab)
        count += slab.count
        runs += n

    t_res = time.perf_counter()
    through = stitch.roots(inlet) & stitch.roots(previous)
    accepted = np.zeros(count + 1, dtype=bool)
    for a in through:
        accepted[a] = True
    for a in stitch.parent:
        accepted[a] = stitch.root(a) in through
    resolve_s = time.perf_counter() - t_res
    return slabs, accepted, through, count, runs, stitch_s, resolve_s


def _write_slabs(pool, paint_fn, slabs, output, workers):
    total = spanning = touched = 0
    write_s = 0.0
    t_ren = time.perf_counter()
    with open(output, "wb") as f:
        for arr, fixed, pores, span_count in bounded(pool, paint_fn, slabs, workers):
            total += pores
            spanning += span_count
            touched += fixed
            t_w = time.perf_counter()
            f.write(arr)
            write_s += time.perf_counter() - t_w
    render_s = max(0.0, (time.perf_counter() - t_ren) - write_s)
    return total, spanning, touched, render_s, write_s


def _build_stats(
    slabs,
    total,
    spanning,
    touched,
    runs,
    through,
    count,
    scan_s,
    stitch_s,
    resolve_s,
    render_s,
    write_s,
    **extra,
):
    retained_bytes = sum(
        (
            s.gpu_roots.nbytes
            if s.gpu_roots is not None
            else memoryview(s.exceptions).nbytes
        )
        for s in slabs
    )
    return {
        "foreground": total,
        "spanning": spanning,
        "corrected_voxels": touched,
        "runs": runs,
        "retained_run_bytes": retained_bytes,
        "spanning_networks": len(through),
        "local_components": count,
        "slabs": len(slabs),
        "scan_s": round(scan_s, 6),
        "stitch_s": round(stitch_s, 6),
        "resolve_s": round(resolve_s, 6),
        "render_s": round(render_s, 6),
        "write_s": round(write_s, 6),
        **extra,
    }


def _check_distinct_output(file, output):
    if os.path.exists(output) and os.path.samefile(file, output):
        raise ValueError("Input and output must refer to distinct files")


def analyze(file, shape, output, depth, workers, method):
    _check_distinct_output(file, output)
    spans = _make_spans(shape, depth, workers)
    if method not in {"selective", "packed-all", "all-runs", "compressed"}:
        raise ValueError(method)
    t_scan = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def work(span):
            return scan(file, shape, span, method)

        slabs, accepted, through, count, runs, stitch_s, resolve_s = (
            _stitch_and_resolve(bounded(pool, work, spans, workers))
        )
        scan_s = max(0.0, (time.perf_counter() - t_scan) - stitch_s - resolve_s)

        def paint(s):
            status = accepted[s.base : s.base + s.count + 1].copy()
            status[0] = False
            arr, fixed = render(file, s, status)
            pores = int(np.count_nonzero(arr))
            return arr, fixed, pores, int(arr.sum()) - pores

        total, spanning, touched, render_s, write_s = _write_slabs(
            pool, paint, slabs, output, workers
        )
    return _build_stats(
        slabs,
        total,
        spanning,
        touched,
        runs,
        through,
        count,
        scan_s,
        stitch_s,
        resolve_s,
        render_s,
        write_s,
    )


def analyze_hybrid(file, shape, output, depth, workers):
    """Cooperative Apple Silicon UMA scheduler: 1 Metal GPU worker + Blood CPU workers."""
    _check_distinct_output(file, output)
    lib = load_metal_lib()
    if lib is None:
        raise RuntimeError(
            "Hybrid mode requires metal/libpore_metal.dylib and an Apple Metal GPU"
        )
    spans = _make_spans(shape, depth, workers)
    z, y, x = shape
    expected_bytes = z * y * x
    raw_mmap = np.memmap(file, dtype=np.uint8, mode="r")
    with contextlib.closing(raw_mmap._mmap):
        if raw_mmap.size != expected_bytes:
            raise ValueError("Expected one byte per voxel for hybrid input")
        n_slabs = len(spans)
        results = [None] * n_slabs
        errors = []
        err_lock = threading.Lock()
        work_q = queue.Queue()
        for idx, span in enumerate(spans):
            work_q.put((idx, span))

        gpu_slabs = 0
        cpu_slabs = 0
        ctr_lock = threading.Lock()

        def run_worker(is_gpu):
            nonlocal gpu_slabs, cpu_slabs
            while True:
                try:
                    idx, span = work_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    if is_gpu:
                        results[idx] = scan_metal_slab(lib, raw_mmap, shape, span)
                        with ctr_lock:
                            gpu_slabs += 1
                    else:
                        results[idx] = scan(file, shape, span, "selective")
                        with ctr_lock:
                            cpu_slabs += 1
                except BaseException as exc:  # noqa: BLE001
                    with err_lock:
                        errors.append(exc)
                finally:
                    work_q.task_done()

        t_scan = time.perf_counter()
        cpu_threads = max(1, workers) if n_slabs > 1 else 0
        threads = [threading.Thread(target=run_worker, args=(True,))]
        threads.extend(
            threading.Thread(target=run_worker, args=(False,))
            for _ in range(cpu_threads)
        )
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        scan_s = time.perf_counter() - t_scan

        slabs, accepted, through, count, runs, stitch_s, resolve_s = (
            _stitch_and_resolve(results)
        )

        def paint_one(s):
            status = accepted[s.base : s.base + s.count + 1].copy()
            status[0] = False
            if s.gpu_roots is not None:
                return render_metal_slab(lib, raw_mmap, shape, s, status)
            arr, fixed = render(file, s, status)
            pores = int(np.count_nonzero(arr))
            return arr, fixed, pores, int(arr.sum()) - pores

        with ThreadPoolExecutor(max_workers=max(2, workers)) as pool:
            total, spanning, touched, render_s, write_s = _write_slabs(
                pool, paint_one, slabs, output, max(2, workers)
            )
    return _build_stats(
        slabs,
        total,
        spanning,
        touched,
        runs,
        through,
        count,
        scan_s,
        stitch_s,
        resolve_s,
        render_s,
        write_s,
        gpu_slabs=gpu_slabs,
        cpu_slabs=cpu_slabs,
    )
