"""Standalone correctness, slabbed, C-ABI, and performance tests for ./metal/."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

METAL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = METAL_DIR.parent
DATA_DIR = REPO_ROOT / "data"
BINARY = METAL_DIR / "pore-metal"
DYLIB = METAL_DIR / "libpore_metal.dylib"

if "pytest" in sys.modules and (not BINARY.is_file() or not DYLIB.is_file()):
    import pytest

    pytest.skip("build optional Metal backend first", allow_module_level=True)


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


def load_dylib() -> ctypes.CDLL:
    assert DYLIB.is_file(), f"Missing {DYLIB}; run 'make -C metal'"
    lib = ctypes.CDLL(str(DYLIB))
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
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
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
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(PoreMetalStats),
    ]
    lib.pore_metal_solve_bit_buffer.restype = ctypes.c_int32

    lib.pore_metal_label_slab.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.pore_metal_label_slab.restype = ctypes.c_int32

    lib.pore_metal_classify_slab.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.pore_metal_classify_slab.restype = ctypes.c_int32
    return lib


def reference_spanning_pores(vol: np.ndarray) -> np.ndarray:
    """Exact 6-connected CPU reference oracle (BFS per component).

    Input:  uint8 3D array (Z, Y, X) with 0=rock, non-zero=pore.
    Output: uint8 3D array (Z, Y, X) with 0=rock, 1=non-spanning pore, 2=spanning pore.
    """
    assert vol.ndim == 3
    Z, Y, X = vol.shape
    out = np.zeros_like(vol, dtype=np.uint8)
    visited = np.zeros_like(vol, dtype=np.bool_)

    pores = vol != 0
    for z0 in range(Z):
        for y0 in range(Y):
            for x0 in range(X):
                if not pores[z0, y0, x0] or visited[z0, y0, x0]:
                    continue
                q = deque([(z0, y0, x0)])
                visited[z0, y0, x0] = True
                comp = []
                touches_top = False
                touches_bot = False
                while q:
                    z, y, x = q.popleft()
                    comp.append((z, y, x))
                    if z == 0:
                        touches_top = True
                    if z == Z - 1:
                        touches_bot = True
                    if x > 0 and pores[z, y, x - 1] and not visited[z, y, x - 1]:
                        visited[z, y, x - 1] = True
                        q.append((z, y, x - 1))
                    if x + 1 < X and pores[z, y, x + 1] and not visited[z, y, x + 1]:
                        visited[z, y, x + 1] = True
                        q.append((z, y, x + 1))
                    if y > 0 and pores[z, y - 1, x] and not visited[z, y - 1, x]:
                        visited[z, y - 1, x] = True
                        q.append((z, y - 1, x))
                    if y + 1 < Y and pores[z, y + 1, x] and not visited[z, y + 1, x]:
                        visited[z, y + 1, x] = True
                        q.append((z, y + 1, x))
                    if z > 0 and pores[z - 1, y, x] and not visited[z - 1, y, x]:
                        visited[z - 1, y, x] = True
                        q.append((z - 1, y, x))
                    if z + 1 < Z and pores[z + 1, y, x] and not visited[z + 1, y, x]:
                        visited[z + 1, y, x] = True
                        q.append((z + 1, y, x))

                label = np.uint8(2 if (touches_top and touches_bot) else 1)
                for cz, cy, cx in comp:
                    out[cz, cy, cx] = label
    return out


def run_metal(
    vol: np.ndarray,
    *,
    timing: bool = False,
    depth: int | None = None,
    as_json: bool = False,
    extra_env: dict[str, str] | None = None,
) -> tuple[np.ndarray, str, dict | None]:
    assert vol.dtype == np.uint8 and vol.ndim == 3
    Z, Y, X = vol.shape
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "input.raw"
        out_path = Path(tmp) / "output.bin"
        np.ascontiguousarray(vol).tofile(in_path)
        env = os.environ.copy()
        if timing:
            env["PORE_METAL_TIMING"] = "1"
        if extra_env:
            env.update(extra_env)
        cmd = [str(BINARY), str(in_path), str(Z), str(Y), str(X), str(out_path)]
        if depth is not None:
            cmd += ["--depth", str(depth)]
        if as_json:
            cmd.append("--json")
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise AssertionError(
                f"pore-metal failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
            )
        raw = np.fromfile(out_path, dtype=np.uint8)
        assert raw.size == vol.size, f"Expected {vol.size} bytes, got {raw.size}"
        meta = json.loads(proc.stdout) if as_json else None
        if not as_json:
            assert proc.stdout == "", f"Unexpected stdout without --json: {proc.stdout!r}"
        return raw.reshape((Z, Y, X)), proc.stderr.strip(), meta


def assert_matches_oracle(name: str, vol: np.ndarray, depth: int | None = None) -> None:
    expected = reference_spanning_pores(vol)
    actual, _, meta = run_metal(vol, depth=depth, as_json=True)
    if not np.array_equal(actual, expected):
        diff = np.argwhere(actual != expected)
        z, y, x = diff[0]
        raise AssertionError(
            f"[{name} depth={depth}] Mismatch at {len(diff)} voxels; first at (z={z}, y={y}, x={x}): "
            f"expected={expected[z, y, x]}, actual={actual[z, y, x]}"
        )
    exp_fg = int(np.count_nonzero(expected))
    exp_sp = int(np.count_nonzero(expected == 2))
    assert meta is not None
    assert meta["foreground"] == exp_fg, f"[{name}] fg mismatch: {meta['foreground']} != {exp_fg}"
    assert meta["spanning"] == exp_sp, f"[{name}] span mismatch: {meta['spanning']} != {exp_sp}"
    assert meta["shape"] == list(vol.shape)
    suffix = f" (depth={depth})" if depth is not None else ""
    print(f"  PASS  {name} {vol.shape}{suffix}")


def make_winding_snake() -> np.ndarray:
    v_snake = np.zeros((12, 12, 12), dtype=np.uint8)
    v_snake[0:10, 1, 1] = 1
    v_snake[9, 1:6, 1] = 1
    v_snake[2:10, 5, 1] = 1
    v_snake[2, 5, 1:9] = 1
    v_snake[2:12, 5, 8] = 1
    v_snake[5, 1, 1:7] = 1
    v_snake[2, 5:11, 5] = 1
    v_snake[0:10, 3, 3] = 1
    v_snake[6, 2, 2] = 1
    return v_snake


def make_multitile_snake() -> np.ndarray:
    """Winding 6-connected path crossing multiple 32x8x4 tile boundaries."""
    v = np.zeros((13, 19, 67), dtype=np.uint8)
    # Descend across z=0..9 at (y=2, x=3)
    v[0:10, 2, 3] = 1
    # Cross x=31<->32 and x=63<->64 seams
    v[9, 2, 3:66] = 1
    # Cross y=7<->8 and y=15<->16 seams
    v[9, 2:18, 65] = 1
    # Climb back up across z=7<->8 and z=3<->4 seams
    v[2:10, 17, 65] = 1
    # Traverse back across x=63<->64 and x=31<->32
    v[2, 17, 5:66] = 1
    # Descend to z=12 (outlet)
    v[2:13, 17, 5] = 1
    # Dead-end branch crossing a tile seam
    v[6, 17, 5:40] = 1
    # Disconnected near-miss (diagonal across tile seam x=31/32)
    v[0:12, 10, 31] = 1
    v[12, 11, 32] = 1
    return v


def test_edge_cases() -> None:
    print("Running edge-case & 6-connectivity tests...")

    assert_matches_oracle("1x1x1_rock", np.zeros((1, 1, 1), dtype=np.uint8))
    assert_matches_oracle("1x1x1_pore", np.ones((1, 1, 1), dtype=np.uint8))

    rng = np.random.default_rng(1)
    assert_matches_oracle("z1_slice", (rng.random((1, 17, 19)) < 0.4).astype(np.uint8))

    v_x = np.ones((1, 1, 64), dtype=np.uint8)
    v_x[0, 0, 20] = 0
    assert_matches_oracle("1d_x", v_x)

    v_y = np.ones((1, 64, 1), dtype=np.uint8)
    v_y[0, 30, 0] = 0
    assert_matches_oracle("1d_y", v_y)

    assert_matches_oracle("1d_z_span", np.ones((64, 1, 1), dtype=np.uint8))
    v_z_broken = np.ones((64, 1, 1), dtype=np.uint8)
    v_z_broken[32, 0, 0] = 0
    assert_matches_oracle("1d_z_broken", v_z_broken)

    assert_matches_oracle("all_rock", np.zeros((16, 16, 16), dtype=np.uint8))
    assert_matches_oracle("all_pore", np.ones((16, 16, 16), dtype=np.uint8))

    v_dead = np.zeros((10, 10, 10), dtype=np.uint8)
    v_dead[0:9, 1, 1] = 1
    v_dead[1:10, 4, 4] = 1
    v_dead[3:7, 7, 7] = 1
    assert_matches_oracle("dead_ends_and_floating", v_dead)

    # Diagonal-only (18-connected and 26-connected) must NOT connect
    v_diag = np.zeros((8, 8, 8), dtype=np.uint8)
    for i in range(8):
        v_diag[i, i, 0] = 1
        v_diag[i, i, i] = 1
    actual, _, _ = run_metal(v_diag)
    assert np.all(actual[v_diag == 1] == 1), "Diagonal pores must not span under 6-connectivity"
    assert_matches_oracle("diagonal_not_connected", v_diag)

    # 3D checkerboard crossing tile boundaries (every pore is completely isolated under 6-conn)
    zz, yy, xx = np.indices((13, 19, 37))
    v_check = ((zz + yy + xx) & 1).astype(np.uint8)
    actual_c, _, meta_c = run_metal(v_check, as_json=True)
    assert meta_c is not None and meta_c["spanning"] == 0
    assert np.all(actual_c[v_check == 1] == 1)
    assert_matches_oracle("3d_checkerboard_13x19x37", v_check)

    assert_matches_oracle("winding_snake_with_branches", make_winding_snake())
    assert_matches_oracle("multitile_snake_13x19x67", make_multitile_snake())


def test_random_fuzz() -> None:
    print("Running randomized fuzz tests across percolation thresholds...")
    rng = np.random.default_rng(42)
    cases = [
        ("prime_13x17x19_p31", (13, 17, 19), 0.3116),
        ("prime_29x7x11_p40", (29, 7, 11), 0.40),
        ("prime_17x19x37_p33", (17, 19, 37), 0.33),
        ("thin_5x41x3_p50", (5, 41, 3), 0.50),
        ("cube_32_p15", (32, 32, 32), 0.15),
        ("cube_32_p31", (32, 32, 32), 0.3116),
        ("cube_32_p35", (32, 32, 32), 0.35),
        ("cube_32_p60", (32, 32, 32), 0.60),
        ("rect_40x30x20_p32", (40, 30, 20), 0.32),
        ("cube_64_p315", (64, 64, 64), 0.315),
    ]
    for name, shape, p in cases:
        vol = (rng.random(shape) < p).astype(np.uint8)
        assert_matches_oracle(name, vol)


def test_slabbed_mode() -> None:
    print("Running slabbed out-of-core tests (depth=1, 3, 16, 64)...")
    rng = np.random.default_rng(99)

    snake = make_winding_snake()
    multi_snake = make_multitile_snake()
    prime_vol = (rng.random((19, 17, 37)) < 0.34).astype(np.uint8)
    cube64 = (rng.random((64, 33, 35)) < 0.33).astype(np.uint8)
    zz, yy, xx = np.indices((13, 19, 37))
    checker = ((zz + yy + xx) & 1).astype(np.uint8)

    for d in (1, 3, 16, 64):
        assert_matches_oracle("slab_snake", snake, depth=d)
        assert_matches_oracle("slab_multitile_snake", multi_snake, depth=d)
        assert_matches_oracle("slab_checkerboard", checker, depth=d)
        assert_matches_oracle("slab_prime_19x17x37", prime_vol, depth=d)
        assert_matches_oracle("slab_cube_64x33x35", cube64, depth=d)

    # Edge case: Z=1 with depth=1
    z1 = (rng.random((1, 13, 37)) < 0.4).astype(np.uint8)
    assert_matches_oracle("slab_z1_d1", z1, depth=1)

    # All-rock and all-pore across slabs
    assert_matches_oracle("slab_all_rock", np.zeros((17, 13, 35), dtype=np.uint8), depth=3)
    assert_matches_oracle("slab_all_pore", np.ones((17, 13, 35), dtype=np.uint8), depth=3)


def test_cli_and_gpu_validation() -> None:
    print("Running CLI validation, GPU non-binary rejection, and archive fallback tests...")
    proc = subprocess.run([str(BINARY), "--help"], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"--help should exit 0, got {proc.returncode}"

    proc = subprocess.run([str(BINARY)], check=False, capture_output=True, text=True)
    assert proc.returncode != 0

    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "small.raw"
        out_path = Path(tmp) / "out.bin"
        in_path.write_bytes(bytes([0, 1, 0, 1]))

        # Size mismatch
        proc = subprocess.run(
            [str(BINARY), str(in_path), "2", "2", "2", str(out_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0 and "does not match" in proc.stderr

        # Zero dimension
        proc = subprocess.run(
            [str(BINARY), str(in_path), "0", "2", "2", str(out_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0

        # Missing file
        proc = subprocess.run(
            [str(BINARY), str(Path(tmp) / "nope.raw"), "2", "2", "1", str(out_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0

        # Same-file input/output rejection (direct path, symlink, hardlink) without truncating input
        same_vol = make_winding_snake()
        same_in = Path(tmp) / "same_in.raw"
        same_vol.tofile(same_in)
        orig_bytes = same_in.read_bytes()
        sym_out = Path(tmp) / "same_sym.raw"
        sym_out.symlink_to(same_in)
        hard_out = Path(tmp) / "same_hard.raw"
        os.link(same_in, hard_out)

        for target in (same_in, sym_out, hard_out):
            for extra in ([], ["--depth", "3"]):
                p = subprocess.run(
                    [str(BINARY), str(same_in), "12", "12", "12", str(target), *extra],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                assert p.returncode != 0, f"Expected same-file rejection for {target} ({extra})"
                assert "distinct" in p.stderr.lower(), f"Expected distinct-file error, got: {p.stderr}"
                assert same_in.read_bytes() == orig_bytes, "Input file was modified or truncated!"

        # GPU fused binary input validation: reject byte > 1 at start, middle, and final voxel
        for pos in (0, 500, 13 * 17 * 37 - 1):
            bad = np.zeros((13, 17, 37), dtype=np.uint8)
            bad.ravel()[pos] = 2 if pos % 2 == 0 else 255
            bad_path = Path(tmp) / f"bad_{pos}.raw"
            bad_out = Path(tmp) / f"bad_out_{pos}.bin"
            bad.tofile(bad_path)
            for extra in ([], ["--depth", "3"]):
                p = subprocess.run(
                    [str(BINARY), str(bad_path), "13", "17", "37", str(bad_out), *extra],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                assert p.returncode != 0, f"Expected failure on non-binary byte at {pos} ({extra})"
                assert "binary" in p.stderr.lower(), f"Expected binary error message, got: {p.stderr}"
                assert not bad_out.exists(), "Output file must not be written on non-binary rejection"

    # Unwritable binary archive directory must silently fall back and still succeed
    vol = make_winding_snake()
    expected = reference_spanning_pores(vol)
    actual, _, _ = run_metal(vol, extra_env={"PORE_METAL_CACHE_DIR": "/dev/null/cannot_create"})
    assert np.array_equal(actual, expected)

    print("  PASS  CLI errors, same-file guard, GPU non-binary rejection (whole+slab), and cache fallback")


def test_c_abi_dylib() -> None:
    print("Running persistent C-ABI libpore_metal.dylib (ctypes) tests...")
    lib = load_dylib()
    rc = lib.pore_metal_init()
    assert rc == 0, f"pore_metal_init failed: {lib.pore_metal_last_error()}"

    rng = np.random.default_rng(777)
    vol = (rng.random((19, 17, 37)) < 0.34).astype(np.uint8)
    expected = reference_spanning_pores(vol)
    exp_fg = int(np.count_nonzero(expected))
    exp_sp = int(np.count_nonzero(expected == 2))

    # 1. pore_metal_solve (file-to-file, whole and slabbed)
    with tempfile.TemporaryDirectory() as tmp:
        in_p = Path(tmp) / "in.raw"
        out_p = Path(tmp) / "out.bin"
        vol.tofile(in_p)
        for depth in (0, 1, 3, 16):
            st = PoreMetalStats()
            rc = lib.pore_metal_solve(
                str(in_p).encode(), 19, 17, 37, str(out_p).encode(), depth, ctypes.byref(st)
            )
            assert rc == 0, f"pore_metal_solve(depth={depth}) failed: {lib.pore_metal_last_error()}"
            got = np.fromfile(out_p, dtype=np.uint8).reshape(vol.shape)
            assert np.array_equal(got, expected)
            assert st.foreground == exp_fg
            assert st.spanning == exp_sp
            assert st.compile_ms == 0.0, "Persistent dylib must not recompile on subsequent calls"

        # Same-file input/output rejection via C-ABI (direct, symlink, hardlink) without truncating input
        orig_bytes = in_p.read_bytes()
        sym_p = Path(tmp) / "in_sym.raw"
        sym_p.symlink_to(in_p)
        hard_p = Path(tmp) / "in_hard.raw"
        os.link(in_p, hard_p)
        for target in (in_p, sym_p, hard_p):
            for depth in (0, 3):
                rc = lib.pore_metal_solve(
                    str(in_p).encode(), 19, 17, 37, str(target).encode(), depth, None
                )
                assert rc == 1, f"Expected PORE_METAL_ERR_INVALID (1) for same-file {target}, got {rc}"
                err_msg = lib.pore_metal_last_error().decode()
                assert "distinct" in err_msg.lower(), f"Expected distinct-file error, got: {err_msg}"
                assert in_p.read_bytes() == orig_bytes, "Input file was modified or truncated by C-ABI!"
    print("  PASS  pore_metal_solve (whole + depth=1,3,16, same-file guard, zero recompile)")

    # 2. pore_metal_solve_buffer (in-memory, whole + slabbed + non-binary error)
    out_arr = np.empty_like(vol)
    for depth in (0, 3):
        st = PoreMetalStats()
        rc = lib.pore_metal_solve_buffer(
            vol.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            19,
            17,
            37,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            depth,
            ctypes.byref(st),
        )
        assert rc == 0
        assert np.array_equal(out_arr, expected)
        assert st.foreground == exp_fg and st.spanning == exp_sp

    bad = vol.copy()
    bad[10, 8, 35] = 7
    rc = lib.pore_metal_solve_buffer(
        bad.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        19,
        17,
        37,
        out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        0,
        None,
    )
    assert rc == 3, f"Expected PORE_METAL_ERR_NON_BINARY (3), got {rc}"
    err_msg = lib.pore_metal_last_error().decode()
    assert "binary" in err_msg.lower(), f"Unexpected error msg: {err_msg}"

    # Verify thread-local pore_metal_last_error isolation under concurrent threads
    thread_errors: list[str] = []
    barrier = threading.Barrier(2)

    def worker_non_binary() -> None:
        out_local = np.empty_like(bad)
        for _ in range(5):
            rc_local = lib.pore_metal_solve_buffer(
                bad.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                19, 17, 37,
                out_local.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                0, None,
            )
            barrier.wait()
            msg = lib.pore_metal_last_error().decode()
            if rc_local != 3 or "binary" not in msg.lower():
                thread_errors.append(f"worker_non_binary got rc={rc_local} msg={msg!r}")

    def worker_invalid_dims() -> None:
        out_local = np.empty_like(vol)
        for _ in range(5):
            rc_local = lib.pore_metal_solve_buffer(
                vol.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                0, 17, 37,
                out_local.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                0, None,
            )
            barrier.wait()
            msg = lib.pore_metal_last_error().decode()
            if rc_local != 1 or "positive" not in msg.lower():
                thread_errors.append(f"worker_invalid_dims got rc={rc_local} msg={msg!r}")

    t1 = threading.Thread(target=worker_non_binary)
    t2 = threading.Thread(target=worker_invalid_dims)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not thread_errors, f"Thread-local last_error failed: {thread_errors}"
    print("  PASS  pore_metal_solve_buffer + GPU non-binary + thread-local last_error")

    # 3. Hybrid CPU Stitch + GPU pore_metal_label_slab / pore_metal_classify_slab
    def hybrid_gpu_slab_solve(arr: np.ndarray, depth: int) -> tuple[np.ndarray, int, int]:
        Z, Y, X = arr.shape
        area = Y * X
        parent: dict[int, int] = {}

        def root(a: int) -> int:
            while a in parent:
                b = parent[a]
                parent[a] = parent.get(b, b)
                a = parent[a]
            return a

        slabs_meta = []
        base = 0
        prev_bot = None
        inlet = None

        for z0 in range(0, Z, depth):
            slab = np.ascontiguousarray(arr[z0 : min(Z, z0 + depth)])
            sz = slab.shape[0]
            top = np.empty(area, dtype=np.uint32)
            bot = np.empty(area, dtype=np.uint32)
            face_roots = np.empty(2 * area, dtype=np.uint32)
            face_count = ctypes.c_uint32(0)
            gpu_ms = ctypes.c_double(0.0)

            rc = lib.pore_metal_label_slab(
                slab.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sz,
                Y,
                X,
                top.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                bot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                face_roots.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                2 * area,
                ctypes.byref(face_count),
                ctypes.byref(gpu_ms),
            )
            assert rc == 0, f"label_slab failed: {lib.pore_metal_last_error()}"
            fc = int(face_count.value)
            slabs_meta.append((z0, sz, slab, base, fc, face_roots[:fc].copy()))

            top_g = top.copy()
            bot_g = bot.copy()
            top_g[top_g != 0] += base
            bot_g[bot_g != 0] += base
            if prev_bot is not None:
                both = (prev_bot != 0) & (top_g != 0)
                pairs = np.unique((prev_bot[both].astype(np.uint64) << 32) | top_g[both])
                for p in pairs.tolist():
                    ra, rb = root(p >> 32), root(p & 0xFFFFFFFF)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
            else:
                inlet = top_g
            prev_bot = bot_g
            base += fc

        assert inlet is not None and prev_bot is not None
        in_roots = {root(i) for i in np.unique(inlet).tolist() if i}
        out_roots = {root(i) for i in np.unique(prev_bot).tolist() if i}
        through = in_roots & out_roots

        accepted = np.zeros(base + 1, dtype=np.uint8)
        for a in through:
            accepted[a] = 1
        for a in parent:
            if root(a) in through:
                accepted[a] = 1

        out_full = np.empty_like(arr)
        tot_fg = 0
        tot_sp = 0
        for z0, sz, slab, sbase, fc, froots in slabs_meta:
            status = accepted[sbase : sbase + fc + 1].copy()
            status[0] = 0
            slab_out = np.empty_like(slab)
            fg = ctypes.c_uint64(0)
            sp = ctypes.c_uint64(0)
            rc = lib.pore_metal_classify_slab(
                slab.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sz,
                Y,
                X,
                froots.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if fc > 0 else None,
                status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if fc > 0 else None,
                fc,
                slab_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(fg),
                ctypes.byref(sp),
                None,
            )
            assert rc == 0, f"classify_slab failed: {lib.pore_metal_last_error()}"
            out_full[z0 : z0 + sz] = slab_out
            tot_fg += int(fg.value)
            tot_sp += int(sp.value)
        return out_full, tot_fg, tot_sp

    for name, arr in [
        ("snake", make_winding_snake()),
        ("multitile_snake", make_multitile_snake()),
        ("prime_19x17x37", vol),
        ("all_rock", np.zeros((7, 11, 35), dtype=np.uint8)),
        ("all_pore", np.ones((7, 11, 35), dtype=np.uint8)),
    ]:
        exp = reference_spanning_pores(arr)
        for d in (1, 3, 7):
            got, fg, sp = hybrid_gpu_slab_solve(arr, depth=d)
            assert np.array_equal(got, exp), f"Hybrid slab mismatch on {name} depth={d}"
            assert fg == int(np.count_nonzero(exp))
            assert sp == int(np.count_nonzero(exp == 2))
    print("  PASS  pore_metal_label_slab + pore_metal_classify_slab hybrid scheduling")


def pack_bits_u64(vol: np.ndarray, *, dirty_pad: bool = False) -> np.ndarray:
    """Pack (Z, Y, X) bool/uint8 volume into little-endian uint64 words (Z, Y, W64)."""
    assert vol.ndim == 3
    Z, Y, X = vol.shape
    w64 = (X + 63) // 64
    padded_x = w64 * 64
    if padded_x == X:
        bits_u8 = (vol != 0).astype(np.uint8)
    else:
        bits_u8 = np.zeros((Z, Y, padded_x), dtype=np.uint8)
        bits_u8[:, :, :X] = vol != 0
        if dirty_pad:
            bits_u8[:, :, X:] = 1
    packed = np.packbits(bits_u8, axis=2, bitorder="little")
    return np.ascontiguousarray(packed).view(np.uint64).reshape((Z, Y, w64))


def unpack_bits_u64(words: np.ndarray, X: int) -> np.ndarray:
    """Unpack (Z, Y, W64) little-endian uint64 words into (Z, Y, X) uint8 {0,1}."""
    Z, Y, w64 = words.shape
    raw = np.ascontiguousarray(words, dtype=np.uint64).view(np.uint8).reshape((Z, Y, w64 * 8))
    unpacked = np.unpackbits(raw, axis=2, bitorder="little")
    return unpacked[:, :, :X]


def assert_zero_padding_bits(words: np.ndarray, X: int, label: str) -> None:
    """Verify all padding bits (>= X % 64) in tail uint64 words are zero."""
    rem = X & 63
    if rem == 0:
        return
    pad_mask = np.uint64(~((1 << rem) - 1) & 0xFFFFFFFFFFFFFFFF)
    tail = words[:, :, -1]
    assert np.all((tail & pad_mask) == 0), f"[{label}] Non-zero padding bits in tail u64!"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_metal_bit(
    words: np.ndarray,
    X: int,
    *,
    as_json: bool = True,
    extra_env: dict[str, str] | None = None,
) -> tuple[np.ndarray, dict | None]:
    assert words.dtype == np.uint64 and words.ndim == 3
    Z, Y, w64 = words.shape
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "input.bit"
        out_path = Path(tmp) / "output.bit"
        np.ascontiguousarray(words).tofile(in_path)
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        cmd = [str(BINARY), "--bitpacked", str(in_path), str(Z), str(Y), str(X), str(out_path)]
        if as_json:
            cmd.append("--json")
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise AssertionError(
                f"pore-metal --bitpacked failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
            )
        out_words = np.fromfile(out_path, dtype=np.uint64)
        assert out_words.size == Z * Y * w64
        meta = json.loads(proc.stdout) if as_json else None
        return out_words.reshape((Z, Y, w64)), meta


def test_h6_bitpacked_exact() -> None:
    print("Running H6-BUF 1-bit CLI + C-ABI exact oracle & hardening tests...")
    lib = load_dylib()
    assert lib.pore_metal_init() == 0

    rng = np.random.default_rng(2026)
    zz, yy, xx = np.indices((13, 19, 37))
    v_diag = np.zeros((8, 8, 8), dtype=np.uint8)
    for i in range(8):
        v_diag[i, i, 0] = 1
        v_diag[i, i, i] = 1

    cases: list[tuple[str, np.ndarray]] = [
        ("1x1x1_rock", np.zeros((1, 1, 1), dtype=np.uint8)),
        ("1x1x1_pore", np.ones((1, 1, 1), dtype=np.uint8)),
        ("z1_slice", (rng.random((1, 17, 19)) < 0.4).astype(np.uint8)),
        ("prime_13x17x19", (rng.random((13, 17, 19)) < 0.34).astype(np.uint8)),
        ("prime_29x7x11", (rng.random((29, 7, 11)) < 0.42).astype(np.uint8)),
        ("prime_17x19x37", (rng.random((17, 19, 37)) < 0.33).astype(np.uint8)),
        ("x_exact64", (rng.random((9, 11, 64)) < 0.35).astype(np.uint8)),
        ("x_65_tail1", (rng.random((9, 11, 65)) < 0.35).astype(np.uint8)),
        ("x_127_tail63", (rng.random((7, 9, 127)) < 0.35).astype(np.uint8)),
        ("3d_checkerboard_13x19x37", ((zz + yy + xx) & 1).astype(np.uint8)),
        ("diagonal_not_connected", v_diag),
        ("winding_snake", make_winding_snake()),
        ("multitile_snake_13x19x67", make_multitile_snake()),
        ("all_rock_9x9x9", np.zeros((9, 9, 9), dtype=np.uint8)),
        ("all_pore_9x9x9", np.ones((9, 9, 9), dtype=np.uint8)),
    ]

    for name, vol in cases:
        Z, Y, X = vol.shape
        expected_u8 = reference_spanning_pores(vol)
        expected_span = (expected_u8 == 2).astype(np.uint8)
        exp_fg = int(np.count_nonzero(vol))
        exp_sp = int(np.count_nonzero(expected_span))

        # Dirty padding bits in tail u64 must be masked off on read and zeroed on write
        words_dirty = pack_bits_u64(vol, dirty_pad=True)

        # 1. CLI --bitpacked (also force extraCap=0 on prime_13x17x19 and checkerboard to exercise overflow realloc)
        extra_env = {"PORE_METAL_H6_EXTRA_CAP": "0"} if name in ("prime_13x17x19", "3d_checkerboard_13x19x37") else None
        out_cli, meta = run_metal_bit(words_dirty, X, as_json=True, extra_env=extra_env)
        assert_zero_padding_bits(out_cli, X, f"cli:{name}")
        assert np.array_equal(unpack_bits_u64(out_cli, X), expected_span), f"CLI bit mismatch on {name}"
        assert meta is not None and meta["foreground"] == exp_fg and meta["spanning"] == exp_sp

        # 2. C-ABI pore_metal_solve_bit (file-to-file)
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "in.bit"
            out_p = Path(tmp) / "out.bit"
            words_dirty.tofile(in_p)
            st = PoreMetalStats()
            rc = lib.pore_metal_solve_bit(str(in_p).encode(), Z, Y, X, str(out_p).encode(), ctypes.byref(st))
            assert rc == 0, f"pore_metal_solve_bit failed on {name}: {lib.pore_metal_last_error()}"
            out_file = np.fromfile(out_p, dtype=np.uint64).reshape(words_dirty.shape)
            assert_zero_padding_bits(out_file, X, f"cabi_file:{name}")
            assert np.array_equal(out_file, out_cli)
            assert st.foreground == exp_fg and st.spanning == exp_sp

        # 3. C-ABI pore_metal_solve_bit_buffer (in-memory)
        out_buf = np.full_like(words_dirty, np.uint64(0xFFFFFFFFFFFFFFFF))
        st = PoreMetalStats()
        rc = lib.pore_metal_solve_bit_buffer(
            words_dirty.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            Z, Y, X,
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(st),
        )
        assert rc == 0, f"pore_metal_solve_bit_buffer failed on {name}: {lib.pore_metal_last_error()}"
        assert_zero_padding_bits(out_buf, X, f"cabi_buf:{name}")
        assert np.array_equal(out_buf, out_cli)
        assert st.foreground == exp_fg and st.spanning == exp_sp

        # 4. H6-BUF u8 mode parity (forced via PORE_METAL_H6_U8=1)
        out_h6_u8, _, meta_u8 = run_metal(vol, as_json=True, extra_env={"PORE_METAL_H6_U8": "1"})
        assert np.array_equal(out_h6_u8, expected_u8), f"H6-U8 mismatch on {name}"
        assert meta_u8 is not None and meta_u8["foreground"] == exp_fg and meta_u8["spanning"] == exp_sp

    # H6-U8 non-binary rejection check
    with tempfile.TemporaryDirectory() as tmp:
        bad = np.zeros((9, 11, 13), dtype=np.uint8)
        bad[4, 5, 6] = 2
        bad_in = Path(tmp) / "bad.raw"
        bad_out = Path(tmp) / "bad.bin"
        bad.tofile(bad_in)
        env = os.environ.copy()
        env["PORE_METAL_H6_U8"] = "1"
        p = subprocess.run(
            [str(BINARY), str(bad_in), "9", "11", "13", str(bad_out)],
            check=False, env=env, capture_output=True, text=True,
        )
        assert p.returncode != 0 and "binary" in p.stderr.lower() and not bad_out.exists()

    # Same-file rejection & CLI error checks for --bitpacked + pore_metal_solve_bit
    with tempfile.TemporaryDirectory() as tmp:
        sample = pack_bits_u64(make_winding_snake())
        in_p = Path(tmp) / "same.bit"
        sample.tofile(in_p)
        orig = in_p.read_bytes()
        sym_p = Path(tmp) / "same_sym.bit"
        sym_p.symlink_to(in_p)
        hard_p = Path(tmp) / "same_hard.bit"
        os.link(in_p, hard_p)

        for target in (in_p, sym_p, hard_p):
            p = subprocess.run(
                [str(BINARY), "--bitpacked", str(in_p), "12", "12", "12", str(target)],
                check=False, capture_output=True, text=True,
            )
            assert p.returncode != 0 and "distinct" in p.stderr.lower()
            assert in_p.read_bytes() == orig

            rc = lib.pore_metal_solve_bit(str(in_p).encode(), 12, 12, 12, str(target).encode(), None)
            assert rc == 1 and "distinct" in lib.pore_metal_last_error().decode().lower()
            assert in_p.read_bytes() == orig

        # --depth is rejected with --bitpacked
        p_depth = subprocess.run(
            [str(BINARY), "--bitpacked", str(in_p), "12", "12", "12", str(Path(tmp) / "o.bit"), "--depth", "4"],
            check=False, capture_output=True, text=True,
        )
        assert p_depth.returncode != 0 and "--depth" in p_depth.stderr

        # Wrong file size rejected
        p_size = subprocess.run(
            [str(BINARY), "--bitpacked", str(in_p), "12", "12", "128", str(Path(tmp) / "o.bit")],
            check=False, capture_output=True, text=True,
        )
        assert p_size.returncode != 0 and "does not match" in p_size.stderr

    # NULL pointer rejection on C-ABI bit APIs
    assert lib.pore_metal_solve_bit(None, 4, 4, 4, b"/tmp/x.bit", None) == 1
    assert lib.pore_metal_solve_bit_buffer(None, 4, 4, 4, None, None) == 1
    print("  PASS  H6-BUF 1-bit CLI/C-ABI/H6-U8 edge cases, dirty padding, overflow realloc, same-file guard")


def test_h6_real_datasets_sha256() -> None:
    """Verify SHA-256 parity across --bitpacked, pore_metal_solve_bit, and u8 solver on real datasets."""
    datasets = [
        ("random", (96, 96, 96), True),
        ("font", (300, 288, 288), True),
        ("Berea128", (128, 724, 724), True),
        ("berea", (1024, 724, 724), False),
    ]
    available = [d for d in datasets if (DATA_DIR / f"{d[0]}.bit").is_file() and (DATA_DIR / f"{d[0]}.raw").is_file()]
    if not available:
        print("  SKIP  real dataset SHA-256 parity (data/*.bit not present)")
        return

    print("Running real-dataset SHA-256 parity tests (random, font, Berea128, berea)...")
    lib = load_dylib()
    with tempfile.TemporaryDirectory() as tmp:
        for name, (Z, Y, X), check_u8_pack in available:
            bit_in = DATA_DIR / f"{name}.bit"
            raw_in = DATA_DIR / f"{name}.raw"
            out_bit_cli = Path(tmp) / f"{name}_cli.bit"
            out_bit_cabi = Path(tmp) / f"{name}_cabi.bit"

            # Force overflow realloc explicitly on random.bit (39.5% multi-comp blocks)
            env = os.environ.copy()
            if name == "random":
                env["PORE_METAL_H6_EXTRA_CAP"] = "16"
            proc = subprocess.run(
                [str(BINARY), "--bitpacked", str(bit_in), str(Z), str(Y), str(X), str(out_bit_cli), "--json"],
                check=True, capture_output=True, text=True, env=env,
            )
            meta_cli = json.loads(proc.stdout)
            h_cli = sha256_file(out_bit_cli)

            st_bit = PoreMetalStats()
            rc = lib.pore_metal_solve_bit(str(bit_in).encode(), Z, Y, X, str(out_bit_cabi).encode(), ctypes.byref(st_bit))
            assert rc == 0, f"solve_bit failed on {name}: {lib.pore_metal_last_error()}"
            h_cabi = sha256_file(out_bit_cabi)
            assert h_cli == h_cabi
            assert st_bit.foreground == meta_cli["foreground"] and st_bit.spanning == meta_cli["spanning"]

            if check_u8_pack:
                # Compare against legacy u8 solver output packed to 1-bit (exact ground truth)
                out_u8 = Path(tmp) / f"{name}_leg.u8"
                env_leg = os.environ.copy()
                env_leg["PORE_METAL_H6_U8"] = "0"
                proc_u8 = subprocess.run(
                    [str(BINARY), str(raw_in), str(Z), str(Y), str(X), str(out_u8), "--json"],
                    check=True, capture_output=True, text=True, env=env_leg,
                )
                meta_u8 = json.loads(proc_u8.stdout)
                u8_arr = np.fromfile(out_u8, dtype=np.uint8).reshape((Z, Y, X))
                packed_ref = pack_bits_u64((u8_arr == 2).astype(np.uint8))
                ref_path = Path(tmp) / f"{name}_ref.bit"
                packed_ref.tofile(ref_path)
                h_ref = sha256_file(ref_path)
                assert h_cli == h_ref, f"SHA-256 mismatch vs u8 reference on {name}: {h_cli} != {h_ref}"
                assert meta_cli["foreground"] == meta_u8["foreground"]
                assert meta_cli["spanning"] == meta_u8["spanning"]

                # Also verify H6-U8 matches legacy u8 byte-for-byte
                out_h6_u8 = Path(tmp) / f"{name}_h6.u8"
                env_h6 = os.environ.copy()
                env_h6["PORE_METAL_H6_U8"] = "1"
                subprocess.run(
                    [str(BINARY), str(raw_in), str(Z), str(Y), str(X), str(out_h6_u8)],
                    check=True, capture_output=True, text=True, env=env_h6,
                )
                assert sha256_file(out_h6_u8) == sha256_file(out_u8), f"H6-U8 != legacy u8 on {name}"
            else:
                # 537M berea: verify exact known counts + chunk-by-chunk parity against u8 solver
                assert meta_cli["foreground"] == 112101129
                assert meta_cli["spanning"] == 110333645
                out_u8 = Path(tmp) / f"{name}_h6.u8"
                st_u8 = PoreMetalStats()
                rc = lib.pore_metal_solve(str(raw_in).encode(), Z, Y, X, str(out_u8).encode(), 0, ctypes.byref(st_u8))
                assert rc == 0
                assert st_u8.foreground == meta_cli["foreground"] and st_u8.spanning == meta_cli["spanning"]
                # Verify chunk-by-chunk bit parity between berea H6-U8 output and berea.bit output!
                w64 = (X + 63) // 64
                bit_mm = np.memmap(out_bit_cli, dtype=np.uint64, mode="r", shape=(Z, Y, w64))
                u8_mm = np.memmap(out_u8, dtype=np.uint8, mode="r", shape=(Z, Y, X))
                for z0 in range(0, Z, 64):
                    z1 = min(Z, z0 + 64)
                    expected_chunk = pack_bits_u64((u8_mm[z0:z1] == 2).astype(np.uint8))
                    assert np.array_equal(bit_mm[z0:z1], expected_chunk), f"berea bit vs u8 mismatch in z={z0}..{z1}"
                del bit_mm, u8_mm

            print(f"  PASS  {name} {Z}x{Y}x{X} sha256={h_cli[:16]} fg={meta_cli['foreground']} sp={meta_cli['spanning']}")


def test_large_benchmarks() -> None:
    print("Running larger volume GPU tests on Apple M1...")
    rng = np.random.default_rng(123)

    vol128 = (rng.random((128, 128, 128)) < 0.32).astype(np.uint8)
    out128, timing128, _ = run_metal(vol128, timing=True)
    assert np.all(out128[vol128 == 0] == 0)
    assert np.all(np.isin(out128[vol128 == 1], [1, 2]))
    assert np.any(out128 == 2), "Expected spanning cluster at p=0.32 in 128^3"
    print(f"  PASS  128^3 (p=0.32): {timing128}")

    vol256 = (rng.random((256, 256, 256)) < 0.32).astype(np.uint8)
    out256, timing256, _ = run_metal(vol256, timing=True)
    assert np.all(out256[vol256 == 0] == 0)
    assert np.all(np.isin(out256[vol256 == 1], [1, 2]))
    assert np.any(out256 == 2), "Expected spanning cluster at p=0.32 in 256^3"
    print(f"  PASS  256^3 (p=0.32): {timing256}")

    vol256_all = np.ones((256, 256, 256), dtype=np.uint8)
    out256_all, timing256_all, meta256 = run_metal(vol256_all, timing=True, as_json=True)
    assert np.all(out256_all == 2), "All-pore 256^3 must be all 2s"
    assert meta256 is not None and meta256["foreground"] == 256**3 and meta256["spanning"] == 256**3
    print(f"  PASS  256^3 (all-pore stress): {timing256_all}")


def main() -> int:
    if not BINARY.is_file() or not DYLIB.is_file():
        print(f"Build artifacts missing ({BINARY}, {DYLIB}). Run 'make -C metal' first.", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    test_edge_cases()
    test_random_fuzz()
    test_slabbed_mode()
    test_cli_and_gpu_validation()
    test_c_abi_dylib()
    test_h6_bitpacked_exact()
    test_h6_real_datasets_sha256()
    test_large_benchmarks()
    dt = time.perf_counter() - t0
    print(f"\nAll Metal tests passed in {dt:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
