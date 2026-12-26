#!/usr/bin/env python3
"""Standalone correctness and performance tests for ./metal/pore-metal."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np

METAL_DIR = Path(__file__).resolve().parent.parent
BINARY = METAL_DIR / "pore-metal"

if "pytest" in sys.modules and not BINARY.is_file():
    import pytest

    pytest.skip("build optional Metal backend first", allow_module_level=True)


def reference_spanning_pores(vol: np.ndarray) -> np.ndarray:
    """Exact 6-connected CPU reference oracle (BFS per component).

    Input:  uint8 3D array (Z, Y, X) with 0=rock, non-zero=pore.
    Output: uint8 3D array (Z, Y, X) with 0=rock, 1=non-spanning pore, 2=spanning pore.
    """
    assert vol.ndim == 3
    Z, Y, X = vol.shape
    out = np.zeros_like(vol, dtype=np.uint8)
    visited = np.zeros_like(vol, dtype=np.bool_)

    # Quick vectorized path for large volumes: use BFS only on pore voxels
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


def run_metal(vol: np.ndarray, *, timing: bool = False) -> tuple[np.ndarray, str]:
    assert vol.dtype == np.uint8 and vol.ndim == 3
    Z, Y, X = vol.shape
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "input.raw"
        out_path = Path(tmp) / "output.bin"
        np.ascontiguousarray(vol).tofile(in_path)
        env = os.environ.copy()
        if timing:
            env["PORE_METAL_TIMING"] = "1"
        proc = subprocess.run(
            [str(BINARY), str(in_path), str(Z), str(Y), str(X), str(out_path)],
            capture_output=True,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"pore-metal failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
            )
        raw = np.fromfile(out_path, dtype=np.uint8)
        assert raw.size == vol.size, f"Expected {vol.size} bytes, got {raw.size}"
        return raw.reshape((Z, Y, X)), proc.stderr.strip()


def assert_matches_oracle(name: str, vol: np.ndarray) -> None:
    expected = reference_spanning_pores(vol)
    actual, _ = run_metal(vol)
    if not np.array_equal(actual, expected):
        diff = np.argwhere(actual != expected)
        z, y, x = diff[0]
        raise AssertionError(
            f"[{name}] Mismatch at {len(diff)} voxels; first at (z={z}, y={y}, x={x}): "
            f"expected={expected[z, y, x]}, actual={actual[z, y, x]}"
        )
    print(f"  PASS  {name} {vol.shape}")


def test_edge_cases() -> None:
    print("Running edge-case tests...")

    # 1x1x1 rock and pore
    assert_matches_oracle("1x1x1_rock", np.zeros((1, 1, 1), dtype=np.uint8))
    assert_matches_oracle("1x1x1_pore", np.ones((1, 1, 1), dtype=np.uint8))

    # Z=1 single slice: every pore touches both z=0 and z=Z-1
    rng = np.random.default_rng(1)
    assert_matches_oracle("z1_slice", (rng.random((1, 17, 19)) < 0.4).astype(np.uint8))

    # Degenerate 1D volumes
    v_x = np.ones((1, 1, 64), dtype=np.uint8)
    v_x[0, 0, 20] = 0
    assert_matches_oracle("1d_x", v_x)

    v_y = np.ones((1, 64, 1), dtype=np.uint8)
    v_y[0, 30, 0] = 0
    assert_matches_oracle("1d_y", v_y)

    v_z_span = np.ones((64, 1, 1), dtype=np.uint8)
    assert_matches_oracle("1d_z_span", v_z_span)

    v_z_broken = np.ones((64, 1, 1), dtype=np.uint8)
    v_z_broken[32, 0, 0] = 0
    assert_matches_oracle("1d_z_broken", v_z_broken)

    # All rock / all pore
    assert_matches_oracle("all_rock", np.zeros((16, 16, 16), dtype=np.uint8))
    assert_matches_oracle("all_pore", np.ones((16, 16, 16), dtype=np.uint8))

    # Top-only, bottom-only, floating internal
    v_dead = np.zeros((10, 10, 10), dtype=np.uint8)
    v_dead[0:9, 1, 1] = 1  # touches z=0 only
    v_dead[1:10, 4, 4] = 1  # touches z=9 only
    v_dead[3:7, 7, 7] = 1  # floating
    assert_matches_oracle("dead_ends_and_floating", v_dead)

    # Diagonal-only (18-connected and 26-connected) must NOT connect
    v_diag = np.zeros((8, 8, 8), dtype=np.uint8)
    for i in range(8):
        v_diag[i, i, 0] = 1  # 18-connected diagonal
        v_diag[i, i, i] = 1  # 26-connected diagonal
    actual, _ = run_metal(v_diag)
    assert np.all(actual[v_diag == 1] == 1), "Diagonal pores must not span under 6-connectivity"
    assert_matches_oracle("diagonal_not_connected", v_diag)

    # Winding U-turn / spiral with dead-end side branches
    v_snake = np.zeros((12, 12, 12), dtype=np.uint8)
    # Go down from z=0 to z=9 at (y=1, x=1)
    v_snake[0:10, 1, 1] = 1
    # Turn in +y to y=5 at z=9
    v_snake[9, 1:6, 1] = 1
    # Go UP from z=9 back to z=2 at (y=5, x=1)
    v_snake[2:10, 5, 1] = 1
    # Turn in +x to x=8 at z=2
    v_snake[2, 5, 1:9] = 1
    # Go down to z=11 at (y=5, x=8) -> reaches z=Z-1!
    v_snake[2:12, 5, 8] = 1
    # Add dead-end side branches attached to the spanning path
    v_snake[5, 1, 1:7] = 1  # branch off first leg
    v_snake[2, 5:11, 5] = 1  # branch off top bridge
    # Add disconnected nearby pore (1 voxel gap & diagonal neighbor)
    v_snake[0:10, 3, 3] = 1
    v_snake[6, 2, 2] = 1  # diagonal to (5,1,1)
    assert_matches_oracle("winding_snake_with_branches", v_snake)


def test_random_fuzz() -> None:
    print("Running randomized fuzz tests across percolation thresholds...")
    rng = np.random.default_rng(42)
    cases = [
        ("prime_13x17x19_p31", (13, 17, 19), 0.3116),
        ("prime_29x7x11_p40", (29, 7, 11), 0.40),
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


def test_cli_errors() -> None:
    print("Running CLI validation tests...")
    # Help exits 0
    proc = subprocess.run([str(BINARY), "--help"], capture_output=True, text=True)
    assert proc.returncode == 0, f"--help should exit 0, got {proc.returncode}"

    # Wrong arg count
    proc = subprocess.run([str(BINARY)], capture_output=True, text=True)
    assert proc.returncode != 0

    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "small.raw"
        out_path = Path(tmp) / "out.bin"
        in_path.write_bytes(bytes([0, 1, 0, 1]))

        # Size mismatch (4 bytes vs 2x2x2=8)
        proc = subprocess.run(
            [str(BINARY), str(in_path), "2", "2", "2", str(out_path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0 and "does not match" in proc.stderr

        # Zero dimension
        proc = subprocess.run(
            [str(BINARY), str(in_path), "0", "2", "2", str(out_path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0

        # Missing file
        proc = subprocess.run(
            [str(BINARY), str(Path(tmp) / "nope.raw"), "2", "2", "1", str(out_path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0

    print("  PASS  CLI error handling")


def test_large_benchmarks() -> None:
    print("Running larger volume GPU tests on Apple M1...")
    rng = np.random.default_rng(123)

    # 128^3 at percolation threshold
    vol128 = (rng.random((128, 128, 128)) < 0.32).astype(np.uint8)
    out128, timing128 = run_metal(vol128, timing=True)
    # Sanity checks: rock stays 0, pores are 1 or 2, spanning pores exist
    assert np.all(out128[vol128 == 0] == 0)
    assert np.all(np.isin(out128[vol128 == 1], [1, 2]))
    assert np.any(out128 == 2), "Expected spanning cluster at p=0.32 in 128^3"
    print(f"  PASS  128^3 (p=0.32): {timing128}")

    # 256^3 at percolation threshold (16.7M voxels)
    vol256 = (rng.random((256, 256, 256)) < 0.32).astype(np.uint8)
    out256, timing256 = run_metal(vol256, timing=True)
    assert np.all(out256[vol256 == 0] == 0)
    assert np.all(np.isin(out256[vol256 == 1], [1, 2]))
    assert np.any(out256 == 2), "Expected spanning cluster at p=0.32 in 256^3"
    print(f"  PASS  256^3 (p=0.32): {timing256}")

    # 256^3 all-pore stress test (high atomic contention check)
    vol256_all = np.ones((256, 256, 256), dtype=np.uint8)
    out256_all, timing256_all = run_metal(vol256_all, timing=True)
    assert np.all(out256_all == 2), "All-pore 256^3 must be all 2s"
    print(f"  PASS  256^3 (all-pore stress): {timing256_all}")


def main() -> int:
    if not BINARY.exists():
        print(f"Binary not found: {BINARY}. Run 'make -C metal' first.", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    test_edge_cases()
    test_random_fuzz()
    test_cli_errors()
    test_large_benchmarks()
    dt = time.perf_counter() - t0
    print(f"\nAll Metal tests passed in {dt:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
