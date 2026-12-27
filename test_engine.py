"""End-to-end parity against two independent flood fills."""

import subprocess

import numpy as np
import pytest

from engine import load_metal_lib
from porepath import ROOT, run


def oracle(mask):
    def reach(face):
        cells = {(face, int(y), int(x)) for y, x in zip(*np.nonzero(mask[face]))}
        todo = list(cells)
        while todo:
            p = todo.pop()
            for i in range(3):
                for step in (-1, 1):
                    q = p[:i] + (p[i] + step,) + p[i + 1 :]
                    if 0 <= q[i] < mask.shape[i] and mask[q] and q not in cells:
                        cells.add(q)
                        todo.append(q)
        return cells

    out = mask.copy()
    for cell in reach(0) & reach(len(mask) - 1):
        out[cell] = 2
    return out


def cases():
    yield np.zeros((5, 7, 9), np.uint8)
    yield np.ones((3, 3, 3), np.uint8)
    yield np.ones((1, 1, 1), np.uint8)
    yield np.eye(11, dtype=np.uint8)[None]
    yield np.indices((6, 8, 8)).sum(axis=0).astype(np.uint8) % 2
    a = np.zeros((8, 5, 11), np.uint8)
    # One path has to cross the z=3 interface three times.
    a[:5, 0, 0] = a[4, 0, :5] = a[1:5, 0, 4] = a[1, 0, 4:9] = a[1:, 0, 8] = 1
    a[3, 0:3, 8] = 1
    a[:, 4, 10] = 1
    a[2, 2, 3] = 1
    yield a
    rng = np.random.default_rng(449)
    for shape in [(1, 6, 11), (7, 1, 1), (8, 1, 7), (9, 6, 11), (17, 21, 20)]:
        for p in [0.13, 0.35, 0.76]:
            yield (rng.random(shape) < p).astype(np.uint8)


def _require_metal(method):
    if method == "metal" and not (
        (ROOT / "metal/pore-metal").is_file() or load_metal_lib() is not None
    ):
        pytest.skip("build optional Metal backend first")
    if method == "hybrid" and load_metal_lib() is None:
        pytest.skip("build optional Metal dylib with GPU access first")


@pytest.mark.parametrize(
    "method",
    [
        "reference",
        "compressed",
        "selective",
        "packed-all",
        "all-runs",
        "blood-native",
        "adaptive",
        "recompute",
        "metal",
        "hybrid",
    ],
)
def test_parity(method, tmp_path):
    _require_metal(method)
    file = tmp_path / "input.raw"
    for i, mask in enumerate(cases()):
        mask.tofile(file)
        expected = oracle(mask)
        depths = [3] if method in ("reference", "metal") else [1, 3, 64]
        for depth in depths:
            result = run(file, mask.shape, tmp_path, method, workers=3, depth=depth)
            actual = np.fromfile(tmp_path / "volume.bin", np.uint8).reshape(mask.shape)
            np.testing.assert_array_equal(
                actual, expected, err_msg=f"{method} case {i}, {depth=}"
            )
            assert result["spanning"] == np.count_nonzero(expected == 2)
            assert result["foreground"] == mask.sum()


def test_errors(tmp_path):
    file = tmp_path / "input.raw"
    file.write_bytes(bytes([0, 2]))
    for shape in [(1, 1, 2), (2, 2, 2), (1, 0, 2)]:
        with pytest.raises(ValueError):
            run(file, shape, tmp_path)
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize(
    "method",
    ["selective", "blood-native", "adaptive", "recompute", "reference", "compressed", "metal", "hybrid"],
)
def test_nonbinary_rejected(method, tmp_path):
    _require_metal(method)
    file = tmp_path / "bad.raw"
    file.write_bytes(bytes([0, 1, 0, 255]))
    with pytest.raises((ValueError, subprocess.CalledProcessError)) as exc_info:
        run(file, (2, 1, 2), tmp_path, method, depth=1)
    msg = str(exc_info.value).lower()
    assert any(k in msg for k in ("binary", "voxel", "0 or 1")), msg
    assert not (tmp_path / "volume.bin").exists()


def test_truncated_during_reconstruction(tmp_path):
    from engine import Slab, render

    path = tmp_path / "truncated.raw"
    path.write_bytes(bytes([1]))
    slab = Slab(0, 2, 1, 1, np.empty((0, 3), np.uint32))
    with pytest.raises(ValueError, match="changed"):
        render(path, slab, np.array([False, True]))


def test_hybrid_rejects_short_file(tmp_path):
    if load_metal_lib() is None:
        pytest.skip("build optional Metal dylib with GPU access first")
    from engine import analyze_hybrid

    path = tmp_path / "short.raw"
    path.write_bytes(bytes([1, 0]))
    with pytest.raises(ValueError, match="byte per voxel"):
        analyze_hybrid(path, (2, 2, 2), tmp_path / "out.bin", depth=1, workers=1)


@pytest.mark.parametrize("method", ["blood-native", "adaptive", "recompute", "metal"])
def test_bitpacked_parity(method, tmp_path):
    _require_metal(method)
    from samples import pack_bitfile

    bit_in = tmp_path / "input.bit"
    for i, mask in enumerate(cases()):
        pack_bitfile(mask, bit_in)
        expected = oracle(mask)
        depths = [3] if method == "metal" else [1, 3, 64]
        for depth in depths:
            result = run(
                bit_in,
                mask.shape,
                tmp_path,
                method,
                workers=3,
                depth=depth,
                bitpacked=True,
            )
            z, y, x = mask.shape
            w = (x + 63) // 64
            span_words = np.fromfile(tmp_path / "volume.span.bit", dtype="<u8")
            span_bits = np.unpackbits(
                span_words.view(np.uint8).reshape(z, y, w * 8),
                axis=2,
                bitorder="little",
            )[:, :, :x]
            actual = mask + span_bits
            np.testing.assert_array_equal(
                actual, expected, err_msg=f"bitpacked {method} case {i}, {depth=}"
            )
            assert result["spanning"] == np.count_nonzero(expected == 2)
            assert result["foreground"] == mask.sum()
