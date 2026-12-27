"""Unit and Fontainebleau regression tests for porepath.codec."""

from pathlib import Path

import cc3d
import lz4.frame
import numpy as np
import pytest

from codec import decode, encode

ROOT = Path(__file__).resolve().parent


def _roundtrip(runs: np.ndarray) -> bytes:
    payload = encode(runs)
    assert isinstance(payload, bytes)
    out = decode(payload)
    assert out.dtype == np.uint32
    assert out.shape == runs.shape
    np.testing.assert_array_equal(out, runs)
    return payload


def test_empty():
    runs = np.empty((0, 3), dtype=np.uint32)
    payload = _roundtrip(runs)
    assert len(payload) == 5


def test_single_run():
    _roundtrip(np.array([[0, 1, 1]], dtype=np.uint32))
    _roundtrip(np.array([[0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF]], dtype=np.uint32))


def test_uint32_max_range_and_boundaries():
    u32_max = np.iinfo(np.uint32).max
    cases = [
        # Full span from 0 to uint32 max in a single delta
        np.array([[0, 1, 0], [u32_max, u32_max, u32_max]], dtype=np.uint32),
        # High base with tiny deltas (exercises s0 + cumsum near uint32 max)
        np.array(
            [
                [u32_max - 5, 1, 10],
                [u32_max - 3, 2, 11],
                [u32_max - 3, 0, 12],
                [u32_max, 0xFFFF, 0x1_0000],
            ],
            dtype=np.uint32,
        ),
        # Width boundary transitions: 255/256 and 65535/65536
        np.array(
            [
                [0, 0xFF, 0xFF],
                [0xFF, 0x100, 0x100],
                [0xFF + 0x100, 0xFFFF, 0xFFFF],
                [0xFF + 0x100 + 0xFFFF, 0x1_0000, 0x1_0000],
                [0xFF + 0x100 + 0xFFFF + 0x1_0000, u32_max, u32_max],
            ],
            dtype=np.uint32,
        ),
        # All identical starts (zero deltas)
        np.array([[42, 1, 7], [42, 2, 8], [42, 3, 9]], dtype=np.uint32),
    ]
    for runs in cases:
        _roundtrip(runs)


def test_noncontiguous_inputs():
    rng = np.random.default_rng(449)
    n = 200
    starts = np.cumsum(rng.integers(0, 500, size=n, dtype=np.uint32), dtype=np.uint32)
    lengths = rng.integers(1, 300, size=n, dtype=np.uint32)
    labels = rng.integers(1, 70000, size=n, dtype=np.uint32)
    base = np.column_stack((starts, lengths, labels))

    # Row-strided slice
    _roundtrip(base[::3])
    # Fortran-contiguous layout
    fortran = np.asfortranarray(base)
    assert not fortran.flags.c_contiguous
    _roundtrip(fortran)
    # Transposed view with non-standard strides
    wide = np.zeros((3, n * 2), dtype=np.uint32)
    wide[:, ::2] = base.T
    view = wide[:, ::2].T
    assert not view.flags.c_contiguous and not view.flags.f_contiguous
    _roundtrip(view)


def test_validation_errors():
    with pytest.raises(ValueError):
        encode(np.zeros((4, 2), dtype=np.uint32))
    with pytest.raises(ValueError):
        encode(np.zeros((4, 3), dtype=np.int32))
    with pytest.raises(ValueError):
        encode(np.array([[10, 1, 1], [9, 1, 1]], dtype=np.uint32))
    with pytest.raises(ValueError):
        decode(b"")
    with pytest.raises(ValueError):
        decode(b"\x99\x00\x00\x00\x00")
    with pytest.raises(ValueError):
        decode(b"\x01\x00\x00\x00\x00extra")
    with pytest.raises(ValueError):
        decode(b"\x01\x01\x00\x00\x00\x00\x00")


def test_fontainebleau_ratio():
    path = ROOT / "data" / "font.raw"
    if not path.is_file():
        pytest.skip("data/font.raw not present")

    vol = np.fromfile(path, dtype=np.uint8).reshape(300, 288, 288)
    full_lz4_bytes = 0
    codec_bytes = 0
    for z0 in range(0, 300, 32):
        sub = vol[z0 : z0 + 32]
        labels, count = cc3d.connected_components(
            sub, connectivity=6, return_N=True, out_dtype=np.uint32
        )
        full_lz4_bytes += len(
            lz4.frame.compress(labels.astype(np.min_scalar_type(count)))
        )

        d, y, x = labels.shape
        padded = np.zeros((d, y, x + 2), dtype=np.uint32)
        padded[:, :, 1:-1] = labels
        flat = padded.ravel()
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        vals = flat[changes[:-1]]
        nz = vals != 0
        sp, ep = changes[:-1][nz], changes[1:][nz]
        runs = np.column_stack(
            (
                ((sp // (x + 2)) * x + (sp % (x + 2)) - 1).astype(np.uint32),
                (ep - sp).astype(np.uint32),
                vals[nz].astype(np.uint32),
            )
        )
        if count:
            dom = int(np.bincount(runs[:, 2]).argmax())
            runs = runs[runs[:, 2] != dom]
        codec_bytes += len(_roundtrip(runs))

    assert full_lz4_bytes / codec_bytes >= 10.0
