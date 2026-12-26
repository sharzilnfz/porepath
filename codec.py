"""Fast lossless codec for minority exception run tables."""

import struct

import lz4.frame
import numpy as np

_VERSION = 1
_EMPTY_HDR = struct.Struct("<BI")
_HDR = struct.Struct("<BIIBBB")
_DTYPES = {1: np.dtype("<u1"), 2: np.dtype("<u2"), 4: np.dtype("<u4")}


def _min_width(arr: np.ndarray) -> int:
    if arr.size == 0:
        return 1
    peak = int(arr.max())
    if peak <= 0xFF:
        return 1
    if peak <= 0xFFFF:
        return 2
    return 4


def _pack_column(arr: np.ndarray, width: int) -> bytes:
    if arr.size == 0:
        return b""
    compact = np.ascontiguousarray(arr, dtype=_DTYPES[width])
    if width == 1:
        return compact.tobytes()
    return compact.view(np.uint8).reshape(arr.size, width).T.tobytes()


def _unpack_column(buf: memoryview, count: int, width: int, offset: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=_DTYPES[width])
    if width == 1:
        return np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    planes = np.frombuffer(
        buf, dtype=np.uint8, count=count * width, offset=offset
    ).reshape(width, count)
    return np.ascontiguousarray(planes.T).view(_DTYPES[width]).ravel()


def encode(runs: np.ndarray) -> bytes:
    """Encode a (n, 3) uint32 run table [flat_start, length, label] to bytes."""
    arr = np.asarray(runs)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected shape (n, 3), got {arr.shape}")
    if arr.dtype != np.uint32:
        raise ValueError(f"Expected dtype uint32, got {arr.dtype}")

    n = arr.shape[0]
    if n == 0:
        return _EMPTY_HDR.pack(_VERSION, 0)

    starts = arr[:, 0]
    lengths = arr[:, 1]
    labels = arr[:, 2]
    if n > 1 and np.any(starts[1:] < starts[:-1]):
        raise ValueError("Run starts must be nondecreasing")

    s0 = int(starts[0])
    deltas = starts[1:] - starts[:-1]
    ws = _min_width(deltas)
    wl = _min_width(lengths)
    wc = _min_width(labels)

    body = b"".join(
        (
            _pack_column(deltas, ws),
            _pack_column(lengths, wl),
            _pack_column(labels, wc),
        )
    )
    return _HDR.pack(_VERSION, n, s0, ws, wl, wc) + lz4.frame.compress(body)


def decode(payload: bytes) -> np.ndarray:
    """Decode bytes produced by encode() back to an identical (n, 3) uint32 array."""
    view = memoryview(payload)
    if len(view) < _EMPTY_HDR.size:
        raise ValueError("Truncated codec header")
    version, n = _EMPTY_HDR.unpack_from(view, 0)
    if version != _VERSION:
        raise ValueError(f"Unsupported codec version: {version}")
    if n == 0:
        if len(view) != _EMPTY_HDR.size:
            raise ValueError("Unexpected trailing bytes for empty payload")
        return np.empty((0, 3), dtype=np.uint32)

    if len(view) < _HDR.size:
        raise ValueError("Truncated codec header")
    _, n, s0, ws, wl, wc = _HDR.unpack_from(view, 0)
    if ws not in _DTYPES or wl not in _DTYPES or wc not in _DTYPES:
        raise ValueError(f"Invalid column widths: {(ws, wl, wc)}")

    body = memoryview(lz4.frame.decompress(view[_HDR.size :]))
    expected = (n - 1) * ws + n * wl + n * wc
    if len(body) != expected:
        raise ValueError(f"Expected {expected} decoded bytes, got {len(body)}")

    out = np.empty((n, 3), dtype=np.uint32)
    out[0, 0] = s0
    off = 0
    if n > 1:
        deltas = _unpack_column(body, n - 1, ws, off)
        np.cumsum(deltas, dtype=np.uint32, out=out[1:, 0])
        out[1:, 0] += np.uint32(s0)
        off += (n - 1) * ws
    out[:, 1] = _unpack_column(body, n, wl, off)
    off += n * wl
    out[:, 2] = _unpack_column(body, n, wc, off)
    return out
