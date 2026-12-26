"""Prepare immutable normalized inputs from the public DRP benchmark."""

import argparse
import gzip
import hashlib
import urllib.request
from pathlib import Path
import numpy as np

SAMPLES = {
    "font": (
        "fontainebleau/segmented-exxon",
        (300, 288, 288),
        "86c7a3ab49f116d48b8cf519567f12d6a4c93e040bb118aba2768c771e62fdc9",
    ),
    "berea": (
        "berea/segmented-stanford",
        (1024, 724, 724),
        "b02d522a4308d94b2f2f5fca24c35e6a5f0df390d9ec1db7481b801e14a9a3ec",
    ),
}


def prepare(name):
    data = Path("data")
    data.mkdir(exist_ok=True)
    sample, shape, digest = SAMPLES[name]
    archive = data / (name + ".gz")
    if not archive.exists():
        url = f"https://raw.githubusercontent.com/fkrzikalla/drp-benchmarks/master/images/{sample}.raw.gz"
        with urllib.request.urlopen(url, timeout=60) as req:
            blob = req.read(32 * 1024 * 1024)
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError("Unexpected download checksum")
            archive.write_bytes(blob)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected archive checksum")
    path = data / (name + ".raw")
    with gzip.open(archive) as src, path.open("wb") as dst:
        while block := src.read(4 * 1024 * 1024):
            (np.frombuffer(block, np.uint8) == 0).tofile(dst)
    if path.stat().st_size != np.prod(shape):
        raise ValueError("Unexpected shape")
    print(path, *shape)
    if name == "font":
        raw = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
        raw[102:198, 96:192, 96:192].tofile(data / "Fontainebleau.raw")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=SAMPLES, default="font", nargs="?")
    prepare(parser.parse_args().sample)
