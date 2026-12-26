"""Local HTTP server for the Porepath viewer with optional live execution API."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import uuid
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from porepath import ALL_METHODS

ROOT = Path(__file__).resolve().parent
LIVE_RUNS_DIR = ROOT / "out" / "live_runs"
MAX_STORED_RUNS = 20
MAX_WORKERS = 8
RUN_ID_RE = re.compile(r"^[0-9a-f]{12}$")

WHITELISTED_DATASETS = [
    ("Fontainebleau", "Fontainebleau (96³)", "data/Fontainebleau.raw", (96, 96, 96)),
    ("Berea96", "Berea Sandstone (96³)", "data/Berea96.raw", (96, 96, 96)),
    ("random", "Fragmented Control (96³)", "data/random.raw", (96, 96, 96)),
    ("font", "Fontainebleau Full (300×288²)", "data/font.raw", (300, 288, 288)),
]

_REF_LOCK = threading.Lock()
_REF_DATASET_LOCKS: dict[str, threading.Lock] = {}
_REF_SHA_CACHE: dict[str, str] = {}

_RUN_SEMAPHORE = threading.Semaphore(1)
_RUNS_LOCK = threading.Lock()
_ACTIVE_RUNS: set[str] = set()


def detect_datasets() -> dict[str, dict]:
    found = {}
    for did, label, rel, shape in WHITELISTED_DATASETS:
        path = ROOT / rel
        if path.is_file() and path.stat().st_size == math.prod(shape):
            found[did] = {
                "id": did,
                "label": label,
                "path": path,
                "shape": list(shape),
                "voxels": math.prod(shape),
            }
    return found


def detect_methods() -> list[str]:
    has_metal_bin = (ROOT / "metal" / "pore-metal").is_file()
    has_metal_lib = (ROOT / "metal" / "libpore_metal.dylib").is_file()
    methods = []
    for method in ALL_METHODS:
        if method == "metal" and not (has_metal_bin or has_metal_lib):
            continue
        if method == "hybrid" and not has_metal_lib:
            continue
        methods.append(method)
    return methods


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _get_dataset_ref_lock(did: str) -> threading.Lock:
    with _REF_LOCK:
        lock = _REF_DATASET_LOCKS.get(did)
        if lock is None:
            lock = threading.Lock()
            _REF_DATASET_LOCKS[did] = lock
        return lock


def reference_sha256(dataset: dict) -> str:
    did = dataset["id"]
    with _REF_LOCK:
        cached = _REF_SHA_CACHE.get(did)
    if cached is not None:
        return cached

    ds_lock = _get_dataset_ref_lock(did)
    with ds_lock:
        with _REF_LOCK:
            cached = _REF_SHA_CACHE.get(did)
        if cached is not None:
            return cached

        ref_dir = LIVE_RUNS_DIR / f"_ref_{did}"
        ref_bin = ref_dir / "volume.bin"
        if not ref_bin.is_file() or ref_bin.stat().st_size != dataset["voxels"]:
            ref_dir.mkdir(parents=True, exist_ok=True)
            z, y, x = dataset["shape"]
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "porepath.py"),
                    str(dataset["path"]),
                    str(z),
                    str(y),
                    str(x),
                    "--method",
                    "reference",
                    "--out",
                    str(ref_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
        digest = sha256_file(ref_bin)
        with _REF_LOCK:
            _REF_SHA_CACHE[did] = digest
        return digest


def prune_old_runs():
    with _RUNS_LOCK:
        if not LIVE_RUNS_DIR.is_dir():
            return
        entries: list[tuple[float, Path]] = []
        for d in LIVE_RUNS_DIR.iterdir():
            if not RUN_ID_RE.match(d.name) or d.name in _ACTIVE_RUNS:
                continue
            try:
                if not d.is_dir():
                    continue
                mtime = d.stat().st_mtime
            except FileNotFoundError:
                continue
            entries.append((mtime, d))
        entries.sort(key=lambda item: item[0], reverse=True)
        for _, stale in entries[MAX_STORED_RUNS:]:
            shutil.rmtree(stale, ignore_errors=True)


class LiveHandler(SimpleHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _validate_post_headers(self) -> bool:
        port = self.server.server_port
        allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

        origin = self.headers.get("Origin")
        if origin is not None and origin.strip() not in allowed_origins:
            self._send_json(
                {"error": "Cross-origin requests are not allowed"},
                HTTPStatus.FORBIDDEN,
            )
            return False

        sec_fetch_site = self.headers.get("Sec-Fetch-Site")
        if sec_fetch_site is not None and sec_fetch_site.strip().lower() not in (
            "same-origin",
            "none",
        ):
            self._send_json(
                {"error": "Cross-site requests are not allowed"},
                HTTPStatus.FORBIDDEN,
            )
            return False

        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._send_json(
                {"error": "Content-Type must be application/json"},
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            )
            return False

        return True

    def do_GET(self):
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/live":
            datasets = detect_datasets()
            self._send_json(
                {
                    "live": True,
                    "methods": detect_methods(),
                    "datasets": [
                        {
                            "id": d["id"],
                            "label": d["label"],
                            "shape": d["shape"],
                            "voxels": d["voxels"],
                        }
                        for d in datasets.values()
                    ],
                    "max_workers": MAX_WORKERS,
                }
            )
            return

        if clean_path.startswith("/live-runs/"):
            parts = clean_path.strip("/").split("/")
            if (
                len(parts) == 3
                and RUN_ID_RE.match(parts[1])
                and parts[2] in ("result.json", "volume.bin")
            ):
                target = LIVE_RUNS_DIR / parts[1] / parts[2]
                try:
                    data = target.read_bytes()
                except FileNotFoundError:
                    data = None
                if data is not None:
                    ctype = (
                        "application/json; charset=utf-8"
                        if parts[2].endswith(".json")
                        else "application/octet-stream"
                    )
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return

        super().do_GET()

    def do_POST(self):
        clean_path = self.path.split("?", 1)[0]
        if clean_path != "/api/run":
            self._send_json({"error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)
            return

        if not self._validate_post_headers():
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16384:
                raise ValueError("Invalid request body size.")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise TypeError("Request body must be a JSON object.")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        datasets = detect_datasets()
        methods = detect_methods()
        did = body.get("dataset")
        method = body.get("method")
        if did not in datasets:
            self._send_json(
                {"error": f"Unknown dataset: {did!r}"}, HTTPStatus.BAD_REQUEST
            )
            return
        if method not in methods:
            self._send_json(
                {"error": f"Unsupported method: {method!r}"}, HTTPStatus.BAD_REQUEST
            )
            return

        ds = datasets[did]
        z, y, x = ds["shape"]
        try:
            raw_workers = body.get("workers")
            workers = 4 if raw_workers is None else int(raw_workers)
            raw_depth = body.get("depth")
            depth = min(32, z) if raw_depth is None else int(raw_depth)
        except (TypeError, ValueError):
            self._send_json(
                {"error": "workers and depth must be integers."}, HTTPStatus.BAD_REQUEST
            )
            return

        if not (1 <= workers <= MAX_WORKERS):
            self._send_json(
                {"error": f"workers must be between 1 and {MAX_WORKERS}."},
                HTTPStatus.BAD_REQUEST,
            )
            return
        if not (1 <= depth <= z):
            self._send_json(
                {"error": f"depth must be between 1 and {z}."}, HTTPStatus.BAD_REQUEST
            )
            return

        if not _RUN_SEMAPHORE.acquire(blocking=False):
            self._send_json(
                {"error": "A live run is already in progress"},
                HTTPStatus.TOO_MANY_REQUESTS,
            )
            return

        run_id = uuid.uuid4().hex[:12]
        run_dir = LIVE_RUNS_DIR / run_id
        with _RUNS_LOCK:
            _ACTIVE_RUNS.add(run_id)
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(ROOT / "porepath.py"),
                str(ds["path"]),
                str(z),
                str(y),
                str(x),
                "--method",
                method,
                "--workers",
                str(workers),
                "--depth",
                str(depth),
                "--out",
                str(run_dir),
            ]
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False, timeout=60
            )
            if proc.returncode != 0:
                shutil.rmtree(run_dir, ignore_errors=True)
                msg = (proc.stderr or proc.stdout or "porepath.py failed").strip()
                self._send_json({"error": msg}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            digest = sha256_file(run_dir / "volume.bin")
            ref_digest = reference_sha256(ds)
            prune_old_runs()
            self._send_json(
                {
                    "run_id": run_id,
                    "result": result,
                    "sha256": digest,
                    "reference_sha256": ref_digest,
                    "verified": digest == ref_digest,
                    "result_url": f"./live-runs/{run_id}/result.json",
                    "volume_url": f"./live-runs/{run_id}/volume.bin",
                }
            )
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            shutil.rmtree(run_dir, ignore_errors=True)
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            with _RUNS_LOCK:
                _ACTIVE_RUNS.discard(run_id)
            _RUN_SEMAPHORE.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=ROOT / "out" / "site")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8449)
    cfg = parser.parse_args()
    if not cfg.site.is_dir():
        parser.error(f"Site directory not found: {cfg.site} (run make_view.py first)")

    handler = partial(LiveHandler, directory=str(cfg.site))
    server = ThreadingHTTPServer((cfg.host, cfg.port), handler)
    print(f"Porepath live viewer serving {cfg.site} at http://{cfg.host}:{cfg.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
