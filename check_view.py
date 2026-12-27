"""End-to-end Playwright, security, and bundler verification for the Porepath viewer."""

import json
import os
import re
import tempfile
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

import make_view
import serve_live

ROOT = Path(__file__).resolve().parent


def find_chromium() -> str | None:
    env = os.getenv("CHROMIUM")
    if env and Path(env).exists():
        return env
    cache_roots = [
        Path.home() / "Library" / "Caches" / "ms-playwright",
        Path.home() / ".cache" / "ms-playwright",
    ]
    candidates = []
    for root in cache_roots:
        if not root.is_dir():
            continue
        candidates.extend(root.glob("**/chrome-headless-shell"))
        candidates.extend(root.glob("**/Chromium"))
    candidates = [p for p in candidates if p.is_file() and os.access(p, os.X_OK)]
    if not candidates:
        return None
    candidates.sort(key=lambda p: str(p), reverse=True)
    return str(candidates[0])


def assert_no_hud_overlap(page, label: str):
    left = page.locator("#hudControls").bounding_box()
    right = page.locator("#hudRight").bounding_box()
    assert left and right, f"{label}: missing HUD bounding boxes"
    horiz = (
        left["x"] < right["x"] + right["width"]
        and left["x"] + left["width"] > right["x"]
    )
    vert = (
        left["y"] < right["y"] + right["height"]
        and left["y"] + left["height"] > right["y"]
    )
    assert not (horiz and vert), f"{label}: HUD overlap left={left} right={right}"


def count_teal_pixels_on_canvas(page, selector: str) -> int:
    return page.evaluate(
        """(sel) => {
            const src = document.querySelector(sel);
            const tmp = document.createElement('canvas');
            tmp.width = src.width;
            tmp.height = src.height;
            const ctx = tmp.getContext('2d');
            ctx.drawImage(src, 0, 0);
            const data = ctx.getImageData(0, 0, tmp.width, tmp.height).data;
            let teal = 0;
            for (let i = 0; i < data.length; i += 4) {
                const r = data[i], g = data[i + 1], b = data[i + 2];
                // Porepath spanning teal ~ (45, 212, 191); shaded 3D teal has g > 140, b > 130, r < 95
                if (r < 95 && g > 145 && b > 135 && g - r > 70) {
                    teal++;
                }
            }
            return teal;
        }""",
        selector,
    )


def verify_xss_escaping(browser):
    """Verify </script> and line separators in synthetic presets/benchmarks are safely escaped."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        res_dir = tmp_path / "res"
        res_dir.mkdir()
        (res_dir / "volume.bin").write_bytes(bytes([0, 1, 2, 2, 0, 1, 2, 2]))
        (res_dir / "result.json").write_text(
            json.dumps(
                {
                    "name": "Safe </script><script>window.__xss=1</script> Rock",
                    "shape": [2, 2, 2],
                    "seconds": 0.001,
                    "method": "blood-native",
                    "workers": 1,
                    "foreground": 6,
                    "spanning": 4,
                    "corrected_voxels": 2,
                }
            ),
            encoding="utf-8",
        )
        bench_dir = tmp_path / "results"
        bench_dir.mkdir()
        (bench_dir / "font.csv").write_text(
            "round,method,workers,depth,seconds,wall_seconds,peak_rss_mb,retained_run_bytes,foreground,spanning,sha256,verified\n"
            '1,"blood-native</script>\u2028\u2029",1,2,0.01,0.02,10.0,100,6,4,abc</script>,True\n',
            encoding="utf-8",
        )
        site_dir = tmp_path / "site"
        make_view.bundle(
            res_dir,
            site_dir,
            presets=[("</script><script>window.__xss=2</script>", res_dir)],
            results_dir=bench_dir,
        )
        html = (site_dir / "offline.html").read_text(encoding="utf-8")
        assert "\\u003c/script\\u003e" in html, "Expected escaped </script> in offline.html"
        assert "\u2028" not in html and "\u2029" not in html, "Raw U+2028/U+2029 leaked into offline.html"
        assert html.count("</script>") == 1, f"Expected exactly 1 closing </script> tag, found {html.count('</script>')}"

        page = browser.new_page(viewport={"width": 1280, "height": 720})
        errors = []
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on(
            "console",
            lambda msg: errors.append(f"console.{msg.type}: {msg.text}")
            if msg.type == "error"
            else None,
        )
        page.goto((site_dir / "offline.html").resolve().as_uri())
        expect(page.locator("#glTelemetry")).to_contain_text("tris")
        assert page.evaluate("window.__xss === undefined"), "XSS payload executed!"
        assert not errors, f"XSS synthetic page errors: {errors}"
        page.close()
    print("  PASS offline.html XSS escaping & single-script integrity")


def verify_live_server_security():
    """Verify serve_live.py rejects cross-origin, cross-site, wrong Content-Type, and busy runs."""
    site_dir = ROOT / "out" / "site"

    class QuietHandler(serve_live.LiveHandler):
        def log_message(self, format, *args):
            pass

    handler = partial(QuietHandler, directory=str(site_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def post(headers: dict, payload: bytes) -> int:
        req = urllib.request.Request(
            f"{base}/api/run", data=payload, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            return exc.code

    try:
        with urllib.request.urlopen(f"{base}/api/live", timeout=5) as resp:
            assert resp.status == 200
            info = json.loads(resp.read().decode("utf-8"))
            assert info["live"] is True
            assert info["max_workers"] == 8, f"Expected max_workers=8, got {info['max_workers']}"

        body = json.dumps({"dataset": "Fontainebleau", "method": "blood-native", "workers": 1, "depth": 16}).encode()

        # Cross-origin rejected with 403
        status = post({"Content-Type": "application/json", "Origin": "http://evil.example"}, body)
        assert status == 403, f"Expected 403 for cross-origin POST, got {status}"

        # Cross-site Sec-Fetch-Site rejected with 403
        status = post(
            {
                "Content-Type": "application/json",
                "Origin": base,
                "Sec-Fetch-Site": "cross-site",
            },
            body,
        )
        assert status == 403, f"Expected 403 for Sec-Fetch-Site: cross-site, got {status}"

        # Non-JSON Content-Type rejected with 415
        status = post(
            {
                "Content-Type": "text/plain",
                "Origin": base,
                "Sec-Fetch-Site": "same-origin",
            },
            body,
        )
        assert status == 415, f"Expected 415 for text/plain POST, got {status}"

        # Busy semaphore rejected with 429
        assert serve_live._RUN_SEMAPHORE.acquire(blocking=False)
        try:
            status = post(
                {
                    "Content-Type": "application/json",
                    "Origin": base,
                    "Sec-Fetch-Site": "same-origin",
                },
                body,
            )
            assert status == 429, f"Expected 429 when a live run is already active, got {status}"
        finally:
            serve_live._RUN_SEMAPHORE.release()
    finally:
        server.shutdown()
        server.server_close()
    print("  PASS serve_live.py CSRF (403), Content-Type (415), concurrency (429), and /api/live")


def smoke():
    audit_dir = ROOT / ".audit"
    audit_dir.mkdir(exist_ok=True)
    for legacy in audit_dir.glob("v2_*.png"):
        legacy.unlink(missing_ok=True)

    offline_path = ROOT / "out" / "site" / "offline.html"
    offline_uri = offline_path.resolve().as_uri()
    chromium_path = find_chromium()
    print(f"Using Chromium: {chromium_path or 'playwright-default'}")

    # Verify primary volume is not double-encoded in offline.html
    offline_html = offline_path.read_text(encoding="utf-8")
    if "globalThis.porepathPresets=" in offline_html:
        assert '"usePrimaryData": true' in offline_html, (
            "Expected primary preset in offline.html to reuse globalThis.porepathData"
        )

    verify_live_server_security()

    with sync_playwright() as p:
        launch_kwargs = {"args": ["--enable-unsafe-swiftshader"]}
        if chromium_path:
            launch_kwargs["executable_path"] = chromium_path
        browser = p.chromium.launch(**launch_kwargs)

        verify_xss_escaping(browser)

        # 1. Desktop (1350x840, 1280x720, 990x768) & Mobile (380x840) layout + core checks
        for width, height in [(1350, 840), (1280, 720), (990, 768), (380, 840)]:
            page = browser.new_page(viewport={"width": width, "height": height})
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(f"pageerror: {e}"))
            page.on(
                "console",
                lambda msg, errors=errors: errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            page.goto(offline_uri)
            expect(page.locator("#dropOverlay")).to_be_hidden()
            expect(page.locator("#viewportEmpty")).to_be_hidden()
            expect(page.locator("#glTelemetry")).to_contain_text("tris")
            expect(page.locator("#statusText")).to_have_text("Embedded Demo")

            scroll_w = page.evaluate("document.documentElement.scrollWidth")
            assert scroll_w <= width, f"{width}x{height}: horizontal overflow ({scroll_w} > {width})"

            if width >= 990:
                assert_no_hud_overlap(page, f"{width}x{height}")

            if (width, height) == (1350, 840):
                # Wait briefly for smooth camera settle before hero screenshot
                page.wait_for_timeout(350)
                page.screenshot(path=str(audit_dir / "desktop.png"))

                # Verify Voxels Corrected displays on blood-native default preset
                expect(page.locator("#metaMethod")).to_have_text("blood-native")
                expect(page.locator("#rowCorrected")).to_be_visible()
                expect(page.locator("#hpcCorrected")).to_contain_text("582")

                # Verify preset switching (including back to primary via usePrimaryData)
                preset_btns = page.locator("#presetBar .preset-btn")
                if preset_btns.count() > 1:
                    preset_btns.nth(1).click()
                    expect(page.locator("#metaName")).not_to_have_text("Fontainebleau")
                    preset_btns.nth(0).click()
                    expect(page.locator("#metaName")).to_have_text("Fontainebleau")

                # Verify Slabs toggle (default active for out/demo with 4 slabs)
                slabs_btn = page.locator("#btnToggleSlabs")
                expect(slabs_btn).to_be_enabled()
                expect(slabs_btn).to_have_class("hud-btn active")
                slabs_btn.click()
                expect(slabs_btn).to_have_class("hud-btn")
                slabs_btn.click()
                expect(slabs_btn).to_have_class("hud-btn active")

                # Verify pore filter clears teal pixels from BOTH 3D slice/mesh and 2D slice
                page.locator("#btnToggleBox").click()
                page.locator("#btnToggleSlabs").click()
                page.wait_for_timeout(120)
                teal_3d_both = count_teal_pixels_on_canvas(page, "#glCanvas")
                assert teal_3d_both > 500, f"Expected spanning teal pixels in 'both' mode, got {teal_3d_both}"
                page.locator("[data-pore-filter=isolated]").click()
                page.wait_for_timeout(180)
                teal_2d = count_teal_pixels_on_canvas(page, "#sliceCanvas")
                teal_3d = count_teal_pixels_on_canvas(page, "#glCanvas")
                assert teal_2d == 0, f"Expected 0 teal pixels on 2D slice in isolated mode, got {teal_2d}"
                assert teal_3d == 0, f"Expected 0 teal pixels on 3D canvas in isolated mode, got {teal_3d}"
                page.locator("[data-pore-filter=both]").click()
                page.locator("#btnToggleBox").click()
                page.locator("#btnToggleSlabs").click()

                # Verify chkSyncClip axis switching Z -> Y -> X never jams previous axes
                page.locator("[data-axis=z]").click()
                page.locator("#chkSyncClip").check()
                z_max_before = int(page.locator("#clipZMax").input_value())
                assert z_max_before < 96, f"Expected Z clip synced < 96, got {z_max_before}"
                page.locator("[data-axis=y]").click()
                assert int(page.locator("#clipZMin").input_value()) == 0
                assert int(page.locator("#clipZMax").input_value()) == 96, "Z axis jammed after switching to Y"
                assert int(page.locator("#clipYMax").input_value()) < 96
                page.locator("[data-axis=x]").click()
                assert int(page.locator("#clipYMin").input_value()) == 0
                assert int(page.locator("#clipYMax").input_value()) == 96, "Y axis jammed after switching to X"
                assert int(page.locator("#clipXMax").input_value()) < 96
                page.locator("#chkSyncClip").uncheck()

                # Verify Point Cloud lazy build & slice navigation
                page.locator("[data-render-mode=points]").click()
                expect(page.locator("#glTelemetry")).to_contain_text("pts")
                page.locator("[data-render-mode=surface]").click()
                old = page.locator("#sliceSlider").input_value()
                page.locator("#btnSliceNext").click()
                assert page.locator("#sliceSlider").input_value() != old

                # Verify Benchmarks drawer, storage 0 B adaptive, & method-isolated weak scaling
                page.locator("#btnBenchmarks").click()
                expect(page.locator("#benchmarksModal")).to_be_visible()
                expect(page.locator("#benchVerifiedBadge")).to_contain_text("SHA-256")
                assert page.locator("#svgStorage svg rect").count() > 0
                assert page.locator("#svgPerf svg rect").count() > 0
                assert page.locator("#svgScaling svg polyline").count() > 0

                storage_text = page.locator("#svgStorage").inner_text()
                assert "0 B" in storage_text, f"Expected '0 B' adaptive highlight in storage chart: {storage_text}"

                scaling_text = page.locator("#svgScaling").inner_text()
                assert "blood-native" in scaling_text, f"Expected blood-native label in scaling chart: {scaling_text}"
                assert re.search(r"\b27 ms\b", scaling_text), f"Expected ~27 ms 1w blood-native weak bar: {scaling_text}"
                assert re.search(r"\b33 ms\b", scaling_text), f"Expected ~33 ms 2w blood-native weak bar: {scaling_text}"
                assert re.search(r"\b45 ms\b", scaling_text), f"Expected ~45 ms 4w blood-native weak bar: {scaling_text}"
                assert not re.search(r"\b47 ms\b", scaling_text), (
                    f"Cross-method averaged 47 ms midpoint still present: {scaling_text}"
                )

                page.wait_for_timeout(150)
                page.screenshot(path=str(audit_dir / "benchmarks.png"))
                page.locator("#btnCloseBenchmarks").click()
                expect(page.locator("#benchmarksModal")).to_be_hidden()

            if (width, height) == (380, 840):
                page.wait_for_timeout(250)
                page.screenshot(path=str(audit_dir / "mobile.png"))

            assert not errors, f"{width}x{height} errors: {errors}"
            page.close()
            print(f"  PASS {width}x{height}")

        # 2. Verify 300x288x288 (out/blood) loads cleanly with 2x preview fallback without throwing
        blood_json = ROOT / "out" / "blood" / "result.json"
        blood_bin = ROOT / "out" / "blood" / "volume.bin"
        if blood_json.is_file() and blood_bin.is_file():
            page = browser.new_page(viewport={"width": 1350, "height": 840})
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(f"pageerror: {e}"))
            page.on(
                "console",
                lambda msg, errors=errors: errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            page.goto(offline_uri)
            expect(page.locator("#glTelemetry")).to_contain_text("tris")
            page.locator("#localFileInput").set_input_files([str(blood_json), str(blood_bin)])
            expect(page.locator("#metaShape")).to_have_text("300×288×288", timeout=15000)
            expect(page.locator("#previewBadge")).to_be_visible()
            expect(page.locator("#previewBadge")).to_contain_text("2×")
            expect(page.locator("#glTelemetry")).to_contain_text("2× preview")
            slice_dims = page.evaluate(
                "() => [document.getElementById('sliceCanvas').width, document.getElementById('sliceCanvas').height]"
            )
            assert slice_dims == [288, 288], f"Expected full-res 288x288 2D slice, got {slice_dims}"
            assert not errors, f"out/blood errors: {errors}"
            page.close()
            print("  PASS out/blood (300x288x288) 2x 3D preview + full-res 2D fallback")

        browser.close()
    print("All desktop, mobile, benchmarks, security, XSS, filter, sync-clip, and 2x-fallback checks passed")


if __name__ == "__main__":
    smoke()
