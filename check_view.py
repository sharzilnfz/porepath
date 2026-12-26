"""Run after make demo with a Playwright Chromium build available."""

import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def smoke():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM"), args=["--enable-unsafe-swiftshader"]
        )
        for width in [380, 1350]:
            page = browser.new_page(viewport={"width": width, "height": 840})
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.goto(Path("out/site/offline.html").resolve().as_uri())
            expect(page.locator("#dropOverlay")).to_be_hidden()
            expect(page.locator("#glTelemetry")).to_contain_text("tris")
            assert page.evaluate("document.documentElement.scrollWidth") == width
            expect(page.locator("#viewportEmpty")).to_be_hidden()
            page.locator("[data-pore-filter=isolated]").click()
            page.locator("[data-render-mode=points]").click()
            page.locator("[data-axis=x]").click()
            old = page.locator("#sliceSlider").input_value()
            page.locator("#btnSliceNext").click()
            assert page.locator("#sliceSlider").input_value() != old
            assert not errors, errors
            page.close()
        browser.close()
    print("Desktop and mobile WebGL smoke checks passed")


if __name__ == "__main__":
    smoke()
