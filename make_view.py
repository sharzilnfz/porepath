"""Build a static directory and a portable offline HTML for a small volume."""

import argparse
import json
import shutil
from base64 import b64encode
from pathlib import Path


def bundle(result, site):
    src = Path(__file__).parent / "viewer"
    site.mkdir(exist_ok=True, parents=True)
    for path in (src / "index.html", src / "styles.css", *src.rglob("*.js")):
        dest = site / path.relative_to(src)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)
    for name in ("result.json", "volume.bin"):
        shutil.copyfile(result / name, site / name)
    offline = site / "offline.html"
    offline.unlink(missing_ok=True)
    if (result / "volume.bin").stat().st_size > 8 * 1024**2:
        return
    # Data URLs keep the original ES module scopes when opened via file://.
    app = (src / "js/app.js").read_text()
    for module in ("renderer3d", "slice2d", "data"):
        code = (src / f"js/{module}.js").read_text()
        uri = "data:text/javascript;base64," + b64encode(code.encode()).decode()
        app = app.replace(f"'./{module}.js'", json.dumps(uri))
    html = (
        (src / "index.html")
        .read_text()
        .replace(
            '<link rel="stylesheet" href="styles.css" />',
            "<style>" + (src / "styles.css").read_text() + "</style>",
        )
    )
    # Base64 avoids interpreting arbitrary dataset names as HTML.
    embedded = {
        key: b64encode((result / name).read_bytes()).decode()
        for key, name in [("metadata", "result.json"), ("payload", "volume.bin")]
    }
    app = "globalThis.porepathData=" + json.dumps(embedded) + ";\n" + app
    html = html.replace(
        '<script type="module" src="js/app.js"></script>',
        '<script type="module">' + app + "</script>",
    )
    offline.write_text(html)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("result", type=Path)
    args.add_argument("site", type=Path)
    cfg = args.parse_args()
    bundle(cfg.result, cfg.site)
