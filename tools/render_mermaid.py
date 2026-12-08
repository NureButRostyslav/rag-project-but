"""Рендеринг Mermaid-діаграми (*.mmd) у PNG через headless Chrome.

Використання:
    python tools/render_mermaid.py reports/lab-1/architecture.mmd reports/lab-1/architecture.png
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium",
]

HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<style>body{{margin:20px;background:#fff}}</style></head><body>
<pre class="mermaid">{src}</pre>
<script>mermaid.initialize({{startOnLoad:true, theme:'neutral',
  themeVariables:{{fontFamily:'Arial', fontSize:'15px'}},
  flowchart:{{htmlLabels:true, curve:'basis'}}}});</script>
</body></html>"""


def find_browser() -> str:
    for c in CHROME_CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    raise SystemExit("Chrome/Edge не знайдено")


def render(mmd: Path, png: Path, width: int = 1800, height: int = 2400) -> None:
    src = mmd.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        html = tmp / "diagram.html"
        html.write_text(HTML.format(src=src), encoding="utf-8")
        out = tmp / "shot.png"
        subprocess.run([
            find_browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
            f"--window-size={width},{height}", "--force-device-scale-factor=2",
            "--virtual-time-budget=15000", f"--screenshot={out}", html.as_uri(),
        ], check=True, capture_output=True, timeout=120)
        img = Image.open(out).convert("RGB")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bbox = ImageChops.difference(img, bg).getbbox()
        if bbox:
            pad = 20
            img = img.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0),
                            min(bbox[2] + pad, img.width), min(bbox[3] + pad, img.height)))
        png.parent.mkdir(parents=True, exist_ok=True)
        img.save(png)
        print(f"{png}: {img.width}x{img.height}")


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
