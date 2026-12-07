#!/usr/bin/env python3
"""Build the self-contained deck and optional renders.

    python3 build.py            # dist/HearDeLock.html
    python3 build.py --render   # + dist/png/slide-NN.png (final state of every slide) and dist/HearDeLock.pdf
"""
import base64, pathlib, re, subprocess, sys, os, glob

ROOT = pathlib.Path(__file__).resolve().parent
DIST = ROOT / "dist"
CHROME = os.environ.get("CHROME") or next(iter(sorted(glob.glob(os.path.expanduser(
    "~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome")))), "chromium")


def build() -> pathlib.Path:
    html = (ROOT / "src" / "deck.html").read_text()
    b64 = lambda f: base64.b64encode((ROOT / "assets" / f).read_bytes()).decode()
    html = html.replace("__FONT_INTER__", b64("InterVariable.woff2")).replace("__FONT_MONO__", b64("JetBrainsMono.woff2"))
    for shot in sorted((ROOT / "assets" / "screens").glob("*.jpg")):
        html = html.replace(f"__IMG_{shot.stem.upper()}__", b64(f"screens/{shot.name}"))
    DIST.mkdir(exist_ok=True)
    out = DIST / "HearDeLock.html"
    out.write_text(html)
    return out


def chrome(*args):
    subprocess.run([CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=1", *args], check=True, capture_output=True)


def render(out: pathlib.Path):
    n = len(re.findall(r'<section class="slide"', out.read_text()))
    png = DIST / "png"; png.mkdir(exist_ok=True)
    for i in range(1, n + 1):
        chrome("--window-size=1920,1080", "--virtual-time-budget=4000",
               f"--screenshot={png / f'slide-{i:02d}.png'}", f"file://{out}?static#{i}.max")
    chrome("--virtual-time-budget=6000", "--no-pdf-header-footer", f"--print-to-pdf={DIST / 'HearDeLock.pdf'}",
           f"file://{out}?print")
    print(f"rendered {n} slides")


if __name__ == "__main__":
    o = build(); print(o)
    if "--render" in sys.argv: render(o)
