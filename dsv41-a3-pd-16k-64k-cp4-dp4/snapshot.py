"""Render a black terminal PNG from an actual AISBench log."""

import argparse
import hashlib
from pathlib import Path
import re
import textwrap

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin


def render(log):
    data = log.read_bytes()
    clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", data.decode("utf-8", errors="replace"))
    lines = clean.splitlines()[-80:]
    lines = ["$ bash bench.sh", "", *lines]
    lines = [part for line in lines for part in textwrap.wrap(line, 136) or [""]]
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    width = max(960, int(max(font.getlength(line) for line in lines)) + 48)
    image = Image.new("RGB", (width, 40 + 24 * len(lines)), "#000000")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((24, 20 + index * 24), line, font=font,
                  fill="#87d9a4" if index == 0 else "#e9e9e9")
    info = PngImagePlugin.PngInfo()
    info.add_text("source_log", log.name)
    info.add_text("source_sha256", hashlib.sha256(data).hexdigest())
    png = log.with_name("bench.black.png")
    image.save(png, pnginfo=info)
    return png


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    print(render(parser.parse_args().log))
