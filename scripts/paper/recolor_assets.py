"""Recolour the QPI and LDOS images embedded in the hand-drawn schematics from inferno to mako.

    python scripts/paper/recolor_assets.py      # rewrites scripts/paper/assets/*.svg in place

style.QPI_CMAP (mako) is for QPI and LDOS maps and FERMI_CMAP (inferno) for Fermi surfaces.
The schematics were drawn when every image was inferno, and their images are PNGs embedded
in the SVG, so the QPI and LDOS ones are recoloured here; the Fermi surfaces, the noisy
diffusion states and the noise stay inferno. A pixel within 3 levels of an inferno colour
takes that colour's index. The others are blends of two inferno colours (the QPI icon was
resized after colouring) and take the index of their CIE lightness, which rises with the
index in both maps. Images already in mako are left alone, so the script can run twice.
"""

import base64
import io
import re
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from style import QPI_CMAP

ASSETS = Path(__file__).resolve().parent / "assets"
# file: ids of its QPI and LDOS images
IMAGES = {
    "fig1_pipeline.svg": ("image5d9d2de145",     # (a) LDOS
                          "image2d17d3e0bb",     # (b) QPI
                          "image0ec5f289ea-1"),  # (d) the QPI that conditions the model
    "fig2c_unet.svg": ("fig2c-image0ec5f289ea",),  # the QPI input of the U-Net
}
INFERNO = np.rint(matplotlib.colormaps["inferno"](np.linspace(0.0, 1.0, 256))[:, :3] * 255)
MAKO = np.rint(QPI_CMAP(np.linspace(0.0, 1.0, 256))[:, :3] * 255)


def lightness(rgb):
    """CIE L* of 8-bit sRGB colours."""
    c = np.asarray(rgb, dtype=float) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = linear @ np.array([0.2126, 0.7152, 0.0722])
    return np.where(y > (6 / 29) ** 3, 116 * np.cbrt(y) - 16, y * (29 / 3) ** 3)


def distance(rgb, lut):
    """Distance of each pixel to the nearest colour of ``lut`` and that colour's index."""
    d = np.sqrt(((rgb[..., None, :] - lut) ** 2).sum(-1))
    return d.min(-1), d.argmin(-1)


def recolor(rgb):
    near, index = distance(rgb, INFERNO)
    index = index.astype(float)
    blend = near > 3.0
    index[blend] = np.interp(lightness(rgb[blend]), lightness(INFERNO), np.arange(256.0))
    return np.rint(np.stack([np.interp(index, np.arange(256.0), MAKO[:, k]) for k in range(3)], -1))


def main():
    assert np.all(np.diff(lightness(INFERNO)) > 0) and np.all(np.diff(lightness(MAKO)) > 0)
    for name, ids in IMAGES.items():
        path = ASSETS / name
        svg = path.read_text()
        for image_id in ids:
            tag = re.search(r'<image\b[^>]*?\bid="%s"[^>]*>' % re.escape(image_id), svg, re.S)
            data = re.search(r'data:image/png;base64,([A-Za-z0-9+/=\s]+)', tag.group(0))
            png = Image.open(io.BytesIO(base64.b64decode(data.group(1))))
            pixels = np.asarray(png.convert("RGBA")).astype(float)
            if np.median(distance(pixels[..., :3], MAKO)[0]) < np.median(distance(pixels[..., :3], INFERNO)[0]):
                print(f"{name} {image_id}: already mako")
                continue
            pixels[..., :3] = recolor(pixels[..., :3])
            out = io.BytesIO()
            Image.fromarray(pixels.astype(np.uint8), "RGBA").convert(png.mode).save(out, format="PNG")
            encoded = base64.b64encode(out.getvalue()).decode()
            new_tag = tag.group(0).replace(data.group(1), encoded)
            svg = svg.replace(tag.group(0), new_tag)
            print(f"{name} {image_id}: {png.size[0]}x{png.size[1]} recoloured")
        path.write_text(svg)


if __name__ == "__main__":
    main()
