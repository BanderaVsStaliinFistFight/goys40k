"""Construction-menu icons for the Goys40K buildings.

HOI4 draws every building's icon from one sprite, GFX_buildings_strip
(46 x 46 frames; a building picks its frame with icon_frame, counted from 1).
The base game strip has 31 frames.  To add icons, the mod ships an extended
copy of the strip (the base game frames from tools/data/building_icon_strip_vanilla.dds
followed by ours) and overrides interface/countrystateview.gfx (a copy of the
1.19.4 file from tools/data/countrystateview_vanilla.gfx with only that sprite
changed).

The new frames copy the base game look: a dark tile with an orange glyph.
build() also writes each building's icon_frame into common/buildings/goys40k_buildings.txt.
"""

import os
import re
import struct

import numpy as np
from PIL import Image, ImageFilter

TOOLS = os.path.dirname(os.path.abspath(__file__))
VANILLA_STRIP = os.path.join(TOOLS, "data", "building_icon_strip_vanilla.dds")
VANILLA_GFX = os.path.join(TOOLS, "data", "countrystateview_vanilla.gfx")
STRIP_PATH = "gfx/interface/goys40k/buildings/building_icon_strip.dds"
FRAME = 46

# building -> glyph (tools/generate_art.py GLYPHS); frames 32, 33, ... in this order
BUILDING_ICONS = [
    ("astartes_facility", "helmet"),
    ("mechanicus_forge_world", "cog"),
    ("goys40k_cathedral", "cathedral"),
    ("goys40k_gene_seed_vault", "helix"),
    ("goys40k_bastion", "bastion"),
    ("goys40k_void_shield", "void_shield"),
    ("goys40k_imperial_palace", "throne"),
]


def load_dds(path):
    d = open(path, "rb").read()
    h, w = int.from_bytes(d[12:16], "little"), int.from_bytes(d[16:20], "little")
    img = Image.frombytes("RGBA", (w, h), d[128:128 + w * h * 4])
    b, g, r, a = img.split()
    return Image.merge("RGBA", (r, g, b, a))


def save_dds(img, path):
    img = img.convert("RGBA")
    w, h = img.size
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = struct.pack("<4s7I44s8I5I", b"DDS ", 124, 0x100F, h, w, w * 4, 0, 0, b"\x00" * 44,
                         32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000,
                         0x1000, 0, 0, 0, 0)
    r, g, b, a = img.split()
    with open(path, "wb") as f:
        f.write(header)
        f.write(Image.merge("RGBA", (b, g, r, a)).tobytes())


def _orange(a):
    """Mask of the orange glyph pixels of a base game frame."""
    rgb = a[..., :3].astype(np.int16)
    return (rgb[..., 0] - rgb[..., 2] > 60) & (rgb[..., 0] > 120)


def base_tile(vanilla):
    """The empty dark tile: a base game frame with its glyph painted over by its own background."""
    frame = np.asarray(vanilla.crop((6 * FRAME, 0, 7 * FRAME, FRAME))).copy()  # frame 7 (bunker)
    mask = _orange(frame)
    for y in range(FRAME):
        row = frame[y]
        bg = row[~mask[y]]
        inner = row[8:FRAME - 8][~mask[y][8:FRAME - 8]]
        fill = inner.mean(axis=0) if len(inner) else (bg.mean(axis=0) if len(bg) else row[FRAME // 2])
        row[mask[y]] = fill.astype(np.uint8)
    img = Image.fromarray(frame, "RGBA")
    # smooth the patched area a little
    blurred = img.filter(ImageFilter.GaussianBlur(1.2))
    m = Image.fromarray((mask * 255).astype(np.uint8), "L").filter(ImageFilter.MaxFilter(3))
    img.paste(blurred, (0, 0), m)
    return img


def orange_gradient(vanilla):
    """Top and bottom colour of the base game glyphs (averaged over all frames)."""
    a = np.asarray(vanilla).astype(np.float32)
    mask = _orange(a)
    ys = np.nonzero(mask)[0]
    top = a[mask & (np.arange(FRAME)[:, None] < np.percentile(ys, 30))][..., :3].mean(axis=0)
    bottom = a[mask & (np.arange(FRAME)[:, None] > np.percentile(ys, 70))][..., :3].mean(axis=0)
    return top, bottom


def icon(tile, glyph_img, top, bottom, box=32):
    """An orange silhouette of glyph_img on the tile."""
    g = glyph_img.copy()
    g.thumbnail((box, box), Image.Resampling.LANCZOS)
    alpha = np.asarray(g.getchannel("A")).astype(np.float32) / 255
    lum = np.asarray(g.convert("L")).astype(np.float32) / 255
    h, w = alpha.shape
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    col = np.asarray(top, np.float32) * (1 - t) + np.asarray(bottom, np.float32) * t
    shade = np.clip(0.85 + 0.35 * lum, 0, 1.15)[..., None]   # keep the glyph's inner detail as shading
    rgb = np.clip(col * shade, 0, 255)
    out = np.dstack([rgb, alpha[..., None] * 255]).astype(np.uint8)
    glyph = Image.fromarray(out, "RGBA")
    shadow = Image.new("RGBA", glyph.size, (0, 0, 0, 0))
    shadow.putalpha(glyph.getchannel("A").point(lambda v: int(v * 0.8)))
    img = tile.copy()
    x, y = (FRAME - glyph.width) // 2, (FRAME - glyph.height) // 2
    img.alpha_composite(shadow, (x + 1, y + 1))
    img.alpha_composite(glyph, (x, y))
    return img


def build(mod_root, glyph_picture):
    """glyph_picture(glyph) -> RGBA image of the glyph on a transparent background."""
    vanilla = load_dds(VANILLA_STRIP)
    n_vanilla = vanilla.width // FRAME
    tile = base_tile(vanilla)
    top, bottom = orange_gradient(vanilla)
    strip = Image.new("RGBA", ((n_vanilla + len(BUILDING_ICONS)) * FRAME, FRAME), (0, 0, 0, 0))
    strip.paste(vanilla, (0, 0))
    frames = {}
    for n, (building, glyph) in enumerate(BUILDING_ICONS):
        strip.paste(icon(tile, glyph_picture(glyph), top, bottom), ((n_vanilla + n) * FRAME, 0))
        frames[building] = n_vanilla + n + 1
    save_dds(strip, os.path.join(mod_root, STRIP_PATH))

    # interface/countrystateview.gfx: the base game file with the extended strip
    text = open(VANILLA_GFX, encoding="utf-8-sig").read()
    pattern = re.compile(r'(name = "GFX_buildings_strip"\s*textureFile = )"[^"]*"(\s*noOfFrames = )\d+')
    assert pattern.search(text), "GFX_buildings_strip not found in the base game countrystateview.gfx"
    text = pattern.sub(rf'\1"{STRIP_PATH}"\g<2>{strip.width // FRAME}', text)
    text = ("# Goys40K: the base game 1.19.4 interface/countrystateview.gfx with one change: GFX_buildings_strip\n"
            "# uses the mod's extended building icon strip (base game frames + Goys40K buildings).\n"
            "# Generated by tools/building_icons.py (run by tools/generate_art.py).\n" + text)
    with open(os.path.join(mod_root, "interface", "countrystateview.gfx"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

    # icon_frame of each building
    bpath = os.path.join(mod_root, "common", "buildings", "goys40k_buildings.txt")
    btext = open(bpath, encoding="utf-8").read()
    for building, frame in frames.items():
        btext, n = re.subn(rf"(\n\t{building} = \{{.*?\n\t\ticon_frame = )\d+[^\n]*", rf"\g<1>{frame} # Goys40K icon",
                           btext, count=1, flags=re.S)
        assert n == 1, building
    with open(bpath, "w", encoding="utf-8", newline="\n") as f:
        f.write(btext)
    return frames
