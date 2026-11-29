#!/usr/bin/env python3
"""Generate the Goys40K interface art and the files that reference it.

Outputs (paths relative to the mod root):
  gfx/interface/goys40k/**/*.dds                       textures (uncompressed BGRA)
  interface/goys40k_astartes.gfx                       sprite definitions
  interface/equipmentdesigner/tanks/goys40k_astartes_wargear.gui
                                                       equipment designer blueprint

Module and technology names are read from the mod's script files, so every
module gets a designer icon and every tech gets a research icon.  Re-run after
adding modules or techs:

    python3 tools/generate_art.py

Requires Pillow.  All art is drawn procedurally, nothing is copied from the
base game.
"""

import glob
import math
import os
import re
import struct
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import building_icons  # noqa: E402
import cult_art  # noqa: E402
import designer_layout  # noqa: E402
import sp_icons  # noqa: E402
import unit_icons  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "goys40k")  # the mod folder players install
GFX_DIR = "gfx/interface/goys40k"
SS = 4  # supersampling factor for anti-aliasing

FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def font(size):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# --------------------------------------------------------------------------
# DDS writer (uncompressed 32-bit A8R8G8B8, no mipmaps) - the format HOI4
# interface textures commonly use.
# --------------------------------------------------------------------------

def save_dds(img, rel_path):
    img = img.convert("RGBA")
    w, h = img.size
    path = os.path.join(ROOT, rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000  # CAPS|HEIGHT|WIDTH|PITCH|PIXELFORMAT
    header = struct.pack(
        "<4s7I44s8I5I",
        b"DDS ", 124, flags, h, w, w * 4, 0, 0, b"\x00" * 44,
        32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000,
        0x1000, 0, 0, 0, 0,
    )
    assert len(header) == 128
    r, g, b, a = img.split()
    data = Image.merge("RGBA", (b, g, r, a)).tobytes()
    with open(path, "wb") as f:
        f.write(header)
        f.write(data)
    return rel_path.replace(os.sep, "/")


# --------------------------------------------------------------------------
# Drawing helpers.  Glyphs are drawn in a 100 x 60 design space and mapped
# into any target box.
# --------------------------------------------------------------------------

NOFILL = "nofill"  # pass as fill= to draw an outline only


def _fill(value, default):
    if value is None:
        return default
    if isinstance(value, str) and value == NOFILL:
        return None
    return value


class Pen:
    """Maps design-space coordinates to pixels on a supersampled canvas."""

    def __init__(self, draw, box, line, fill, width=2.0, accent=None, glow=None):
        x0, y0, x1, y1 = box
        sx = (x1 - x0) / 100.0
        sy = (y1 - y0) / 60.0
        self.s = min(sx, sy)
        self.ox = x0 + ((x1 - x0) - 100 * self.s) / 2
        self.oy = y0 + ((y1 - y0) - 60 * self.s) / 2
        self.d = draw
        self.line = line
        self.fill = fill
        self.w = max(1, int(round(width * self.s / 1.0)))
        self.accent = accent or line
        self.glow = glow or (120, 200, 255, 255)

    def p(self, x, y):
        return (self.ox + x * self.s, self.oy + y * self.s)

    def pts(self, seq):
        return [self.p(x, y) for x, y in seq]

    def poly(self, seq, fill=None, line=None):
        pts = self.pts(seq)
        f = _fill(fill, self.fill)
        if f is not None:
            self.d.polygon(pts, fill=f, outline=None)
        self.d.line(pts + [pts[0]], fill=line or self.line, width=self.w, joint="curve")

    def rect(self, x0, y0, x1, y1, fill=None, line=None, r=0):
        a, b = self.p(x0, y0), self.p(x1, y1)
        if r:
            self.d.rounded_rectangle([a, b], radius=r * self.s, fill=_fill(fill, self.fill),
                                     outline=line or self.line, width=self.w)
        else:
            self.d.rectangle([a, b], fill=_fill(fill, self.fill),
                             outline=line or self.line, width=self.w)

    def ellipse(self, x0, y0, x1, y1, fill=None, line=None):
        self.d.ellipse([self.p(x0, y0), self.p(x1, y1)], fill=_fill(fill, self.fill),
                       outline=line or self.line, width=self.w)

    def ln(self, seq, line=None, width=None):
        w = self.w if width is None else max(1, int(round(width * self.s)))
        self.d.line(self.pts(seq), fill=line or self.line, width=w, joint="curve")

    def arc(self, x0, y0, x1, y1, start, end, line=None, width=None):
        w = self.w if width is None else max(1, int(round(width * self.s)))
        self.d.arc([self.p(x0, y0), self.p(x1, y1)], start, end,
                   fill=line or self.line, width=w)


# ---- weapons --------------------------------------------------------------

def g_bolter(p):
    p.poly([(4, 26), (22, 22), (24, 35), (6, 40)])
    p.rect(22, 20, 64, 34)
    p.rect(30, 15, 58, 20)
    p.rect(64, 24, 90, 30)
    p.rect(88, 22, 96, 32)
    p.poly([(44, 34), (54, 34), (52, 48), (42, 51)])
    p.poly([(30, 34), (38, 34), (34, 46), (27, 45)])


def g_storm_bolter(p):
    p.poly([(10, 24), (24, 22), (24, 40), (12, 44)])
    p.rect(24, 18, 62, 38)
    p.rect(62, 20, 92, 26)
    p.rect(62, 30, 92, 36)
    p.rect(40, 10, 52, 18)
    p.poly([(30, 38), (38, 38), (35, 50), (28, 49)])


def g_bolt_rifle(p):
    p.poly([(2, 25), (20, 22), (22, 36), (4, 42)])
    p.rect(20, 20, 66, 34)
    p.rect(26, 14, 62, 20)
    p.rect(66, 24, 96, 30)
    p.rect(46, 34, 58, 47)
    p.poly([(28, 34), (36, 34), (33, 46), (26, 45)])


def g_sniper(p):
    p.poly([(2, 28), (20, 25), (22, 35), (4, 40)])
    p.rect(20, 25, 58, 33)
    p.rect(58, 27, 98, 31)
    p.rect(30, 15, 56, 22, r=3)
    p.ln([(36, 22), (36, 25)])
    p.ln([(50, 22), (50, 25)])
    p.poly([(30, 33), (37, 33), (34, 44), (28, 43)])


def g_flamer(p):
    p.rect(20, 22, 62, 32)
    p.poly([(62, 24), (78, 20), (78, 36), (62, 31)])
    p.ellipse(24, 31, 52, 46)
    p.poly([(28, 32), (35, 32), (32, 44), (26, 43)])
    p.poly([(78, 26), (99, 14), (91, 27), (100, 30), (91, 33), (98, 44), (78, 31)],
           fill=(255, 140, 30, 230), line=(255, 200, 80, 255))


def g_melta(p):
    p.rect(16, 20, 60, 36)
    p.rect(60, 16, 82, 40)
    for x in (65, 70, 75):
        p.ln([(x, 16), (x, 40)])
    p.ellipse(80, 20, 92, 36, fill=(255, 120, 20, 230), line=(255, 200, 80, 255))
    p.poly([(26, 36), (34, 36), (31, 50), (24, 49)])


def g_plasma(p):
    p.rect(14, 22, 54, 34)
    p.rect(54, 16, 84, 40, r=3)
    p.rect(58, 21, 80, 35, fill=(90, 190, 255, 220), line=(190, 235, 255, 255))
    for x in (63, 69, 75):
        p.ln([(x, 16), (x, 40)])
    p.rect(84, 24, 95, 32)
    p.poly([(24, 34), (32, 34), (29, 48), (22, 47)])


def g_heavy_bolter(p):
    p.rect(12, 18, 70, 38)
    p.rect(70, 23, 96, 33)
    p.rect(92, 21, 98, 35)
    p.rect(22, 38, 44, 54)
    p.arc(36, 30, 66, 58, 200, 340)
    p.rect(26, 10, 36, 18)
    p.rect(50, 10, 60, 18)


def g_missile(p):
    p.rect(8, 20, 86, 34)
    p.poly([(86, 20), (99, 27), (86, 34)], fill=(255, 120, 60, 230))
    p.rect(38, 11, 52, 20)
    p.poly([(36, 34), (44, 34), (41, 48), (34, 47)])
    p.ln([(16, 20), (16, 34)])


def g_lascannon(p):
    p.rect(8, 21, 50, 37)
    p.rect(50, 25, 92, 32)
    p.ellipse(88, 23, 98, 34, fill=(255, 60, 60, 230), line=(255, 160, 160, 255))
    p.rect(18, 37, 36, 48)
    p.rect(22, 13, 38, 21)


def g_assault_cannon(p):
    p.rect(12, 16, 54, 40)
    for y in (18, 25, 32):
        p.rect(54, y, 90, y + 5)
    p.rect(88, 15, 96, 41)
    p.rect(20, 40, 38, 52)


def g_chainsword(p):
    p.rect(4, 26, 22, 34)
    p.rect(22, 18, 27, 42)
    p.poly([(27, 23), (86, 23), (95, 29), (86, 37), (27, 37)])
    for x in range(30, 86, 6):
        p.poly([(x, 23), (x + 3, 17), (x + 6, 23)], fill=p.line)


def g_power_sword(p):
    p.rect(4, 26, 22, 34)
    p.rect(22, 17, 27, 43)
    p.poly([(27, 24), (82, 24), (98, 30), (82, 36), (27, 36)],
           fill=(110, 190, 255, 160))
    p.ln([(30, 30), (90, 30)], line=(210, 245, 255, 255))
    p.ln([(40, 20), (46, 24), (52, 19)], line=p.glow, width=1.2)
    p.ln([(62, 40), (68, 36), (74, 41)], line=p.glow, width=1.2)


def g_power_fist(p):
    p.rect(8, 22, 34, 40)
    p.rect(34, 12, 72, 48, r=7)
    for y in (21, 30, 39):
        p.ln([(58, y), (72, y)])
    p.rect(44, 6, 54, 12)
    p.ln([(76, 14), (84, 20), (79, 24), (92, 32)], line=p.glow, width=1.5)
    p.ln([(78, 46), (86, 40), (92, 48)], line=p.glow, width=1.5)


def g_thunder_hammer(p):
    p.rect(4, 27, 66, 33)
    p.rect(60, 8, 88, 52, r=4)
    p.ln([(60, 30), (88, 30)])
    p.ln([(90, 12), (97, 18), (92, 22), (99, 30)], line=p.glow, width=1.5)
    p.ln([(55, 6), (50, 12), (56, 14), (50, 22)], line=p.glow, width=1.5)


def g_claws(p):
    p.rect(8, 20, 40, 42, r=4)
    p.poly([(40, 22), (94, 10), (96, 13), (42, 28)])
    p.poly([(40, 29), (98, 29), (98, 33), (40, 34)])
    p.poly([(40, 36), (96, 47), (94, 50), (40, 41)])
    p.ln([(60, 22), (66, 26), (72, 21)], line=p.glow, width=1.2)


def g_knife(p):
    p.rect(14, 26, 38, 34, r=2)
    p.rect(38, 20, 42, 40)
    p.poly([(42, 24), (78, 24), (90, 30), (42, 36)])


def g_pistol(p, muzzle=None, coil=False, tank=False):
    p.rect(28, 18, 66, 30)
    p.rect(66, 21, 80, 27)
    p.poly([(34, 30), (44, 30), (40, 47), (30, 45)])
    if coil:
        p.rect(56, 15, 70, 33, fill=(90, 190, 255, 220), line=(190, 235, 255, 255))
    if tank:
        p.ellipse(44, 28, 60, 40)
    if muzzle:
        p.poly([(80, 21), (92, 15), (88, 24), (96, 24), (80, 27)], fill=muzzle)


# ---- armour ---------------------------------------------------------------

def g_helmet(p, lens=(255, 50, 40, 255), heavy=False):
    if heavy:
        p.rect(24, 34, 76, 58, r=6)
    p.ellipse(32, 4, 68, 46)
    p.poly([(36, 30), (64, 30), (60, 50), (40, 50)])
    p.ellipse(37, 18, 47, 26, fill=lens)
    p.ellipse(53, 18, 63, 26, fill=lens)
    p.rect(45, 34, 55, 48)
    for x in (47.5, 50, 52.5):
        p.ln([(x, 36), (x, 46)], width=0.8)


def g_crux(p):
    p.poly([(40, 4), (60, 4), (55, 22), (74, 16), (74, 44), (55, 38), (60, 56),
            (40, 56), (45, 38), (26, 44), (26, 16), (45, 22)])
    p.ellipse(43, 23, 57, 37, fill=(235, 230, 210, 255))
    p.ellipse(46, 27, 49, 30, fill=(20, 20, 20, 255), line=(20, 20, 20, 255))
    p.ellipse(51, 27, 54, 30, fill=(20, 20, 20, 255), line=(20, 20, 20, 255))


def g_scout(p):
    p.poly([(26, 56), (34, 18), (50, 4), (66, 18), (74, 56)])
    p.ellipse(40, 16, 60, 40, fill=(30, 30, 30, 230))
    p.ln([(44, 26), (48, 26)], line=(255, 255, 255, 200))
    p.ln([(52, 26), (56, 26)], line=(255, 255, 255, 200))


# ---- backpacks ------------------------------------------------------------

def g_power_pack(p):
    p.rect(32, 12, 68, 54, r=5)
    p.rect(35, 2, 45, 14)
    p.rect(55, 2, 65, 14)
    p.ln([(38, 30), (62, 30)])
    p.ln([(38, 40), (62, 40)])


def g_jump_pack(p):
    p.poly([(40, 22), (6, 8), (14, 26), (4, 34), (40, 40)])
    p.poly([(60, 22), (94, 8), (86, 26), (96, 34), (60, 40)])
    p.rect(38, 10, 62, 46, r=4)
    p.rect(40, 46, 48, 52)
    p.rect(52, 46, 60, 52)
    flame = (255, 150, 40, 230)
    p.poly([(40, 52), (44, 60), (48, 52)], fill=flame, line=(255, 210, 90, 255))
    p.poly([(52, 52), (56, 60), (60, 52)], fill=flame, line=(255, 210, 90, 255))


# ---- wargear --------------------------------------------------------------

def g_frag(p):
    p.ellipse(34, 14, 66, 54)
    p.ln([(34, 34), (66, 34)])
    p.ln([(50, 14), (50, 54)])
    p.rect(44, 6, 56, 15)
    p.ellipse(56, 2, 66, 12, fill=NOFILL)


def g_krak(p):
    p.rect(38, 10, 62, 54, r=5)
    p.rect(38, 26, 62, 34, fill=(255, 190, 60, 220))
    p.rect(44, 4, 56, 11)


def g_auspex(p):
    p.rect(28, 10, 72, 52, r=4)
    p.rect(34, 16, 66, 38, fill=(40, 120, 60, 230), line=(140, 255, 160, 255))
    p.arc(40, 22, 60, 46, 200, 340, line=(160, 255, 170, 255), width=1)
    p.arc(44, 28, 56, 40, 200, 340, line=(160, 255, 170, 255), width=1)
    p.ellipse(46, 42, 54, 49)


def g_vox(p):
    p.rect(30, 22, 64, 54, r=3)
    p.ln([(56, 22), (74, 2)])
    p.ellipse(36, 30, 50, 44)
    p.rect(52, 30, 60, 46)


def g_seals(p):
    p.poly([(40, 30), (46, 30), (44, 58), (38, 56)], fill=(235, 225, 190, 240))
    p.poly([(52, 30), (58, 30), (60, 57), (54, 58)], fill=(235, 225, 190, 240))
    p.ellipse(32, 6, 66, 38, fill=(190, 30, 30, 245), line=(255, 120, 110, 255))
    p.ellipse(41, 15, 57, 29, fill=(150, 20, 20, 255), line=(255, 120, 110, 255))


def g_helix(p, cross=False):
    a, b = [], []
    for i in range(0, 41):
        t = i / 40.0
        y = 4 + 52 * t
        a.append((50 + 16 * math.sin(t * math.pi * 3), y))
        b.append((50 - 16 * math.sin(t * math.pi * 3), y))
    for i in range(2, 40, 4):
        p.ln([a[i], b[i]], width=1)
    p.ln(a, width=2.5)
    p.ln(b, line=(220, 60, 60, 255), width=2.5)
    if cross:
        p.rect(66, 32, 90, 40, fill=(220, 40, 40, 255), line=(255, 150, 150, 255))
        p.rect(74, 24, 82, 48, fill=(220, 40, 40, 255), line=(255, 150, 150, 255))


def g_servo(p):
    p.ellipse(10, 38, 30, 58)
    p.ellipse(16, 44, 24, 52, fill=NOFILL)
    p.ln([(20, 48), (42, 26), (70, 20)], width=5)
    p.ellipse(37, 21, 47, 31)
    p.poly([(70, 14), (92, 6), (86, 16), (72, 22)])
    p.poly([(70, 20), (92, 32), (82, 34), (70, 26)])


def g_homer(p):
    p.rect(42, 34, 58, 56, r=2)
    p.ln([(50, 34), (50, 22)])
    for r in (8, 14, 20):
        p.arc(50 - r, 22 - r, 50 + r, 22 + r, 210, 330, width=1.5)
    p.ellipse(47, 19, 53, 25, fill=(120, 220, 255, 255))


def g_shield(p):
    p.poly([(30, 12), (50, 4), (70, 12), (70, 46), (50, 58), (30, 46)])
    p.poly([(36, 15), (50, 9), (64, 15), (64, 44), (50, 53), (36, 44)], fill=NOFILL)
    p.ln([(54, 14), (44, 30), (55, 30), (45, 48)], line=p.glow, width=2)


def g_shell(p, tip):
    for dy in (-10, 10):
        y = 30 + dy
        p.rect(16, y - 5, 66, y + 5)
        p.poly([(66, y - 5), (80, y - 3), (88, y), (80, y + 3), (66, y + 5)], fill=tip)
        p.rect(12, y - 6, 16, y + 6)


def g_codex(p):
    p.rect(28, 6, 72, 56, r=2)
    p.rect(28, 6, 34, 56, fill=p.line)
    p.poly([(50, 18), (40, 24), (46, 26), (50, 40), (54, 26), (60, 24)],
           fill=(240, 200, 80, 255), line=(255, 230, 140, 255))
    p.rect(66, 26, 74, 36, fill=(240, 200, 80, 255))


def g_drop_pod(p):
    p.poly([(50, 2), (64, 16), (36, 16)])
    p.poly([(36, 16), (64, 16), (72, 46), (28, 46)])
    p.poly([(28, 46), (20, 54), (34, 50)])
    p.poly([(72, 46), (80, 54), (66, 50)])
    p.ln([(50, 16), (50, 46)])
    flame = (255, 150, 40, 230)
    p.poly([(40, 46), (50, 59), (60, 46)], fill=flame, line=(255, 210, 90, 255))


def g_dreadnought(p):
    p.rect(30, 6, 70, 30, r=4)                       # sarcophagus / hull
    p.rect(42, 10, 58, 20, fill=(60, 60, 66, 255))   # sarcophagus plate
    p.rect(14, 12, 30, 26, r=3)                      # left shoulder
    p.rect(70, 12, 86, 26, r=3)                      # right shoulder
    p.rect(4, 26, 22, 36)                            # left arm weapon
    p.rect(2, 28, 8, 34)
    p.rect(78, 26, 94, 40, r=3)                      # right fist
    p.poly([(36, 30), (64, 30), (60, 40), (40, 40)])  # pelvis
    p.rect(34, 40, 44, 56)                           # legs
    p.rect(56, 40, 66, 56)
    p.rect(30, 54, 46, 59)
    p.rect(54, 54, 70, 59)


def g_rhino(p):
    p.poly([(8, 40), (14, 22), (30, 18), (82, 18), (90, 26), (92, 40)])
    p.rect(30, 12, 48, 18)                            # cupola
    p.rect(40, 8, 52, 12, fill=(60, 60, 66, 255))     # storm bolter
    p.rect(6, 40, 94, 52, r=5)                        # tracks
    for x in (16, 32, 48, 64, 80):
        p.ellipse(x - 5, 41, x + 5, 51)


def g_land_raider(p):
    p.poly([(4, 46), (12, 16), (88, 16), (96, 46)])   # rhomboid hull
    p.rect(34, 8, 66, 18)                             # top hull
    p.rect(20, 24, 34, 36, fill=(60, 60, 66, 255))    # sponson
    p.rect(8, 28, 20, 32)                             # lascannon barrels
    p.rect(66, 24, 80, 36, fill=(60, 60, 66, 255))
    p.rect(80, 28, 92, 32)
    p.rect(8, 44, 92, 54, r=4)                        # tracks


def g_bike(p):
    p.ellipse(6, 30, 30, 54)                          # rear wheel
    p.ellipse(70, 30, 94, 54)                         # front wheel
    p.poly([(18, 34), (40, 22), (70, 22), (84, 36), (60, 40), (30, 42)])
    p.rect(44, 14, 58, 22)                            # seat / pilot
    p.rect(72, 18, 90, 24, fill=(60, 60, 66, 255))    # twin boltguns
    p.ellipse(13, 37, 23, 47, fill=(60, 60, 66, 255))
    p.ellipse(77, 37, 87, 47, fill=(60, 60, 66, 255))


def g_aquila(p, fill=None):
    fill = fill or p.fill
    p.poly([(47, 26), (4, 6), (12, 16), (2, 20), (12, 26), (4, 32), (16, 36), (6, 42),
            (24, 42), (47, 40)], fill=fill)
    p.poly([(53, 26), (96, 6), (88, 16), (98, 20), (88, 26), (96, 32), (84, 36), (94, 42),
            (76, 42), (53, 40)], fill=fill)
    p.poly([(44, 22), (50, 16), (56, 22), (54, 46), (50, 54), (46, 46)], fill=fill)
    p.ellipse(36, 12, 46, 22, fill=fill)
    p.ellipse(54, 12, 64, 22, fill=fill)
    p.poly([(36, 16), (31, 19), (37, 20)], fill=fill)
    p.poly([(64, 16), (69, 19), (63, 20)], fill=fill)



# ---- Imperial Cult ----------------------------------------------------------

PARCHMENT = (236, 220, 176, 255)
CRIMSON_G = (150, 24, 28, 255)
IVORY = (240, 232, 210, 255)


def g_book(p):
    p.poly([(50, 12), (14, 6), (6, 46), (48, 52)], fill=PARCHMENT)
    p.poly([(50, 12), (86, 6), (94, 46), (52, 52)], fill=PARCHMENT)
    p.ln([(50, 12), (50, 52)])
    for i in range(5):
        y = 14 + i * 6.5
        p.ln([(16 - i * 1.2, y - 2), (45, y + 3)], width=0.9)
        p.ln([(55, y + 3), (84 + i * 1.2, y - 2)], width=0.9)
    p.poly([(47, 52), (53, 52), (55, 60), (50, 56), (45, 60)], fill=CRIMSON_G)


def g_preacher(p):
    p.ln([(24, 4), (24, 60)], width=2.4)                       # staff
    p.poly([(24, 2), (16, 8), (24, 12), (32, 8)])              # staff head
    p.poly([(50, 16), (32, 60), (68, 60)])                     # robe
    p.poly([(43, 16), (50, 6), (57, 16), (54, 24), (46, 24)])  # hood
    p.ln([(56, 26), (72, 12)], width=2.4)                      # raised arm
    p.rect(66, 2, 84, 12, fill=PARCHMENT)                      # book
    p.ln([(75, 2), (75, 12)], width=0.8)
    p.ln([(44, 28), (28, 36)], width=2.4)


def g_fleur(p):
    p.poly([(50, 1), (58, 13), (56, 30), (50, 38), (44, 30), (42, 13)])
    p.poly([(44, 31), (30, 30), (21, 21), (23, 11), (31, 14), (36, 24), (44, 27)])
    p.poly([(56, 31), (70, 30), (79, 21), (77, 11), (69, 14), (64, 24), (56, 27)])
    p.rect(34, 33, 66, 40, fill=CRIMSON_G)
    p.poly([(45, 40), (50, 58), (55, 40)])
    p.poly([(41, 40), (30, 52), (36, 55), (46, 42)])
    p.poly([(59, 40), (70, 52), (64, 55), (54, 42)])


def g_throne(p):
    p.poly([(30, 46), (30, 12), (36, 3), (42, 10), (50, 0), (58, 10), (64, 3), (70, 12), (70, 46)])
    p.ellipse(41, 12, 59, 30, fill=(255, 236, 170, 255))
    p.rect(22, 32, 78, 42)
    p.rect(16, 46, 84, 52)
    p.rect(10, 52, 90, 58)


def g_banner(p):
    p.ln([(20, 1), (20, 60)], width=2.6)
    p.ln([(14, 5), (82, 5)], width=2.2)
    p.ellipse(16, 0, 24, 6)
    p.poly([(24, 7), (78, 7), (78, 42), (51, 54), (24, 42)], fill=CRIMSON_G)
    p.ellipse(40, 14, 62, 36)
    p.poly([(51, 18), (55, 25), (51, 32), (47, 25)], fill=(255, 236, 170, 255))


def g_laurel(p):
    import math as _m
    for side in (-1, 1):
        for i in range(8):
            a = _m.radians(250 - i * 21) if side < 0 else _m.radians(-70 + i * 21)
            cx, cy = 50 + 28 * _m.cos(a), 32 - 25 * _m.sin(a)
            t = a + (_m.pi / 2 if side < 0 else -_m.pi / 2)
            dx, dy = 7 * _m.cos(t), -7 * _m.sin(t)
            nx, ny = -dy * 0.45, dx * 0.45
            p.poly([(cx - dx, cy - dy), (cx + nx, cy + ny), (cx + dx, cy + dy), (cx - nx, cy - ny)])
    p.ln([(42, 58), (50, 52), (58, 58)], width=1.6)
    p.poly([(50, 18), (56, 30), (50, 42), (44, 30)], fill=(255, 236, 170, 255))


def g_scroll(p):
    p.rect(22, 12, 66, 52, fill=PARCHMENT)
    p.rect(18, 6, 70, 13, r=3)
    p.rect(18, 51, 70, 58, r=3)
    for i in range(5):
        p.ln([(28, 19 + i * 6.5), (60, 19 + i * 6.5)], width=0.9)
    p.poly([(92, 2), (62, 46), (60, 50), (64, 47), (96, 6)], fill=IVORY)


def g_inquisition(p):
    p.rect(40, 2, 60, 58)
    p.rect(28, 2, 72, 11)
    p.rect(28, 49, 72, 58)
    p.ellipse(37, 17, 63, 39, fill=IVORY)
    p.ellipse(42, 23, 48, 29, fill=(20, 16, 14, 255))
    p.ellipse(52, 23, 58, 29, fill=(20, 16, 14, 255))
    p.rect(44, 36, 56, 45, fill=IVORY)
    p.ln([(48, 37), (48, 45)], width=0.8)
    p.ln([(52, 37), (52, 45)], width=0.8)


def g_globe(p):
    p.ellipse(22, 2, 78, 58, fill=(60, 90, 150, 255))
    p.ellipse(36, 2, 64, 58, fill=NOFILL)
    p.ln([(50, 2), (50, 58)])
    for y in (16, 30, 44):
        p.ln([(24 + abs(30 - y) * 0.35, y), (76 - abs(30 - y) * 0.35, y)], width=1.2)
    p.poly([(34, 22), (44, 18), (48, 26), (40, 34), (32, 30)], fill=(120, 170, 90, 255))
    p.poly([(56, 34), (68, 30), (70, 42), (60, 48)], fill=(120, 170, 90, 255))


def g_cathedral(p):
    p.rect(30, 26, 70, 58)
    p.poly([(30, 26), (50, 12), (70, 26)])
    p.rect(12, 18, 26, 58)
    p.poly([(12, 18), (19, 1), (26, 18)])
    p.rect(74, 18, 88, 58)
    p.poly([(74, 18), (81, 1), (88, 18)])
    p.ellipse(43, 28, 57, 42, fill=(255, 214, 110, 255))
    p.rect(45, 46, 55, 58, fill=(30, 20, 16, 255))
    for x in (16, 78):
        p.rect(x, 28, x + 6, 38, fill=(255, 214, 110, 255))


def g_flame(p):
    p.poly([(50, 0), (61, 16), (70, 10), (76, 32), (68, 56), (32, 56), (24, 34), (31, 14), (40, 22)],
           fill=(236, 110, 30, 255))
    p.poly([(50, 18), (59, 32), (57, 52), (43, 52), (41, 34)], fill=(255, 222, 100, 255))


def g_coins(p):
    for i, y in enumerate((44, 36, 28, 20)):
        p.rect(20, y, 58, y + 8)
        p.ellipse(20, y - 4, 58, y + 4)
    p.ellipse(56, 26, 90, 58)
    p.poly([(73, 32), (79, 42), (73, 52), (67, 42)], fill=(255, 236, 170, 255))


def g_mitre(p):
    p.poly([(32, 58), (32, 26), (50, 2), (68, 26), (68, 58)])
    p.ln([(50, 6), (50, 58)], line=CRIMSON_G, width=3)
    p.ln([(32, 42), (68, 42)], line=CRIMSON_G, width=3)
    p.ln([(50, 12), (50, 24)], line=(255, 236, 170, 255), width=1.6)
    p.ln([(45, 17), (55, 17)], line=(255, 236, 170, 255), width=1.6)



# ---- Adeptus Mechanicus and Chapters ----------------------------------------

DARK_G = (24, 20, 18, 255)


def g_knight(p):
    p.ellipse(25, 15, 41, 29)
    p.ellipse(59, 15, 75, 29)
    p.poly([(36, 20), (64, 20), (60, 37), (40, 37)])
    p.poly([(39, 6), (61, 6), (66, 20), (34, 20)])
    p.rect(44, 11, 56, 16, fill=DARK_G)
    p.poly([(42, 37), (49, 37), (47, 48), (43, 59), (35, 59), (40, 48)])
    p.poly([(51, 37), (58, 37), (60, 48), (65, 59), (57, 59), (53, 48)])
    p.rect(14, 23, 29, 32)
    p.rect(2, 25, 16, 30, fill=(60, 60, 66, 255))
    p.rect(71, 23, 81, 32)
    p.poly([(80, 21), (96, 8), (99, 13), (84, 28)], fill=(200, 200, 210, 255))


def g_titan(p):
    p.rect(29, 3, 37, 12, fill=(60, 60, 66, 255))
    p.rect(63, 3, 71, 12, fill=(60, 60, 66, 255))
    p.rect(30, 11, 70, 30)
    p.poly([(41, 7), (59, 7), (62, 17), (38, 17)])
    p.rect(45, 11, 55, 15, fill=DARK_G)
    p.rect(12, 14, 29, 25)
    p.rect(5, 24, 17, 45, fill=(60, 60, 66, 255))
    p.rect(71, 14, 88, 25)
    p.rect(83, 24, 95, 45, fill=(60, 60, 66, 255))
    p.rect(38, 30, 62, 36)
    p.poly([(38, 36), (47, 36), (45, 59), (31, 59)])
    p.poly([(53, 36), (62, 36), (69, 59), (55, 59)])


def g_cog(p):
    import math as _m
    cx, cy = 50, 30
    for k in range(12):
        a = _m.radians(k * 30)
        pts = []
        for da, r in ((-0.13, 21), (-0.09, 28), (0.09, 28), (0.13, 21)):
            pts.append((cx + r * _m.cos(a + da * 2.2), cy + r * _m.sin(a + da * 2.2)))
        p.poly(pts)
    p.ellipse(cx - 23, cy - 23, cx + 23, cy + 23)
    p.ellipse(cx - 15, cy - 15, cx + 15, cy + 15, fill=DARK_G)
    p.ellipse(cx - 9, cy - 11, cx + 9, cy + 5, fill=IVORY)
    p.rect(cx - 5, cy + 3, cx + 5, cy + 9, fill=IVORY)
    p.ellipse(cx - 6, cy - 6, cx - 1, cy - 1, fill=DARK_G)
    p.ellipse(cx + 1, cy - 6, cx + 6, cy - 1, fill=DARK_G)


def g_skull(p):
    p.ellipse(30, 2, 70, 40, fill=IVORY)
    p.poly([(36, 30), (64, 30), (60, 50), (40, 50)], fill=IVORY)
    p.ellipse(36, 16, 48, 30, fill=DARK_G)
    p.ellipse(52, 16, 64, 30, fill=DARK_G)
    p.poly([(50, 31), (46, 38), (54, 38)], fill=DARK_G)
    for x in (43, 47, 51, 55):
        p.ln([(x, 42), (x, 50)], width=0.8)


def g_ultramarines(p):
    p.arc(30, 12, 70, 54, 0, 180, width=9)
    p.ln([(34.5, 8), (34.5, 33)], width=9)
    p.ln([(65.5, 8), (65.5, 33)], width=9)
    p.rect(20, 4, 42, 10)
    p.rect(58, 4, 80, 10)


def g_blood_angels(p):
    for side in (-1, 1):
        pts = [(50 + side * 6, 26), (50 + side * 46, 8), (50 + side * 40, 16), (50 + side * 48, 18),
               (50 + side * 38, 24), (50 + side * 44, 28), (50 + side * 30, 32), (50 + side * 10, 34)]
        p.poly(pts)
    p.poly([(50, 4), (60, 34), (40, 34)], fill=CRIMSON_G)
    p.ellipse(39, 26, 61, 50, fill=CRIMSON_G)


def g_space_wolves(p):
    p.poly([(28, 4), (40, 20), (60, 20), (72, 4), (76, 28), (66, 42), (56, 58), (44, 58), (34, 42), (24, 28)])
    p.poly([(42, 28), (47, 32), (41, 33)], fill=DARK_G)
    p.poly([(58, 28), (53, 32), (59, 33)], fill=DARK_G)
    p.poly([(46, 50), (54, 50), (50, 56)], fill=DARK_G)


def g_dark_angels(p):
    for side in (-1, 1):
        p.poly([(50 + side * 4, 20), (50 + side * 44, 4), (50 + side * 38, 12), (50 + side * 46, 14),
                (50 + side * 34, 22), (50 + side * 8, 28)])
    p.poly([(46, 8), (54, 8), (54, 48), (50, 59), (46, 48)], fill=(220, 220, 228, 255))
    p.rect(36, 24, 64, 29)
    p.ellipse(46, 2, 54, 10)


def g_white_scars(p):
    p.poly([(60, 1), (30, 33), (47, 33), (36, 59), (71, 23), (54, 23), (68, 1)])


def g_raven_guard(p):
    for side in (-1, 1):
        p.poly([(50 + side * 6, 18), (50 + side * 46, 10), (50 + side * 40, 22), (50 + side * 44, 26),
                (50 + side * 30, 32), (50 + side * 34, 38), (50 + side * 14, 38)])
    p.ellipse(42, 14, 58, 46)
    p.ellipse(44, 4, 56, 16)
    p.poly([(50, 8), (40, 12), (50, 14)])
    p.poly([(44, 44), (50, 58), (56, 44)])


def g_bastion(p):
    p.poly([(14, 58), (14, 22), (22, 22), (22, 13), (30, 13), (30, 22), (38, 22), (38, 13), (46, 13),
            (46, 22), (54, 22), (54, 13), (62, 13), (62, 22), (70, 22), (70, 13), (78, 13), (78, 22),
            (86, 22), (86, 58)])
    p.rect(42, 40, 58, 58, fill=DARK_G)
    p.poly([(50, 26), (56, 32), (50, 38), (44, 32)], fill=(255, 236, 170, 255))


def g_void_shield(p):
    p.arc(4, 8, 96, 108, 180, 360, width=3.5)
    p.arc(16, 20, 84, 96, 180, 360, width=2)
    p.poly([(36, 58), (64, 58), (58, 46), (42, 46)])
    p.rect(44, 30, 56, 46)
    p.ellipse(42, 20, 58, 34, fill=(170, 220, 255, 255))


MECH_GLYPHS = {
    "knight": g_knight, "titan": g_titan, "cog": g_cog, "skull": g_skull,
    "ultramarines": g_ultramarines, "blood_angels": g_blood_angels, "space_wolves": g_space_wolves,
    "dark_angels": g_dark_angels, "imperial_fists": g_power_fist, "white_scars": g_white_scars,
    "raven_guard": g_raven_guard, "bastion": g_bastion, "void_shield": g_void_shield,
}

CULT_GLYPHS = {
    "book": g_book, "preacher": g_preacher, "fleur": g_fleur, "throne": g_throne,
    "banner": g_banner, "laurel": g_laurel, "scroll": g_scroll, "inquisition": g_inquisition,
    "globe": g_globe, "cathedral": g_cathedral, "flame": g_flame, "coins": g_coins, "mitre": g_mitre,
    **MECH_GLYPHS,
}

GLYPHS = {
    "bolter": g_bolter,
    "storm_bolter": g_storm_bolter,
    "bolt_rifle": g_bolt_rifle,
    "sniper": g_sniper,
    "flamer": g_flamer,
    "melta": g_melta,
    "plasma": g_plasma,
    "heavy_bolter": g_heavy_bolter,
    "missile": g_missile,
    "lascannon": g_lascannon,
    "assault_cannon": g_assault_cannon,
    "multi_melta": lambda p: (g_melta(p), p.rect(20, 40, 40, 52)),
    "knife": g_knife,
    "chainsword": g_chainsword,
    "power_sword": g_power_sword,
    "power_fist": g_power_fist,
    "thunder_hammer": g_thunder_hammer,
    "claws": g_claws,
    "bolt_pistol": lambda p: g_pistol(p),
    "hand_flamer": lambda p: g_pistol(p, muzzle=(255, 140, 30, 230), tank=True),
    "plasma_pistol": lambda p: g_pistol(p, coil=True),
    "inferno_pistol": lambda p: g_pistol(p, muzzle=(255, 90, 20, 230)),
    "helmet": g_helmet,
    "helmet_gravis": lambda p: g_helmet(p, heavy=True),
    "crux": g_crux,
    "scout": g_scout,
    "power_pack": g_power_pack,
    "jump_pack": g_jump_pack,
    "frag": g_frag,
    "krak": g_krak,
    "auspex": g_auspex,
    "vox": g_vox,
    "seals": g_seals,
    "helix": g_helix,
    "narthecium": lambda p: g_helix(p, cross=True),
    "servo": g_servo,
    "homer": g_homer,
    "shield": g_shield,
    "kraken": lambda p: g_shell(p, (90, 170, 255, 255)),
    "vengeance": lambda p: g_shell(p, (120, 230, 90, 255)),
    "hellfire": lambda p: g_shell(p, (255, 80, 60, 255)),
    "codex": g_codex,
    "drop_pod": g_drop_pod,
    "aquila": g_aquila,
    "dreadnought": g_dreadnought,
    "rhino": g_rhino,
    "land_raider": g_land_raider,
    "bike": g_bike,
    **CULT_GLYPHS,
}

ULTRA_BLUE_ = (60, 100, 190, 255)
MECH_RED = (150, 40, 34, 255)

# module -> (glyph, label)
MODULE_GLYPHS = {
    "astartes_boltgun": ("bolter", ""),
    "astartes_boltgun_2": ("bolter", "II"),
    "astartes_storm_bolter": ("storm_bolter", ""),
    "astartes_bolt_rifle": ("bolt_rifle", ""),
    "astartes_sniper_rifle": ("sniper", ""),
    "astartes_flamer": ("flamer", ""),
    "astartes_meltagun": ("melta", ""),
    "astartes_plasma_gun": ("plasma", ""),
    "astartes_heavy_bolter": ("heavy_bolter", ""),
    "astartes_missile_launcher": ("missile", ""),
    "astartes_lascannon": ("lascannon", ""),
    "astartes_multi_melta": ("multi_melta", ""),
    "astartes_assault_cannon": ("assault_cannon", ""),
    "astartes_combat_knife": ("knife", ""),
    "astartes_chainsword": ("chainsword", ""),
    "astartes_power_sword": ("power_sword", ""),
    "astartes_power_fist": ("power_fist", ""),
    "astartes_lightning_claws": ("claws", ""),
    "astartes_thunder_hammer": ("thunder_hammer", ""),
    "astartes_bolt_pistol": ("bolt_pistol", ""),
    "astartes_hand_flamer": ("hand_flamer", ""),
    "astartes_plasma_pistol": ("plasma_pistol", ""),
    "astartes_inferno_pistol": ("inferno_pistol", ""),
    "astartes_mk6_corvus_armour": ("helmet", "VI"),
    "astartes_mk7_aquila_armour": ("helmet", "VII"),
    "astartes_mk8_errant_armour": ("helmet", "VIII"),
    "astartes_mk10_tacticus_armour": ("helmet", "X"),
    "astartes_gravis_armour": ("helmet_gravis", "X"),
    "astartes_terminator_armour": ("crux", ""),
    "astartes_scout_armour": ("scout", ""),
    "astartes_standard_power_pack": ("power_pack", ""),
    "astartes_jump_pack": ("jump_pack", ""),
    "astartes_frag_grenades": ("frag", ""),
    "astartes_krak_grenades": ("krak", ""),
    "astartes_auspex": ("auspex", ""),
    "astartes_vox_caster": ("vox", ""),
    "astartes_purity_seals": ("seals", ""),
    "astartes_narthecium": ("narthecium", ""),
    "astartes_servo_arm": ("servo", ""),
    "astartes_teleport_homer": ("homer", ""),
    "astartes_storm_shield": ("shield", ""),
    "astartes_kraken_rounds": ("kraken", ""),
    "astartes_vengeance_rounds": ("vengeance", ""),
    "astartes_hellfire_rounds": ("hellfire", ""),
    "astartes_dread_assault_cannon": ("assault_cannon", ""),
    "astartes_dread_twin_lascannon": ("lascannon", "II"),
    "astartes_dread_multi_melta": ("multi_melta", ""),
    "astartes_dread_missile_launcher": ("missile", "II"),
    "astartes_dread_heavy_plasma_cannon": ("plasma", "H"),
    "astartes_dread_macro_plasma_incinerator": ("plasma", "M"),
    "astartes_dread_heavy_onslaught_gatling": ("assault_cannon", "G"),
    "astartes_dread_ccw_storm_bolter": ("power_fist", "SB"),
    "astartes_dread_ccw_heavy_flamer": ("power_fist", "HF"),
    "astartes_dread_seismic_hammer": ("thunder_hammer", ""),
    "astartes_dread_chainfist": ("chainsword", "F"),
    "astartes_dread_redemptor_fist": ("power_fist", "R"),
    "astartes_dread_adamantium_plating": ("shield", ""),
    "astartes_dread_ironclad_plating": ("shield", "IC"),
    "astartes_dread_pilot_battle_brother": ("helmet", ""),
    "astartes_dread_pilot_venerable": ("crux", "V"),
    "astartes_dread_hunter_killer_missile": ("missile", "HK"),
    "astartes_dread_ironclad_assault_launchers": ("frag", "IC"),
    "astartes_dread_smoke_launchers": ("frag", "S"),
    "astartes_dread_searchlight": ("auspex", ""),
    "astartes_dread_extra_armour": ("shield", "+"),
    "astartes_dread_machine_spirit": ("servo", ""),
}

# tech -> (glyph, label)
TECH_GLYPHS = {
    "mechanicus_pact_of_mars": ("cog", ""),
    "mechanicus_questoris_knights": ("knight", ""),
    "mechanicus_knight_patterns": ("knight", "II"),
    "mechanicus_dominus_knights": ("knight", "D"),
    "mechanicus_warhound_titan": ("titan", "W"),
    "mechanicus_reaver_titan": ("titan", "R"),
    "mechanicus_warlord_titan": ("titan", "WL"),
    "astartes_gene_seed": ("aquila", ""),
    "astartes_mk7_aquila": ("helmet", "VII"),
    "astartes_tactical_dreadnought": ("crux", ""),
    "astartes_mk8_errant": ("helmet", "VIII"),
    "astartes_primaris_project": ("helmet_gravis", "X"),
    "astartes_bolt_patterns": ("bolter", ""),
    "astartes_promethium_and_melta": ("flamer", ""),
    "astartes_plasma_weaponry": ("plasma", ""),
    "astartes_heavy_ordnance": ("lascannon", ""),
    "astartes_chain_weapons": ("chainsword", ""),
    "astartes_power_weapons": ("power_fist", ""),
    "astartes_relic_weapons": ("thunder_hammer", ""),
    "astartes_codex_astartes": ("codex", ""),
    "astartes_jump_packs": ("jump_pack", ""),
    "astartes_drop_pod_assault": ("drop_pod", ""),
    "astartes_scout_company": ("scout", ""),
    "astartes_apothecarion": ("narthecium", ""),
    "astartes_armorium": ("servo", ""),
    "astartes_dreadnoughts": ("dreadnought", ""),
    "astartes_dreadnought_armoury": ("assault_cannon", ""),
    "astartes_ironclad_dreadnought": ("dreadnought", "IC"),
    "astartes_redemptor_dreadnought": ("dreadnought", "R"),
    "astartes_rhino_chassis": ("rhino", ""),
    "astartes_razorback": ("rhino", "RB"),
    "astartes_land_raider_pattern": ("land_raider", ""),
    "astartes_land_raider_crusader": ("land_raider", "C"),
    "astartes_bike_squadrons": ("bike", ""),
    "astartes_attack_bikes": ("bike", "AB"),
    "astartes_outriders": ("bike", "P"),
}

# equipment picture sprite -> (glyph, label, armour colour); 120x64
EQUIPMENT_GLYPHS = {
    "GFX_archetype_astartes_dreadnought_medium": ("dreadnought", "", ULTRA_BLUE_),
    "GFX_astartes_dreadnought_1_medium": ("dreadnought", "V", ULTRA_BLUE_),
    "GFX_astartes_dreadnought_2_medium": ("dreadnought", "IC", ULTRA_BLUE_),
    "GFX_astartes_dreadnought_3_medium": ("dreadnought", "R", ULTRA_BLUE_),
    "GFX_archetype_astartes_rhino_medium": ("rhino", "", ULTRA_BLUE_),
    "GFX_astartes_rhino_1_medium": ("rhino", "", ULTRA_BLUE_),
    "GFX_astartes_rhino_2_medium": ("rhino", "RB", ULTRA_BLUE_),
    "GFX_archetype_astartes_land_raider_medium": ("land_raider", "", ULTRA_BLUE_),
    "GFX_astartes_land_raider_1_medium": ("land_raider", "", ULTRA_BLUE_),
    "GFX_astartes_land_raider_2_medium": ("land_raider", "C", ULTRA_BLUE_),
    "GFX_archetype_astartes_bike_medium": ("bike", "", ULTRA_BLUE_),
    "GFX_astartes_bike_1_medium": ("bike", "", ULTRA_BLUE_),
    "GFX_astartes_bike_2_medium": ("bike", "AB", ULTRA_BLUE_),
    "GFX_astartes_bike_3_medium": ("bike", "P", ULTRA_BLUE_),
    "GFX_archetype_mechanicus_knight_medium": ("knight", "", MECH_RED),
    "GFX_mechanicus_knight_1_medium": ("knight", "P", MECH_RED),
    "GFX_mechanicus_knight_2_medium": ("knight", "E", MECH_RED),
    "GFX_mechanicus_knight_3_medium": ("knight", "C", MECH_RED),
    "GFX_mechanicus_knight_4_medium": ("knight", "CA", MECH_RED),
    "GFX_archetype_mechanicus_titan_medium": ("titan", "", MECH_RED),
    "GFX_mechanicus_titan_1_medium": ("titan", "W", MECH_RED),
    "GFX_mechanicus_titan_2_medium": ("titan", "R", MECH_RED),
    "GFX_mechanicus_titan_3_medium": ("titan", "WL", MECH_RED),
}

# unit -> glyph for the pictorial counter frame
UNIT_GLYPHS = {
    "space_marine": "helmet",
    "space_marine_mechanized": "rhino",
    "space_marine_bikers": "bike",
    "astartes_dreadnought_battalion": "dreadnought",
    "astartes_land_raider_battalion": "land_raider",
    "imperial_knight_battalion": "knight",
    "titan_battalion": "titan",
}
# Chapter battalions (tools/chapter_content.py): their glyph, in the Chapter's colours
import chapter_content  # noqa: E402
UNIT_TINTS = {}
for _cid, _content in chapter_content.CHAPTER_CONTENT.items():
    for _u in _content["units"]:
        UNIT_GLYPHS[_u["id"]] = _u["glyph"]
        UNIT_TINTS[_u["id"]] = _cid
    UNIT_GLYPHS[f"goys40k_hero_{_cid}"] = _cid      # the Primarch's hero battalion: the Chapter symbol
    UNIT_TINTS[f"goys40k_hero_{_cid}"] = _cid

GUNMETAL = (34, 38, 46, 255)
GOLD = (214, 170, 72, 255)
GOLD_LIGHT = (255, 222, 140, 255)
ULTRA_BLUE = (36, 72, 150, 255)


def render(size, painter):
    """Render at SS x resolution and downsample."""
    w, h = size
    big = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    painter(ImageDraw.Draw(big), w * SS, h * SS)
    return big.resize((w, h), Image.Resampling.LANCZOS)


def draw_label(d, text, x, y, size, fill=GOLD_LIGHT, anchor="rs"):
    if text:
        f = font(size)
        d.text((x, y), text, font=f, fill=fill, anchor=anchor,
               stroke_width=max(1, size // 8), stroke_fill=(0, 0, 0, 255))


def plate(d, w, h, border=GOLD, bg=GUNMETAL, r=None):
    r = r if r is not None else int(min(w, h) * 0.14)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=(10, 10, 12, 255))
    inset = max(2, int(min(w, h) * 0.05))
    d.rounded_rectangle([inset, inset, w - 1 - inset, h - 1 - inset], radius=r,
                        fill=bg, outline=border, width=max(2, int(min(w, h) * 0.04)))


def glyph_icon(size, glyph, label="", bg=GUNMETAL, border=GOLD, line=(225, 230, 240, 255),
               fill=(120, 140, 170, 255), pad=0.12):
    w, h = size

    W, H = w * SS, h * SS
    base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    plate(ImageDraw.Draw(base), W, H, border=border, bg=bg)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px, py = int(W * pad), int(H * pad)
    GLYPHS[glyph](Pen(ImageDraw.Draw(layer), (px, py, W - px, H - py), line, fill, width=1.6))
    base.alpha_composite(layer)
    draw_label(ImageDraw.Draw(base), label, W - int(W * 0.08), H - int(H * 0.1), int(min(H, W * 0.6) * 0.30))
    return base.resize((w, h), Image.Resampling.LANCZOS)


# --------------------------------------------------------------------------
# Equipment pictures (production screen) and research tab
# --------------------------------------------------------------------------

def marine_bust(size, armour, trim, lens=(255, 50, 40, 255)):
    w, h = size

    def paint(d, W, H):
        line = (20, 20, 24, 255)
        pen = Pen(d, (0, 0, W, H), line, armour, width=1.2)
        # pauldrons
        pen.ellipse(14, 22, 42, 52)
        pen.ellipse(58, 22, 86, 52)
        pen.arc(14, 22, 42, 52, 180, 360, line=trim, width=2.5)
        pen.arc(58, 22, 86, 52, 180, 360, line=trim, width=2.5)
        # torso
        pen.poly([(36, 30), (64, 30), (60, 60), (40, 60)])
        pen.poly([(42, 36), (50, 32), (58, 36), (50, 44)], fill=trim)
        # helmet
        pen.ellipse(38, 4, 62, 32)
        pen.poly([(41, 20), (59, 20), (56, 34), (44, 34)])
        pen.ellipse(41.5, 13, 48, 18, fill=lens)
        pen.ellipse(52, 13, 58.5, 18, fill=lens)
        pen.rect(47, 23, 53, 32, fill=(60, 60, 66, 255))
        # bolter
        pen.rect(56, 40, 98, 47, fill=(40, 40, 44, 255))
        pen.rect(66, 46, 72, 54, fill=(40, 40, 44, 255))

    return render(size, paint)


def folder_tab():
    fw, fh = 91, 61

    def frame(selected):
        def paint(d, W, H):
            m = int(W * 0.06) if selected else int(W * 0.1)
            top = int(H * 0.04) if selected else int(H * 0.12)
            d.rounded_rectangle([m, top, W - 1 - m, H - 1 - int(H * 0.05)], radius=int(W * 0.08),
                                fill=(12, 12, 14, 255), outline=(70, 70, 76, 255),
                                width=int(W * 0.035))
            d.rounded_rectangle([m + int(W * 0.04), top + int(H * 0.06),
                                 W - 1 - m - int(W * 0.04), H - 1 - int(H * 0.11)],
                                radius=int(W * 0.06), fill=(24, 26, 32, 255),
                                outline=(120, 100, 50, 255) if selected else (60, 60, 64, 255),
                                width=int(W * 0.02))
            for cx, cy in ((m + W * 0.1, top + H * 0.13), (W - m - W * 0.1, top + H * 0.13)):
                d.ellipse([cx - W * 0.025, cy - W * 0.025, cx + W * 0.025, cy + W * 0.025],
                          outline=(90, 90, 96, 255), width=int(W * 0.012))
            col = GOLD if selected else (150, 125, 60, 255)
            pen = Pen(d, (W * 0.16, H * 0.22, W * 0.84, H * 0.82), (40, 30, 10, 255), col, width=1.0)
            g_aquila(pen, fill=col)
        return render((fw, fh), paint)

    img = Image.new("RGBA", (fw * 2, fh), (0, 0, 0, 0))
    img.paste(frame(True), (0, 0))
    img.paste(frame(False), (fw, 0))
    return img


def watermark(size):
    def paint(d, W, H):
        pen = Pen(d, (0, 0, W, H), (214, 170, 72, 40), (214, 170, 72, 22), width=0.6)
        g_aquila(pen)
    return render(size, paint)


# --------------------------------------------------------------------------
# Equipment designer blueprint
# The preview area is 508 x 248.  Each part is rendered on a full canvas,
# cropped to its bounding box and positioned by the generated .gui file.
# --------------------------------------------------------------------------

BP_W, BP_H = 508, 248
BP_LINE = (215, 232, 255, 220)
BP_FILL = (120, 170, 235, 45)
HL_LINE = (255, 214, 110, 255)
HL_FILL = (255, 200, 90, 80)

WARGEAR_BOXES = {  # slot -> callout box in blueprint pixels
    1: (14, 14, 84, 58),
    2: (14, 186, 84, 230),
    3: (424, 14, 494, 58),
    4: (424, 186, 494, 230),
}
WARGEAR_ANCHORS = {1: (226, 141), 2: (226, 141), 3: (282, 141), 4: (282, 141)}


class BP:
    """Blueprint pen working directly in 508x248 pixel space (supersampled)."""

    def __init__(self, d, line, fill, width=1.6):
        self.d, self.line, self.fill = d, line, fill
        self.w = max(1, int(round(width * SS)))

    def P(self, pts):
        return [(x * SS, y * SS) for x, y in pts]

    def poly(self, pts, fill=None, line=None):
        pp = self.P(pts)
        f = _fill(fill, self.fill)
        if f is not None:
            self.d.polygon(pp, fill=f)
        self.d.line(pp + [pp[0]], fill=line or self.line, width=self.w, joint="curve")

    def rect(self, x0, y0, x1, y1, r=0, fill=None, line=None):
        box = [x0 * SS, y0 * SS, x1 * SS, y1 * SS]
        if r:
            self.d.rounded_rectangle(box, radius=r * SS, fill=_fill(fill, self.fill),
                                     outline=line or self.line, width=self.w)
        else:
            self.d.rectangle(box, fill=_fill(fill, self.fill),
                             outline=line or self.line, width=self.w)

    def ell(self, x0, y0, x1, y1, fill=None, line=None):
        self.d.ellipse([x0 * SS, y0 * SS, x1 * SS, y1 * SS], fill=_fill(fill, self.fill),
                       outline=line or self.line, width=self.w)

    def ln(self, pts, line=None, width=None):
        w = self.w if width is None else max(1, int(round(width * SS)))
        self.d.line(self.P(pts), fill=line or self.line, width=w, joint="curve")

    def dashed_rect(self, x0, y0, x1, y1, line=None, dash=4):
        line = line or self.line
        for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
            length = math.hypot(bx - ax, by - ay)
            n = int(length // (dash * 2)) + 1
            for i in range(n):
                t0 = (i * 2 * dash) / length
                t1 = min(1.0, (i * 2 * dash + dash) / length)
                if t0 >= 1:
                    break
                self.ln([(ax + (bx - ax) * t0, ay + (by - ay) * t0),
                         (ax + (bx - ax) * t1, ay + (by - ay) * t1)], line=line, width=1)


def bp_helmet(b, cx, cy, rx, ry):
    b.ell(cx - rx, cy - ry, cx + rx, cy + ry)
    b.poly([(cx - rx * 0.8, cy + ry * 0.2), (cx + rx * 0.8, cy + ry * 0.2),
            (cx + rx * 0.5, cy + ry * 1.05), (cx - rx * 0.5, cy + ry * 1.05)])
    b.ell(cx - rx * 0.7, cy - ry * 0.25, cx - rx * 0.15, cy + ry * 0.1)
    b.ell(cx + rx * 0.15, cy - ry * 0.25, cx + rx * 0.7, cy + ry * 0.1)
    b.rect(cx - rx * 0.25, cy + ry * 0.35, cx + rx * 0.25, cy + ry * 0.95)


def bp_body_power(b):
    bp_helmet(b, 254, 32, 14, 16)
    b.rect(240, 48, 268, 57)
    b.poly([(226, 56), (282, 56), (276, 118), (232, 118)])
    b.ln([(232, 70), (246, 76), (254, 72), (262, 76), (276, 70)])
    b.ln([(236, 78), (254, 84), (272, 78)])
    b.rect(236, 118, 272, 136)
    b.ln([(236, 127), (272, 127)])
    b.ell(194, 46, 238, 88)
    b.ell(270, 46, 314, 88)
    b.ln([(198, 62), (234, 62)])
    b.ln([(274, 62), (310, 62)])
    b.rect(201, 86, 221, 116, r=4)
    b.rect(287, 86, 307, 116, r=4)
    b.rect(198, 116, 223, 148, r=5)
    b.rect(285, 116, 310, 148, r=5)
    b.ell(201, 146, 219, 162)
    b.ell(289, 146, 307, 162)
    b.rect(232, 136, 276, 146)
    b.ell(249, 136, 259, 146)
    b.poly([(240, 146), (268, 146), (262, 162), (246, 162)])
    b.rect(230, 146, 252, 188, r=4)
    b.rect(256, 146, 278, 188, r=4)
    b.ell(230, 184, 251, 204)
    b.ell(257, 184, 278, 204)
    b.poly([(230, 202), (252, 202), (254, 236), (226, 236)])
    b.poly([(256, 202), (278, 202), (282, 236), (254, 236)])
    b.rect(222, 234, 254, 243, r=3)
    b.rect(254, 234, 286, 243, r=3)


def bp_body_terminator(b):
    bp_helmet(b, 254, 40, 13, 14)
    b.poly([(220, 50), (288, 50), (282, 132), (226, 132)])
    b.ell(238, 64, 270, 96)
    b.ln([(226, 104), (254, 110), (282, 104)])
    b.ell(178, 36, 238, 100)
    b.ell(270, 36, 330, 100)
    cx, cy = 208, 68
    b.poly([(cx - 8, cy - 14), (cx + 8, cy - 14), (cx + 4, cy - 4), (cx + 14, cy - 8),
            (cx + 14, cy + 8), (cx + 4, cy + 4), (cx + 8, cy + 14), (cx - 8, cy + 14),
            (cx - 4, cy + 4), (cx - 14, cy + 8), (cx - 14, cy - 8), (cx - 4, cy - 4)])
    b.rect(190, 98, 220, 130, r=6)
    b.rect(288, 98, 318, 130, r=6)
    b.rect(188, 128, 222, 158, r=6)
    b.rect(286, 128, 320, 158, r=6)
    b.ell(194, 152, 216, 170)
    b.ell(292, 152, 314, 170)
    b.rect(226, 132, 282, 148)
    b.rect(224, 148, 252, 196, r=6)
    b.rect(256, 148, 284, 196, r=6)
    b.ell(222, 188, 252, 212)
    b.ell(256, 188, 286, 212)
    b.poly([(222, 206), (252, 206), (256, 238), (218, 238)])
    b.poly([(256, 206), (286, 206), (290, 238), (252, 238)])
    b.rect(214, 236, 254, 244, r=3)
    b.rect(254, 236, 294, 244, r=3)


def bp_body_scout(b):
    b.poly([(222, 52), (286, 52), (300, 214), (208, 214)],
           fill=(120, 170, 235, 18), line=(215, 232, 255, 110))
    b.ell(243, 18, 265, 46)
    b.poly([(238, 28), (254, 8), (270, 28), (268, 52), (240, 52)],
           fill=(120, 170, 235, 30))
    b.poly([(234, 54), (274, 54), (270, 112), (238, 112)])
    b.ln([(238, 70), (270, 70)])
    b.ln([(240, 90), (268, 90)])
    b.ell(214, 52, 240, 76)
    b.ell(268, 52, 294, 76)
    b.rect(206, 74, 222, 116, r=4)
    b.rect(286, 74, 302, 116, r=4)
    b.rect(204, 116, 222, 148, r=4)
    b.rect(286, 116, 304, 148, r=4)
    b.ell(203, 146, 219, 160)
    b.ell(289, 146, 305, 160)
    b.rect(236, 112, 272, 124)
    b.rect(236, 124, 252, 190, r=4)
    b.rect(256, 124, 272, 190, r=4)
    b.poly([(236, 190), (252, 190), (253, 236), (232, 236)])
    b.poly([(256, 190), (272, 190), (276, 236), (255, 236)])
    b.rect(228, 234, 254, 242, r=3)
    b.rect(254, 234, 280, 242, r=3)


def bp_pack_power(b):
    b.rect(226, 26, 282, 66, r=6)
    b.rect(231, 10, 243, 28, r=2)
    b.rect(265, 10, 277, 28, r=2)
    b.ln([(231, 14), (243, 14)])
    b.ln([(265, 14), (277, 14)])


def bp_pack_jump(b):
    b.poly([(224, 34), (160, 8), (172, 28), (150, 40), (166, 50), (224, 62)])
    b.poly([(284, 34), (348, 8), (336, 28), (358, 40), (342, 50), (284, 62)])
    b.rect(222, 20, 286, 72, r=8)
    b.rect(226, 6, 240, 22, r=2)
    b.rect(268, 6, 282, 22, r=2)
    fl = (255, 160, 60, 150)
    b.poly([(170, 50), (176, 76), (184, 52)], fill=fl, line=(255, 200, 110, 200))
    b.poly([(324, 52), (332, 76), (338, 50)], fill=fl, line=(255, 200, 110, 200))


def bp_bolter(b):
    b.poly([(226, 140), (216, 150), (226, 164), (234, 158)])
    b.rect(160, 142, 222, 158, r=2)
    b.rect(168, 136, 214, 142)
    b.rect(126, 146, 160, 154)
    b.rect(120, 143, 128, 157)
    b.poly([(186, 158), (198, 158), (196, 176), (182, 180)])


def bp_special(b):
    b.rect(160, 142, 222, 156, r=2)
    b.poly([(160, 144), (140, 139), (140, 161), (160, 154)])
    b.ell(170, 154, 206, 174)
    fl = (255, 160, 60, 160)
    b.poly([(140, 146), (104, 128), (116, 146), (98, 150), (116, 154), (104, 172), (140, 154)],
           fill=fl, line=(255, 200, 110, 220))


def bp_heavy(b):
    b.rect(146, 136, 232, 166, r=3)
    b.rect(100, 144, 146, 158)
    b.rect(94, 140, 102, 162)
    b.rect(170, 166, 204, 190, r=2)
    b.ln([(204, 178), (220, 172), (226, 150), (230, 70)])
    b.rect(160, 128, 176, 136)
    b.rect(196, 128, 212, 136)


def bp_melee(b):
    b.rect(292, 146, 304, 166, r=2)
    b.poly([(284, 142), (312, 146), (310, 152), (282, 148)])
    b.poly([(296, 144), (304, 144), (338, 32), (330, 30)])
    for i in range(10):
        t = i / 10.0
        x = 300 + (334 - 300) * t
        y = 144 + (31 - 144) * t
        b.poly([(x + 3, y - 2), (x + 8, y - 5), (x + 6, y + 2)])


def bp_sidearm(b):
    b.rect(276, 140, 290, 172, r=3, fill=(120, 170, 235, 25))
    b.rect(278, 132, 292, 148, r=2)
    b.rect(282, 148, 288, 166)


def bp_shield(b):
    b.poly([(298, 98), (322, 90), (346, 98), (346, 172), (322, 188), (298, 172)])
    b.ln([(326, 108), (314, 134), (330, 134), (318, 166)], line=(150, 215, 255, 220), width=2)


def bp_frame(b):
    for i, (x0, y0, x1, y1) in WARGEAR_BOXES.items():
        b.dashed_rect(x0, y0, x1, y1, line=(215, 232, 255, 120))
        ax, ay = WARGEAR_ANCHORS[i]
        ex = x1 if x0 < BP_W / 2 else x0
        ey = (y0 + y1) / 2
        b.ln([(ex, ey), ((ex + ax) / 2, ey), (ax, ay)], line=(215, 232, 255, 70), width=1)
    for x in range(110, 400, 10):
        h = 6 if x % 50 == 10 else 3
        b.ln([(x, 246 - h), (x, 246)], line=(215, 232, 255, 90), width=1)
    b.ln([(110, 246), (390, 246)], line=(215, 232, 255, 90), width=1)


def bp_wargear_highlight(slot):
    x0, y0, x1, y1 = WARGEAR_BOXES[slot]

    def f(b):
        b.rect(x0, y0, x1, y1, r=4, fill=HL_FILL, line=HL_LINE)
    return f


def render_bp(fn, line=BP_LINE, fill=BP_FILL):
    big = Image.new("RGBA", (BP_W * SS, BP_H * SS), (0, 0, 0, 0))
    fn(BP(ImageDraw.Draw(big), line, fill))
    img = big.resize((BP_W, BP_H), Image.Resampling.LANCZOS)
    bbox = img.getchannel("A").point(lambda a: 255 if a > 2 else 0).getbbox()
    if not bbox:
        return img, (0, 0)
    x0, y0, x1, y1 = bbox
    x0, y0 = max(0, x0 - 1), max(0, y0 - 1)
    x1, y1 = min(BP_W, x1 + 1), min(BP_H, y1 + 1)
    return img.crop((x0, y0, x1, y1)), (x0, y0)


def glyph_sprite(size, glyph, line=BP_LINE, fill=BP_FILL):
    w, h = size

    def paint(d, W, H):
        GLYPHS[glyph](Pen(d, (0, 0, W, H), line, fill, width=1.4))
    return render(size, paint)


# --------------------------------------------------------------------------
# Script parsing helpers
# --------------------------------------------------------------------------

def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8-sig") as f:
        return f.read()


def top_level_keys(text, block):
    """Names of the entries directly inside `block = { ... }`."""
    text = re.sub(r"#[^\n]*", "", text)
    m = re.search(r"\b" + block + r"\s*=\s*\{", text)
    if not m:
        return []
    i, depth, names = m.end(), 1, []
    token = re.compile(r"([A-Za-z0-9_@\.]+)\s*=\s*\{|\{|\}")
    while depth and i < len(text):
        t = token.search(text, i)
        if not t:
            break
        if t.group(0) == "{":
            depth += 1
        elif t.group(0) == "}":
            depth -= 1
        else:
            if depth == 1:
                names.append(t.group(1))
            depth += 1
        i = t.end()
    return names


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    sprites = []  # (name, texture, frames)

    def sprite(name, img, rel, frames=1):
        tex = save_dds(img, f"{GFX_DIR}/{rel}.dds")
        sprites.append((name, tex, frames))

    module_files = sorted(glob.glob(os.path.join(ROOT, "common/units/equipment/modules/goys40k_*.txt")))
    modules = [m for f in module_files
               for m in top_level_keys(read(os.path.relpath(f, ROOT)), "equipment_modules")]
    techs = [t for t in top_level_keys(read("common/technologies/goys40k_astartes.txt"),
                                       "technologies") if not t.startswith("@")]
    missing = [m for m in modules if m not in MODULE_GLYPHS] + \
              [t for t in techs if t not in TECH_GLYPHS]
    if missing:
        sys.exit("No glyph defined for: " + ", ".join(missing))

    # Module icons (equipment designer).  The game looks up GFX_EMI_<module>.
    for m in modules:
        glyph, label = MODULE_GLYPHS[m]
        sprite(f"GFX_EMI_{m}", glyph_icon((68, 42), glyph, label, pad=0.1), f"modules/{m}")

    # Technology icons.  The game looks up GFX_<tech>_medium.
    for t in techs:
        glyph, label = TECH_GLYPHS[t]
        sprite(f"GFX_{t}_medium",
               glyph_icon((64, 64), glyph, label, bg=(28, 34, 52, 255), pad=0.14),
               f"technologies/{t}")

    # Equipment pictures (production screen, designer, tooltips).
    sprite("GFX_archetype_astartes_wargear_medium",
           marine_bust((120, 64), ULTRA_BLUE, GOLD), "equipment/archetype_astartes_wargear")
    sprite("GFX_astartes_wargear_1_medium",
           marine_bust((120, 64), (92, 96, 104, 255), (180, 180, 190, 255)),
           "equipment/astartes_wargear_1")
    sprite("GFX_astartes_wargear_2_medium",
           marine_bust((120, 64), ULTRA_BLUE, GOLD), "equipment/astartes_wargear_2")
    sprite("GFX_astartes_wargear_3_medium",
           marine_bust((120, 64), (24, 44, 110, 255), GOLD_LIGHT, lens=(90, 220, 255, 255)),
           "equipment/astartes_wargear_3")

    for name, (glyph, label, colour) in EQUIPMENT_GLYPHS.items():
        sprite(name, glyph_icon((120, 64), glyph, label, bg=(28, 34, 52, 255), fill=colour, pad=0.08),
               "equipment/" + name[4:-7])

    # Unit counters (division designer and map).
    for unit, glyph in UNIT_GLYPHS.items():
        medium, small = unit_icons.counters(unit, unit_picture(glyph, chapter_fill(UNIT_TINTS.get(unit))))
        sprite(f"GFX_unit_{unit}_icon_medium", medium, f"units/{unit}", frames=2)
        sprite(f"GFX_unit_{unit}_icon_medium_white", small, f"units/{unit}_small", frames=2)

    # Special project icons (161x98).  The game looks up GFX_<project id>.
    projects = [p for f in sorted(glob.glob(os.path.join(ROOT, "common/special_projects/projects/goys40k_*.txt")))
                for p in top_level_keys_root(read(os.path.relpath(f, ROOT)))]
    for proj in projects:
        if proj in cult_art.PROJECTS:
            continue  # drawn with the Imperial Cult art below
        if proj in PROJECT_GLYPHS:
            mech = proj.startswith("sp_mechanicus")
            img = glyph_icon((161, 98), PROJECT_GLYPHS[proj], "", bg=(36, 18, 16, 255) if mech else (16, 22, 36, 255),
                             fill=MECH_RED if mech else ULTRA_BLUE_, pad=0.08)
        elif proj in PROJECT_ART:
            img = project_icon(*PROJECT_ART[proj])
        else:
            sys.exit(f"No project art defined for {proj}")
        sprite(f"GFX_{proj}", img, f"special_projects/{proj}")

    # Adeptus Astartes specialization: icon, facility map pin, technology tag.
    W_, H_ = 76 * SS, 60 * SS
    emblem = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    g_aquila(Pen(ImageDraw.Draw(emblem), (0, 0, W_, H_), (60, 45, 10, 255), GOLD, width=0.8), fill=GOLD)
    emblem = emblem.resize((76, 60), Image.Resampling.LANCZOS)
    icon, pins, tag = sp_icons.specialization_sprites(emblem)
    sprite("GFX_specialization_astartes", icon, "special_projects/specialization_astartes")
    sprite("GFX_mapicon_facility_specialization_astartes", pins,
           "special_projects/mapicon_facility_specialization_astartes", frames=3)
    sprite("GFX_technology_specialization_astartes", tag, "special_projects/technology_specialization_astartes")

    # Adeptus Mechanicus specialization: the cog-skull of the Machine God.
    emblem = glyph_picture("cog", 304, 240, line=(40, 10, 8, 255), fill=(190, 50, 40, 255), width=0.8)
    icon, pins, tag = sp_icons.specialization_sprites(emblem)
    sprite("GFX_specialization_mechanicus", icon, "special_projects/specialization_mechanicus")
    sprite("GFX_mapicon_facility_specialization_mechanicus", pins,
           "special_projects/mapicon_facility_specialization_mechanicus", frames=3)
    sprite("GFX_technology_specialization_mechanicus", tag, "special_projects/technology_specialization_mechanicus")

    # Research tab and folder background.
    sprite("GFX_astartes_folder_tab", folder_tab(), "techtree/astartes_folder_tab", frames=2)
    sprite("GFX_astartes_techtree_watermark", watermark((540, 324)), "techtree/astartes_watermark")

    # Equipment designer blueprint parts.
    parts = {}

    def part(key, fn, hl=False):
        img, pos = render_bp(fn, HL_LINE if hl else BP_LINE, HL_FILL if hl else BP_FILL)
        name = f"GFX_astartes_bp_{key}"
        sprite(name, img, f"designer/bp_{key}")
        parts[key] = (name, pos)

    part("frame", bp_frame)
    for key, fn in (("body_power", bp_body_power), ("body_terminator", bp_body_terminator),
                    ("body_scout", bp_body_scout), ("pack_power", bp_pack_power),
                    ("pack_jump", bp_pack_jump), ("wpn_bolt", bp_bolter),
                    ("wpn_special", bp_special), ("wpn_heavy", bp_heavy),
                    ("melee", bp_melee), ("sidearm", bp_sidearm)):
        part(key, fn)
        part(key + "_hl", fn, hl=True)
    part("shield", bp_shield)
    for s in WARGEAR_BOXES:
        part(f"wargear_{s}_hl", bp_wargear_highlight(s))

    callout = {}
    for key, glyph in (("grenades", "frag"), ("battle_gear", "auspex"),
                       ("ammo", "kraken"), ("shield_icon", "shield")):
        name = f"GFX_astartes_bp_icon_{key}"
        sprite(name, glyph_sprite((60, 36), glyph), f"designer/icon_{key}")
        callout[key] = name

    # Imperial Cult window, national spirits, news picture, flags.
    n_cult = cult_art.build(ROOT, cult_pictures())

    # Construction-menu icons of the buildings (extended base game icon strip).
    building_icons.build(ROOT, lambda g: glyph_picture(g, 300, 300, width=1.6))

    write_thumbnail()
    write_dreadnought_designer(sprite)
    write_gfx(sprites)
    write_designer_gui(parts, callout)
    print(f"Wrote {len(sprites)} sprites + {n_cult} Imperial Cult sprites.")


def top_level_keys_root(text):
    """Names of the top-level entries of a file (e.g. special projects)."""
    text = re.sub(r"#[^\n]*", "", text)
    names, depth = [], 0
    for t in re.finditer(r"([A-Za-z0-9_@\.]+)\s*=\s*\{|\{|\}", text):
        if t.group(0) == "{":
            depth += 1
        elif t.group(0) == "}":
            depth -= 1
        else:
            if depth == 0:
                names.append(t.group(1))
            depth += 1
    return names


# project id -> (armour colour, trim colour, lens colour, backdrop glyph)
PROJECT_ART = {
    "sp_astartes_project_astartes": (ULTRA_BLUE, GOLD, (255, 50, 40, 255), "helix"),
    "sp_astartes_primaris_project": ((24, 44, 110, 255), GOLD_LIGHT, (90, 220, 255, 255), "aquila"),
}

# projects drawn as a large glyph on a plate instead of a Space Marine bust
PROJECT_GLYPHS = {
    "sp_mechanicus_questor_imperialis": "knight",
    "sp_mechanicus_dominus_pattern": "knight",
    "sp_mechanicus_legio_titanicus": "titan",
    "sp_mechanicus_reaver_pattern": "titan",
    "sp_mechanicus_warlord_pattern": "titan",
    "sp_astartes_dreadnought_sarcophagus": "dreadnought",
    "sp_astartes_tactical_dreadnought": "crux",
    "sp_astartes_land_raider_stc": "land_raider",
}


def project_icon(armour, trim, lens, backdrop):
    """161x98 special project card art: backdrop emblem + Space Marine bust."""
    w, h = 161, 98
    W, H = w * SS, h * SS
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, W - 1, H - 1], radius=6 * SS, fill=(16, 22, 36, 255))
    for i in range(0, W, 12 * SS):
        d.line([(i, 0), (i, H)], fill=(28, 42, 70, 255), width=SS)
    for i in range(0, H, 12 * SS):
        d.line([(0, i), (W, i)], fill=(28, 42, 70, 255), width=SS)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    GLYPHS[backdrop](Pen(ImageDraw.Draw(layer), (int(W * 0.05), int(H * 0.02), int(W * 0.95), int(H * 0.7)),
                         (120, 90, 30, 200), (150, 110, 40, 150), width=1.0))
    img.alpha_composite(layer)
    img = img.resize((w, h), Image.Resampling.LANCZOS)
    bust = marine_bust((int(w * 0.9), int(h * 0.72)), armour, trim, lens)
    img.alpha_composite(bust, ((w - bust.width) // 2, h - bust.height - 2))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=6, outline=GOLD, width=2)
    return img


def chapter_fill(chapter_id):
    """Glyph fill colour of a Chapter battalion: the Chapter colour, or its trim if too dark."""
    if not chapter_id:
        return (200, 210, 230, 255)
    import build_imperial_cult as spec
    primary, trim = next(c["colours"] for c in spec.CHAPTERS if c["id"] == chapter_id)
    lum = 0.3 * primary[0] + 0.59 * primary[1] + 0.11 * primary[2]
    base = primary if lum > 45 else trim
    # lighten a little so it reads on the dark counters and plates
    return tuple(min(255, int(v * 0.75 + 70)) for v in base) + (255,)


def unit_picture(glyph, fill=(200, 210, 230, 255)):
    """Light-coloured glyph on transparent background for unit counters."""
    W_, H_ = 76 * SS, 42 * SS
    img = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    GLYPHS[glyph](Pen(ImageDraw.Draw(img), (2 * SS, 2 * SS, W_ - 2 * SS, H_ - 2 * SS),
                      (20, 24, 32, 255), fill, width=1.6))
    return img.resize((76, 42), Image.Resampling.LANCZOS)


def write_dreadnought_designer(sprite):
    """Panel-style designer for the Dreadnought (module icons in slot panels)."""
    eq = read("common/units/equipment/goys40k_astartes_dreadnought.txt")
    mods = read("common/units/equipment/modules/goys40k_astartes_dreadnought_modules.txt")
    slot_cats = designer_layout.read_slots(eq, "astartes_dreadnought")
    module_cat = designer_layout.read_module_categories(mods)
    variants = ["astartes_dreadnought_1", "astartes_dreadnought_2", "astartes_dreadnought_3"]
    labels = {"astartes_dreadnought_1": "V", "astartes_dreadnought_2": "IC", "astartes_dreadnought_3": "R"}

    def module_img(m, w, h):
        glyph, label = MODULE_GLYPHS[m]
        return glyph_icon((w, h), glyph, label, bg=(14, 18, 28, 230), pad=0.1)

    def chassis_img(v, w, h):
        return glyph_icon((w, h), "dreadnought", labels[v], bg=(14, 18, 28, 200), fill=ULTRA_BLUE_, pad=0.06)

    def frames(panels):
        base = Image.new("RGBA", (designer_layout.W, designer_layout.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(base)
        for x0, y0, x1, y1 in panels.values():
            d.rounded_rectangle([x0, y0, x1, y1], radius=5, fill=(8, 11, 18, 150),
                                outline=(170, 136, 60, 200), width=1)

        def hl(w, h):
            g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(g).rounded_rectangle([1, 1, w - 2, h - 2], radius=6,
                                                outline=(255, 214, 110, 255), width=3)
            return Image.alpha_composite(g.filter(ImageFilter.GaussianBlur(2)), g)
        return base, hl

    def spr(name, img):
        sprite(name, img, "designer_dreadnought/" + name[4:].lower())
        return name

    gui = designer_layout.build("astartes_dreadnought", variants, slot_cats, module_cat,
                                module_img, chassis_img, frames, spr)
    path = os.path.join(ROOT, "interface", "equipmentdesigner", "tanks", "goys40k_astartes_dreadnought.gui")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(gui)



# --------------------------------------------------------------------------
# Imperial Cult window (tools/cult_art.py draws the chrome)
# --------------------------------------------------------------------------

CULT_ART = {  # purpose -> glyph
    "m_a1": "book", "m_a2": "preacher", "m_a3": "fleur", "m_a4": "throne",
    "m_b1": "helmet", "m_b2": "codex", "m_b3": "drop_pod", "m_b4": "banner",
    "m_c1": "laurel", "m_c2": "scroll", "m_c3": "inquisition", "m_c4": "globe",
    "d_found": "aquila", "d_shrines": "cathedral", "d_proclaim": "laurel", "d_missionaries": "preacher",
    "d_bless": "crux", "d_tithe": "coins", "d_ecclesiarchy": "mitre", "d_triumph": "banner",
    "d_purge": "flame", "declare": "aquila", "idea_cult": "book", "idea_sororitas": "fleur",
    "idea_imperium": "aquila", "project": "throne",
    "m_d1": "book", "m_d2": "banner", "m_d3": "laurel", "m_d4": "throne", "d_banner": "banner",
    "d_palace": "cathedral",
    "role_chapter_master": "helmet", "role_chaplain": "skull", "role_librarian": "book",
    "role_techmarine": "cog", "role_apothecary": "narthecium",
    "idea_eternal": "throne", "idea_command": "helmet", "fealty": "laurel",
    "primarch": "laurel", "idea_traditions": "banner",
}
# High Lords of Terra: (robe colour, emblem glyph) of the procedural portraits
HIGH_LORD_ART = {
    "ecclesiarch": ((150, 24, 28), "mitre"), "administratum": ((90, 84, 70), "scroll"),
    "fabricator": ((130, 30, 24), "cog"), "militant": ((60, 70, 60), "laurel"),
    "inquisitor": ((40, 36, 44), "inquisition"),
}


def glyph_picture(glyph, w=300, h=180, line=(44, 28, 8, 255), fill=GOLD, width=1.3):
    """A glyph on a transparent background."""
    def paint(d, W, H):
        GLYPHS[glyph](Pen(d, (0, 0, W, H), line, fill, width=width))
    img = render((w, h), paint)
    return img.crop(img.getchannel("A").getbbox() or (0, 0, w, h))


def chapter_emblem(primary, trim, glyph, size=256):
    """Chapter symbol in the trim colour on a roundel of the Chapter colour."""
    def paint(d, W, H):
        d.ellipse([0, 0, W - 1, H - 1], fill=(12, 10, 10, 255))
        d.ellipse([W * 0.04, H * 0.04, W * 0.96, H * 0.96], fill=tuple(trim) + (255,))
        d.ellipse([W * 0.09, H * 0.09, W * 0.91, H * 0.91], fill=tuple(primary) + (255,))
        GLYPHS[glyph](Pen(d, (W * 0.16, H * 0.2, W * 0.84, H * 0.8), (12, 10, 10, 255), tuple(trim) + (255,),
                          width=1.0))
    return render((size, size), paint)


def primarch_emblem(primary, trim, glyph, size=256):
    """A Primarch: the Chapter emblem inside a golden laurel wreath."""
    wreath = glyph_picture("laurel", size, size)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    img.alpha_composite(wreath.resize((size, int(size * wreath.height / wreath.width))),
                        (0, (size - int(size * wreath.height / wreath.width)) // 2))
    inner = chapter_emblem(primary, trim, glyph, int(size * 0.62))
    img.alpha_composite(inner, ((size - inner.width) // 2, (size - inner.height) // 2))
    return img


def lord_portrait(robe, glyph, w=312, h=420):
    """A hooded High Lord of Terra: robe, shadowed face, emblem on the chest."""
    def paint(d, W, H):
        top = tuple(int(c * 0.5) for c in robe) + (255,)
        for y in range(H):
            t = y / H
            d.line([(0, y), (W, y)], fill=tuple(int(a * (1 - t) + 10 * t) for a in top[:3]) + (255,))
        d.ellipse([W * 0.1, -H * 0.1, W * 0.9, H * 0.55], fill=(255, 210, 120, 40))
        d.polygon([(W * 0.08, H), (W * 0.2, H * 0.55), (W * 0.36, H * 0.46), (W * 0.64, H * 0.46),
                   (W * 0.8, H * 0.55), (W * 0.92, H)], fill=tuple(robe) + (255,))
        d.polygon([(W * 0.3, H * 0.52), (W * 0.38, H * 0.14), (W * 0.5, H * 0.06), (W * 0.62, H * 0.14),
                   (W * 0.7, H * 0.52)], fill=tuple(int(c * 0.75) for c in robe) + (255,))
        d.ellipse([W * 0.4, H * 0.2, W * 0.6, H * 0.42], fill=(30, 24, 22, 255))
        d.ellipse([W * 0.44, H * 0.26, W * 0.49, H * 0.3], fill=(255, 200, 90, 255))
        d.ellipse([W * 0.51, H * 0.26, W * 0.56, H * 0.3], fill=(255, 200, 90, 255))
        d.line([(W * 0.5, H * 0.5), (W * 0.5, H)], fill=GOLD, width=int(W * 0.02))
        GLYPHS[glyph](Pen(d, (W * 0.3, H * 0.58, W * 0.7, H * 0.82), (40, 26, 8, 255), GOLD, width=1.0))
    return render((w, h), paint)


def cult_pictures():
    import build_imperial_cult as spec
    pics = {k: (glyph_picture(g), "contain") for k, g in CULT_ART.items()}
    for c in spec.CHAPTERS:
        pics[f"ch_{c['id']}"] = (chapter_emblem(*c["colours"], c["glyph"]), "contain")
    for h in spec.HIGH_LORDS:
        robe, glyph = HIGH_LORD_ART[h["id"]]
        pics[f"hl_{h['id']}"] = (lord_portrait(robe, glyph), "cover")
    laurels = Image.new("RGBA", (976, 90), (0, 0, 0, 0))
    for x, alpha in ((24, 0.9), (822, 0.9), (400, 0.15)):
        e = glyph_picture("laurel", 150 if alpha > 0.5 else 176, 84)
        if alpha < 1:
            e.putalpha(e.getchannel("A").point(lambda v: int(v * alpha)))
        laurels.alpha_composite(e, (x, 3))
    pics["primarch_banner"] = (laurels, "cover")
    for c in spec.CHAPTERS:
        pics[f"primarch_{c['id']}"] = (primarch_emblem(*c["colours"], c["glyph"]), "contain")
        for u in c["units"]:
            pics[f"unit_{u['id']}"] = (glyph_picture(u["glyph"], fill=chapter_fill(c["id"]), line=(16, 12, 10, 255)),
                                       "contain")

    def scene(w, h, eagles):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for (x, y, ew, eh, alpha) in eagles:
            e = glyph_picture("aquila", ew, eh)
            if alpha < 1:
                e.putalpha(e.getchannel("A").point(lambda v: int(v * alpha)))
            img.alpha_composite(e, (x, y))
        return img

    pics["banner"] = (scene(976, 112, [(20, 8, 160, 96, 0.9), (796, 8, 160, 96, 0.9),
                                       (388, 2, 200, 108, 0.18)]), "cover")
    pics["category"] = (scene(254, 72, [(8, 6, 80, 48, 1.0), (100, 4, 150, 60, 0.12)]), "cover")
    helmets = Image.new("RGBA", (976, 90), (0, 0, 0, 0))
    for x, alpha in ((24, 0.9), (872, 0.9), (420, 0.15)):
        e = glyph_picture("helmet", 150 if alpha > 0.5 else 136, 84)
        if alpha < 1:
            e.putalpha(e.getchannel("A").point(lambda v: int(v * alpha)))
        helmets.alpha_composite(e, (x, 3))
    pics["command_banner"] = (helmets, "cover")
    rays = Image.new("RGBA", (397, 153), (0, 0, 0, 0))
    d = ImageDraw.Draw(rays)
    for i in range(24):
        a = math.radians(i * 15)
        d.polygon([(198, 76), (198 + 400 * math.cos(a), 76 + 400 * math.sin(a)),
                   (198 + 400 * math.cos(a + 0.12), 76 + 400 * math.sin(a + 0.12))],
                  fill=(255, 200, 90, 40))
    rays.alpha_composite(glyph_picture("aquila", 250, 140), (73, 8))
    pics["news"] = (rays, "cover")
    pics["flag_emblem"] = (glyph_picture("aquila", line=(10, 8, 6, 255), fill=(24, 20, 18, 255)), "contain")
    return pics


def write_thumbnail():
    """Launcher thumbnail (thumbnail.png in the mod root)."""
    size = 256
    W = size * SS
    img = Image.new("RGBA", (W, W), (14, 18, 30, 255))
    d = ImageDraw.Draw(img)
    for i in range(0, W, 16 * SS):
        d.line([(i, 0), (i, W)], fill=(30, 46, 80, 255), width=SS)
        d.line([(0, i), (W, i)], fill=(30, 46, 80, 255), width=SS)
    layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    g_aquila(Pen(ImageDraw.Draw(layer), (0, int(W * 0.02), W, int(W * 0.5)),
                 (60, 45, 10, 255), GOLD, width=0.8), fill=GOLD)
    img.alpha_composite(layer)
    bust = marine_bust((size, int(size * 0.55)), ULTRA_BLUE, GOLD)
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.alpha_composite(bust, (0, int(size * 0.3)))
    d = ImageDraw.Draw(img)
    d.rectangle([0, int(size * 0.84), size, size], fill=(10, 10, 14, 235))
    d.text((size // 2, int(size * 0.92)), "ADEPTUS ASTARTES", font=font(22), fill=GOLD_LIGHT,
           anchor="mm", stroke_width=1, stroke_fill=(0, 0, 0, 255))
    img.convert("RGB").save(os.path.join(ROOT, "thumbnail.png"))


def write_gfx(sprites):
    out = ["# Generated by tools/generate_art.py - do not edit by hand.", "", "spriteTypes = {"]
    for name, tex, frames in sprites:
        out.append("\tspriteType = {")
        out.append(f'\t\tname = "{name}"')
        out.append(f'\t\ttextureFile = "{tex}"')
        if frames > 1:
            out.append(f"\t\tnoOfFrames = {frames}")
        out.append("\t\tlegacy_lazy_load = no")
        out.append("\t}")
    out.append("")
    out.append("}")
    path = os.path.join(ROOT, "interface", "goys40k_astartes.gfx")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def icon(name, sprite, pos, indent):
    t = "\t" * indent
    return [f"{t}iconType = {{",
            f'{t}\tname = "{name}"',
            f'{t}\tspriteType = "{sprite}"',
            f"{t}\tposition = {{ x={pos[0]} y={pos[1]} }}",
            f"{t}\talwaystransparent = yes",
            f"{t}}}"]


def window(name, children, indent):
    t = "\t" * indent
    out = [f"{t}containerWindowType = {{",
           f'{t}\tname = "{name}"',
           f"{t}\tposition = {{ x=0 y=0 }}",
           f"{t}\tsize = {{ width=100% height=100% }}"]
    for c in children:
        out.extend(c)
    out.append(f"{t}}}")
    return out


def write_designer_gui(parts, callout):
    def P(key, indent, name="blueprint"):
        sprite, pos = parts[key]
        return icon(name, sprite, pos, indent)

    def slot(slot_name, variants, default, indent=3):
        """variants: list of (module category, part key); default: part key used for
        the slot-name fallback window and its highlight."""
        kids = []
        for w, k in variants:
            kids.append(window(w, [P(k, indent + 2)], indent + 1))
            kids.append(window(f"{w}@highlight", [P(k + "_hl", indent + 2)], indent + 1))
        kids.append(window(slot_name, [P(default, indent + 2)], indent + 1))
        kids.append(window(f"{slot_name}@highlight", [P(default + "_hl", indent + 2)], indent + 1))
        return window(slot_name, kids, indent)

    def wargear_slot(n, indent=3):
        x0, y0, x1, y1 = WARGEAR_BOXES[n]
        pos = (x0 + (x1 - x0 - 60) // 2, y0 + (y1 - y0 - 36) // 2)
        kids = []
        for cat, key in (("astartes_grenades", "grenades"), ("astartes_battle_gear", "battle_gear"),
                         ("astartes_bolt_ammunition", "ammo")):
            kids.append(window(cat, [icon("callout", callout[key], pos, indent + 2)], indent + 1))
        sp, sp_pos = parts["shield"]
        kids.append(window("astartes_shield", [icon("blueprint", sp, sp_pos, indent + 2),
                                               icon("callout", callout["shield_icon"], pos,
                                                    indent + 2)], indent + 1))
        kids.append(window(f"astartes_wargear_slot_{n}@highlight", [P(f"wargear_{n}_hl", indent + 2)],
                           indent + 1))
        return window(f"astartes_wargear_slot_{n}", kids, indent)

    # Draw order: backpack behind the body, then body, then gear in front.
    slots = [
        slot("astartes_backpack_slot",
             [("astartes_power_pack", "pack_power"), ("astartes_jump_pack", "pack_jump")],
             "pack_power"),
        slot("astartes_armour_slot",
             [("astartes_power_armour", "body_power"),
              ("astartes_terminator_armour", "body_terminator"),
              ("astartes_scout_armour", "body_scout")], "body_power"),
        slot("astartes_sidearm_slot", [("astartes_sidearm", "sidearm")], "sidearm"),
        slot("astartes_primary_weapon_slot",
             [("astartes_bolt_weapon", "wpn_bolt"), ("astartes_special_weapon", "wpn_special"),
              ("astartes_heavy_weapon", "wpn_heavy")], "wpn_bolt"),
        slot("astartes_melee_weapon_slot", [("astartes_melee_weapon", "melee")], "melee"),
    ] + [wargear_slot(n) for n in sorted(WARGEAR_BOXES)]

    out = [
        "# Generated by tools/generate_art.py - do not edit by hand.",
        "#",
        "# Equipment designer layout for astartes_wargear.  The game finds this",
        '# window by name ("equipment_designer_" + archetype) and inserts it into',
        "# the designer preview.  Inside module_slots, each slot window shows the",
        "# child named after the fitted module's category, and the",
        '# "<slot>@highlight" child when the slot is hovered.',
        "",
        "guiTypes = {",
        "\tcontainerWindowType = {",
        '\t\tname = "equipment_designer_astartes_wargear"',
        "\t\t# NOTE: keep aligned with the window \"equipment_modules\" in tank_designer_view.gui",
        "\t\tposition = { x=0 y=0 }",
        f"\t\tsize = {{ width={BP_W} height={BP_H} }}",
        "",
    ]
    out += icon("equipment_image_overlay", parts["frame"][0], parts["frame"][1], 2)
    out += ["", "\t\tcontainerWindowType = {",
            '\t\t\tname = "module_slots"',
            "\t\t\tposition = { x=0 y=0 }",
            "\t\t\tsize = { width=100% height=100% }", ""]
    for s in slots:
        out += s
        out.append("")
    out += ["\t\t}", "\t}", "}"]
    path = os.path.join(ROOT, "interface", "equipmentdesigner", "tanks", "goys40k_astartes_wargear.gui")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
