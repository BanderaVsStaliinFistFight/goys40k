"""Imperial Cult interface art (shared by tools/generate_art.py and
tools/build_official_art.py).

The window chrome (frames, bars, buttons, panel) is drawn here.  The pictures
inside it (mission and decision icons, national spirits, banner, news event)
are passed in by the caller: procedural glyphs for the public repository,
official artwork for the personal build.  The Imperium's flag (a gold
double-headed eagle on red) and the Necron Dynasty's art are drawn here; the
personal build can pass a picture of the flag as "flag_image".

build(mod_root, pictures) writes the textures and interface/goys40k_imperial_cult.gfx.
`pictures` maps a purpose (see PURPOSES) to (RGBA image, mode) where mode is
"contain" (cut-out or emblem, keep everything) or "cover" (painting, crop to fill).
"""

import math
import os
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

GFX_DIR = "gfx/interface/goys40k/imperial_cult"
GOLD = (214, 170, 72, 255)
GOLD_LIGHT = (255, 224, 150, 255)
GOLD_DARK = (120, 88, 30, 255)
CRIMSON = (118, 18, 22, 255)
CRIMSON_DARK = (52, 8, 12, 255)
IRON = (52, 54, 60, 255)
INK = (14, 12, 16, 255)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_imperial_cult as spec  # noqa: E402  (the missions, decisions, Chapters... lists)
import build_imperial_laws as laws_spec  # noqa: E402  (the tabs of the Imperial Laws)

MISSIONS = [m["id"] for m in spec.MISSIONS]
DECISIONS = [d["id"] for d in spec.DECISIONS]
CHAPTERS = [c["id"] for c in spec.CHAPTERS]
ROLES = [r["id"] for r in spec.ROLES]
HIGH_LORDS = [h["id"] for h in spec.HIGH_LORDS]
CHAPTER_UNITS = [u["id"] for c in spec.CHAPTERS for u in c["units"]]
PURPOSES = ([f"m_{m}" for m in MISSIONS] + [f"d_{d}" for d in DECISIONS] +
            [f"ch_{c}" for c in CHAPTERS] + [f"role_{r}" for r in ROLES] + [f"hl_{h}" for h in HIGH_LORDS] +
            [f"unit_{u}" for u in CHAPTER_UNITS] +
            ["declare", "idea_cult", "idea_sororitas", "idea_imperium", "idea_eternal", "idea_command",
             "idea_traditions", "banner", "category", "command_banner", "news", "fealty", "project",
             "primarch", "primarch_banner"] +
            [f"law_{t['id']}" for t in laws_spec.TABS])


def chapter_mission_picture(chapter, m):
    """(purpose, honours badge) of a Chapter mission icon: the battalion it unlocks, the Primarch,
    the battalion it honours (with a badge) or the Chapter emblem."""
    rewards = m["rewards"]
    for rw in rewards:
        if rw[0] == "unit":
            return f"unit_{rw[1]}", False
    if any(rw[0] == "primarch_skill" for rw in rewards):
        return f"primarch_{chapter['id']}", False
    for rw in rewards:
        if rw[0] == "unit_bonus":
            return f"unit_{rw[1]}", True
    return f"ch_{chapter['id']}", False

# the special project drawn here (generate_art.py skips it)
PROJECTS = ["sp_astartes_lectitio_divinitatus"]
COSMETIC_TAG = "GOYS40K_IMPERIUM"
SS = 4


def font(size, serif=True):
    paths = (["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
              "C:/Windows/Fonts/timesbd.ttf"] if serif else
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"])
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def fit(img, w, h, mode="contain", pad=0):
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bw, bh = max(1, w - 2 * pad), max(1, h - 2 * pad)
    if mode == "cover":
        s = max(bw / img.width, bh / img.height)
    else:
        s = min(bw / img.width, bh / img.height)
    r = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.Resampling.LANCZOS)
    if mode == "cover":
        x, y = (r.width - bw) // 2, (r.height - bh) // 2
        r = r.crop((x, y, x + bw, y + bh))
        out.alpha_composite(r, (pad, pad))
    else:
        out.alpha_composite(r, (pad + (bw - r.width) // 2, pad + (bh - r.height) // 2))
    return out


def rounded_mask(w, h, r):
    m = Image.new("L", (w * SS, h * SS), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * SS - 1, h * SS - 1], radius=r * SS, fill=255)
    return m.resize((w, h), Image.Resampling.LANCZOS)


def clip(img, mask):
    a = np.asarray(img.getchannel("A")).astype(np.float32) * (np.asarray(mask).astype(np.float32) / 255)
    img = img.copy()
    img.putalpha(Image.fromarray(a.astype(np.uint8)))
    return img


def radial(w, h, inner, outer, power=1.6):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    t = np.clip(d, 0, 1) ** power
    a = np.array(inner, np.float32)[None, None] * (1 - t[..., None]) + np.array(outer, np.float32)[None, None] * t[..., None]
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def vgrad(w, h, top, bottom):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    a = np.array(top, np.float32) * (1 - t) + np.array(bottom, np.float32) * t
    return Image.fromarray(np.repeat(a, w, axis=1).astype(np.uint8), "RGBA")


def darken(img, f):
    a = np.asarray(img).astype(np.float32)
    a[..., :3] *= f
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")


def glow(img, radius, color):
    a = img.getchannel("A").filter(ImageFilter.GaussianBlur(radius))
    g = Image.new("RGBA", img.size, color)
    g.putalpha(a.point(lambda v: min(255, int(v * 1.6))))
    return g


def picture_plate(pic, w, h, r, bg_inner=(58, 30, 30, 255), bg_outer=(16, 10, 12, 255), pad=None):
    """A picture on a dark rounded plate (no rim)."""
    img, mode = pic
    plate = radial(w, h, bg_inner, bg_outer)
    if mode == "cover":
        plate.alpha_composite(fit(img, w, h, "cover"))
        plate.alpha_composite(vignette(w, h))
    else:
        p = pad if pad is not None else max(2, w // 10)
        art = fit(img, w, h, "contain", pad=p)
        plate.alpha_composite(glow(art, max(1, w // 24), (0, 0, 0, 200)))
        plate.alpha_composite(art)
    return clip(plate, rounded_mask(w, h, r))


def vignette(w, h, strength=150):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 3] = (np.clip((d - 0.45) / 0.55, 0, 1) ** 1.5 * strength).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def rim(img, r, color=GOLD, width=2, inner=(0, 0, 0, 160)):
    w, h = img.size
    layer = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([0, 0, w * SS - 1, h * SS - 1], radius=r * SS, outline=color, width=width * SS)
    if inner:
        o = width * SS
        d.rounded_rectangle([o, o, w * SS - 1 - o, h * SS - 1 - o], radius=max(1, r - width) * SS,
                            outline=inner, width=SS)
    out = img.copy()
    out.alpha_composite(layer.resize((w, h), Image.Resampling.LANCZOS))
    return out


def framed(pic, w, h, r=None, border=GOLD, width=2, **kw):
    r = r if r is not None else max(3, min(w, h) // 8)
    return rim(picture_plate(pic, w, h, r, **kw), r, border, width)


# --------------------------------------------------------------------------
# chrome
# --------------------------------------------------------------------------

def mission_frame(state):
    w = h = 72
    big = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    R = 10 * SS
    col = {"locked": ((40, 40, 44, 255), (70, 70, 76, 255)),
           "open": ((70, 72, 80, 255), (170, 172, 182, 255)),
           "ready": ((110, 70, 16, 255), (255, 214, 110, 255)),
           "done": ((120, 88, 30, 255), (236, 196, 100, 255))}[state]
    d.rounded_rectangle([0, 0, w * SS - 1, h * SS - 1], radius=R, fill=col[0])
    d.rounded_rectangle([2 * SS, 2 * SS, w * SS - 1 - 2 * SS, h * SS - 1 - 2 * SS], radius=R - 2 * SS,
                        outline=col[1], width=int(1.5 * SS))
    if state in ("done", "ready"):
        # corner studs
        for cx, cy in ((5, 5), (67, 5), (5, 67), (67, 67)):
            d.ellipse([(cx - 2.6) * SS, (cy - 2.6) * SS, (cx + 2.6) * SS, (cy + 2.6) * SS],
                      fill=GOLD_LIGHT if state == "ready" else GOLD, outline=(60, 40, 10, 255), width=SS)
    img = big.resize((w, h), Image.Resampling.LANCZOS)
    if state == "ready":
        g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(g).rounded_rectangle([1, 1, w - 2, h - 2], radius=10, outline=(255, 220, 120, 255), width=3)
        img = Image.alpha_composite(g.filter(ImageFilter.GaussianBlur(2.5)), img)
    return img


def tick():
    w = 26
    big = Image.new("RGBA", (w * SS, w * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.ellipse([SS, SS, (w - 1) * SS, (w - 1) * SS], fill=(40, 30, 10, 255))
    d.ellipse([2 * SS, 2 * SS, (w - 2) * SS, (w - 2) * SS], fill=GOLD, outline=(80, 56, 16, 255), width=SS)
    d.line([(7 * SS, 13 * SS), (11 * SS, 18 * SS), (19 * SS, 8 * SS)], fill=(30, 90, 30, 255), width=3 * SS,
           joint="curve")
    return big.resize((w, w), Image.Resampling.LANCZOS)


def link(on):
    w, h = 6, 20
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], fill=(20, 16, 10, 200))
    d.rectangle([1, 0, w - 2, h - 1], fill=GOLD if on else (80, 80, 86, 255))
    d.line([(2, 0), (2, h - 1)], fill=GOLD_LIGHT if on else (120, 120, 126, 255))
    return img


def separator(w=952):
    a = np.zeros((4, w, 4), np.float32)
    x = np.linspace(-1, 1, w)
    fade = np.clip((1 - np.abs(x)) * 4, 0, 1)
    for y, (c, al) in enumerate(((GOLD_DARK, 0.8), (GOLD_LIGHT, 1.0), (GOLD, 1.0), (INK, 0.6))):
        a[y, :, :3] = c[:3]
        a[y, :, 3] = 255 * al * fade
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def window_bg():
    """192 x 192 cornered tile (borderSize 48): iron frame, gold trim, dark centre."""
    n = 192
    big = Image.new("RGBA", (n * SS, n * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    s = SS
    d.rectangle([0, 0, n * s - 1, n * s - 1], fill=(18, 16, 20, 248))
    d.rectangle([0, 0, n * s - 1, n * s - 1], outline=(8, 6, 8, 255), width=2 * s)
    d.rectangle([3 * s, 3 * s, n * s - 1 - 3 * s, n * s - 1 - 3 * s], outline=(64, 58, 52, 255), width=3 * s)
    d.rectangle([7 * s, 7 * s, n * s - 1 - 7 * s, n * s - 1 - 7 * s], outline=GOLD, width=2 * s)
    d.rectangle([11 * s, 11 * s, n * s - 1 - 11 * s, n * s - 1 - 11 * s], outline=GOLD_DARK, width=s)
    for cx, cy in ((7, 7), (n - 8, 7), (7, n - 8), (n - 8, n - 8)):
        pts = [(cx * s, (cy - 7) * s), ((cx + 7) * s, cy * s), (cx * s, (cy + 7) * s), ((cx - 7) * s, cy * s)]
        d.polygon(pts, fill=GOLD, outline=(60, 40, 10, 255))
        d.ellipse([(cx - 2) * s, (cy - 2) * s, (cx + 2) * s, (cy + 2) * s], fill=CRIMSON)
    return big.resize((n, n), Image.Resampling.LANCZOS)


def devotion_bar(w=420, h=20, frames=21):
    strip = Image.new("RGBA", (w * frames, h), (0, 0, 0, 0))
    for f in range(frames):
        big = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(big)
        r = h * SS // 2
        d.rounded_rectangle([0, 0, w * SS - 1, h * SS - 1], radius=r, fill=(10, 8, 10, 255), outline=GOLD_DARK,
                            width=SS)
        frac = f / (frames - 1)
        if frac > 0:
            fw = max(h * SS, int((w * SS - 6 * SS) * frac))
            fill = vgrad(fw, h * SS - 6 * SS, (255, 210, 110, 255), (150, 30, 20, 255))
            mask = Image.new("L", fill.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, fill.width - 1, fill.height - 1],
                                                   radius=(h * SS - 6 * SS) // 2, fill=255)
            big.paste(fill, (3 * SS, 3 * SS), mask)
        for q in (0.25, 0.5, 0.75):
            x = int(w * SS * q)
            d.line([(x, 3 * SS), (x, h * SS - 3 * SS)], fill=(0, 0, 0, 150), width=SS)
        d.rounded_rectangle([SS, SS, w * SS - 1 - SS, h * SS - 1 - SS], radius=r - SS, outline=GOLD, width=SS)
        strip.alpha_composite(big.resize((w, h), Image.Resampling.LANCZOS), (f * w, 0))
    return strip


def plate_button(w, h, fill_top, fill_bottom, border, inner):
    big = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    g = vgrad(w * SS, h * SS, fill_top, fill_bottom)
    m = Image.new("L", (w * SS, h * SS), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * SS - 1, h * SS - 1], radius=6 * SS, fill=255)
    big.paste(g, (0, 0), m)
    d = ImageDraw.Draw(big)
    d.rounded_rectangle([0, 0, w * SS - 1, h * SS - 1], radius=6 * SS, outline=(6, 4, 4, 255), width=SS)
    d.rounded_rectangle([SS, SS, w * SS - 1 - SS, h * SS - 1 - SS], radius=5 * SS, outline=border,
                        width=int(1.5 * SS))
    d.rounded_rectangle([4 * SS, 4 * SS, w * SS - 1 - 4 * SS, h * SS - 1 - 4 * SS], radius=3 * SS,
                        outline=inner, width=SS)
    return big.resize((w, h), Image.Resampling.LANCZOS)


def tab(on):
    if on:
        return plate_button(180, 32, (150, 30, 30, 255), (70, 10, 14, 255), GOLD, (255, 220, 140, 120))
    return plate_button(180, 32, (52, 54, 62, 255), (24, 24, 30, 255), (110, 100, 80, 255), (255, 255, 255, 30))


def law_tab(on, w=216, h=58):
    """A tab of the Imperial Laws window (the picture and name are drawn over it)."""
    if on:
        return plate_button(w, h, (150, 30, 30, 255), (70, 10, 14, 255), GOLD, (255, 220, 140, 120))
    return plate_button(w, h, (52, 54, 62, 255), (24, 24, 30, 255), (110, 100, 80, 255), (255, 255, 255, 30))


def law_panel(w, h, r=8):
    """A law card or a version row of the Imperial Laws window."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img.paste(vgrad(w, h, (40, 34, 36, 235), (18, 14, 16, 235)), (0, 0), rounded_mask(w, h, r))
    return rim(img, r, (130, 104, 50, 255), 2)


def declare_button():
    img = plate_button(380, 44, (170, 34, 30, 255), (66, 8, 12, 255), GOLD_LIGHT, (255, 220, 140, 160))
    d = ImageDraw.Draw(img)
    for x in (14, 366):
        d.polygon([(x, 14), (x + 7, 22), (x, 30), (x - 7, 22)], fill=GOLD, outline=(60, 40, 10, 255))
    return img


def row_bg(w=952, h=34):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    g = vgrad(w, h, (34, 28, 30, 230), (18, 14, 16, 230))
    m = rounded_mask(w, h, 4)
    img.paste(g, (0, 0), m)
    return rim(img, 4, (110, 86, 40, 255), 1, inner=None)


def command_button():
    return plate_button(180, 32, (64, 66, 74, 255), (28, 28, 34, 255), GOLD, (255, 220, 140, 70))


def chapter_card(state, w=230, h=192):
    """Chapter tab card: normal, chosen (gold glow) or dim (another Chapter was chosen)."""
    top, bottom, border = {"card": ((40, 34, 36, 235), (18, 14, 16, 235), (130, 104, 50, 255)),
                           "card_chosen": ((90, 60, 20, 240), (30, 18, 10, 240), GOLD_LIGHT),
                           "card_dim": ((22, 20, 22, 235), (12, 10, 12, 235), (70, 66, 60, 255))}[state]
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img.paste(vgrad(w, h, top, bottom), (0, 0), rounded_mask(w, h, 8))
    img = rim(img, 8, border, 2)
    if state == "card_chosen":
        g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(g).rounded_rectangle([2, 2, w - 3, h - 3], radius=8, outline=(255, 220, 120, 255), width=3)
        img = Image.alpha_composite(img, g.filter(ImageFilter.GaussianBlur(2)))
    return img


def laurel_wreath(w, h, cy_frac=0.47):
    """A golden laurel wreath (transparent), centred at cy_frac of the height."""
    big = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    cx, cy, r = w * SS / 2, h * SS * cy_frac, min(w, h) * SS * 0.40
    for side in (-1, 1):   # two branches of leaves from the bottom up to the top
        for k in range(11):
            a = math.radians(105 + k * 16) if side < 0 else math.radians(75 - k * 16)
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            leaf = (r * 0.17, r * 0.075)
            t = a + math.pi / 2 * side
            pts = [(x + math.cos(t) * leaf[0] * s_ - math.sin(t) * leaf[1] * q, y + math.sin(t) * leaf[0] * s_ + math.cos(t) * leaf[1] * q)
                   for s_, q in ((-1, 0), (0, 1), (1, 0), (0, -1))]
            d.polygon(pts, fill=GOLD, outline=GOLD_DARK)
    d.line([(cx - r * 0.3, cy + r * 1.02), (cx + r * 0.3, cy + r * 1.02)], fill=CRIMSON, width=int(3 * SS))
    return big.resize((w, h), Image.Resampling.LANCZOS)


def _wreathed(pic, w, h):
    """(emblem image, position) of a Chapter picture sized to sit inside the wreath."""
    img, mode = pic
    emblem = fit(img, int(w * 0.6), int(w * 0.6), "contain" if mode != "cover" else "cover")
    if mode == "cover":
        emblem = clip(emblem, rounded_mask(emblem.width, emblem.height, emblem.width // 2))
    return emblem, ((w - emblem.width) // 2, int(h * 0.47 - emblem.height / 2))


def laurel_emblem(pic, size=256):
    """The Primarch's emblem: the Chapter symbol in a golden laurel wreath, on a transparent
    background (unit counters of the Primarch's hero battalion)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    emblem, xy = _wreathed(pic, size, size)
    img.alpha_composite(glow(emblem, max(1, size // 50), (0, 0, 0, 200)), xy)
    img.alpha_composite(emblem, xy)
    img.alpha_composite(laurel_wreath(size, size))
    return img.crop(img.getchannel("A").getbbox() or (0, 0, size, size))


def laurel_portrait(pic, w=156, h=210):
    """Our Primarch: the Chapter symbol inside a golden laurel wreath, on a dark plate.  (The game
    can't show a general's own portrait in a scripted window, and the Primarch is our general,
    not the canon one.)"""
    base = radial(w, h, (58, 30, 30, 255), (16, 10, 12, 255))
    emblem, xy = _wreathed(pic, w, h)
    base.alpha_composite(glow(emblem, 3, (0, 0, 0, 200)), xy)
    base.alpha_composite(emblem, xy)
    base.alpha_composite(laurel_wreath(w, h))
    base.alpha_composite(vignette(w, h, 90))
    return rim(clip(base, rounded_mask(w, h, 6)), 6, GOLD_LIGHT, 2)


def honours_badge(img):
    """A small gold star roundel in the lower right corner (missions that honour a battalion)."""
    w = 22
    big = Image.new("RGBA", (w * SS, w * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.ellipse([SS, SS, (w - 1) * SS, (w - 1) * SS], fill=(40, 26, 8, 255))
    d.ellipse([2 * SS, 2 * SS, (w - 2) * SS, (w - 2) * SS], fill=GOLD, outline=(80, 56, 16, 255), width=SS)
    c, r1, r2 = w * SS / 2, 7.5 * SS, 3.2 * SS
    pts = [(c + (r1 if k % 2 == 0 else r2) * math.sin(k * math.pi / 5),
            c - (r1 if k % 2 == 0 else r2) * math.cos(k * math.pi / 5)) for k in range(10)]
    d.polygon(pts, fill=GOLD_LIGHT, outline=(90, 60, 14, 255))
    out = img.copy()
    out.alpha_composite(big.resize((w, w), Image.Resampling.LANCZOS), (img.width - w - 1, img.height - w - 1))
    return out


def trait_icon(pic, w=23, h=33):
    """General trait icon (the game's trait icons are 23 x 33)."""
    return framed(pic, w, h, r=3, width=1, pad=1)


def portrait(pic, w, h):
    """Leader-style portrait: the picture fills the frame."""
    img, mode = pic
    base = Image.new("RGBA", (w, h), (16, 12, 12, 255))
    base.alpha_composite(fit(img, w, h, "cover" if mode == "cover" else "contain"))
    return base


def primarch_portrait(pic, w=156, h=210):
    """Large portrait of the Primarch window, with a gold rim."""
    img, mode = pic
    base = radial(w, h, (58, 30, 30, 255), (16, 10, 12, 255))
    base.alpha_composite(fit(img, w, h, "cover" if mode == "cover" else "contain", pad=0 if mode == "cover" else 8))
    base.alpha_composite(vignette(w, h, 110))
    return rim(clip(base, rounded_mask(w, h, 6)), 6, GOLD_LIGHT, 2)


def advisor_portrait(pic, w=65, h=67):
    """Advisor (small) portrait: the upper middle of the large portrait."""
    large = portrait(pic, 156, 210)
    face = large.crop((18, 0, 138, 124))
    return rim(face.resize((w, h), Image.Resampling.LANCZOS), 3, GOLD_DARK, 1, inner=None)


# --------------------------------------------------------------------------
# pictures
# --------------------------------------------------------------------------

def banner(pic, w=976, h=112):
    img, mode = pic
    base = vgrad(w, h, (70, 12, 16, 255), (20, 6, 8, 255))
    base.alpha_composite(fit(img, w, h, mode, pad=0 if mode == "cover" else 4))
    # darken the middle so the title stays readable
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = np.abs(xx - w / 2) / (w / 2)
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 3] = (np.clip(1 - dx * 1.4, 0, 1) * 150 + 40).astype(np.uint8)
    base.alpha_composite(Image.fromarray(a, "RGBA"))
    base.alpha_composite(vignette(w, h, 170))
    return rim(clip(base, rounded_mask(w, h, 6)), 6, GOLD, 2)


def category_banner(pic, w=254, h=72):
    img, mode = pic
    base = vgrad(w, h, (70, 12, 16, 255), (20, 6, 8, 255))
    base.alpha_composite(fit(img, w, h, mode, pad=0 if mode == "cover" else 3))
    base.alpha_composite(vgrad(w, h, (0, 0, 0, 0), (0, 0, 0, 220)))
    return rim(clip(base, rounded_mask(w, h, 5)), 5, GOLD, 2)


def news(pic, w=397, h=153):
    img, mode = pic
    base = vgrad(w, h, (60, 14, 14, 255), (12, 6, 8, 255))
    base.alpha_composite(fit(img, w, h, mode, pad=0 if mode == "cover" else 6))
    base.alpha_composite(vignette(w, h, 120))
    return base


IMPERIUM_RED = (158, 8, 8, 255)
IMPERIUM_GOLD = (186, 154, 72, 255)


def imperium_aquila(W=1920, H=1080):
    """The Imperium's flag: a flat gold double-headed eagle on a red field (drawn on a 1920 x 1080
    plan): two wings of seven feathers fanning from the shoulders with slanted, stepped tips, two
    heads looking outward, a body like a spearhead, a fanned tail and two taloned legs."""
    k = 2
    img = Image.new("RGBA", (W * k, H * k), IMPERIUM_RED)
    d = ImageDraw.Draw(img)
    gold, red = IMPERIUM_GOLD, IMPERIUM_RED
    sx, sy = W * k / 1920, H * k / 1080

    def P(x, y, side):
        return (sx * (960 + side * (x - 960)), sy * y)

    def poly(pts, side, fill=gold):
        d.polygon([P(x, y, side) for x, y in pts], fill=fill)

    for side in (1, -1):
        # wing: feathers between rays from the shoulder to the straight outer edge; each tip is cut
        # back along its lower ray, which steps the edge
        pv = np.array([1012.0, 520.0])
        e0, e1 = np.array([1524.0, 336.0]), np.array([1186.0, 606.0])
        n = 7
        for f in range(n):
            a = e0 + (e1 - e0) * (f / n) + (e1 - e0) / np.linalg.norm(e1 - e0) * 7
            b = e0 + (e1 - e0) * ((f + 1) / n) - (e1 - e0) / np.linalg.norm(e1 - e0) * 7
            ua, ub = (a - pv) / np.linalg.norm(a - pv), (b - pv) / np.linalg.norm(b - pv)
            back = 46 - 3 * f
            pts = [pv + ua * 96, a, b - ub * back, pv + ub * 96]
            if f == 0:                                   # the top feather runs level along the top
                pts = [(1068.0, 334.0), a, b - ub * back, pv + ub * 96]
            poly([tuple(p) for p in pts], side)
        # shoulder (the coverts)
        poly([(1000, 440), (1068, 334), (1150, 345), (1160, 420), (1120, 560), (1040, 600), (990, 560)], side)
        # a short thick neck rising from the body, the head looking outward with a hooked beak, outlined
        # in red against the wing
        lw = int(7 * sx)
        d.polygon([P(x, y, side) for x, y in ((954, 462), (992, 476), (1036, 420), (998, 376))],
                  fill=gold, outline=red, width=lw)
        cx = P(1012, 398, side)[0]
        d.ellipse([cx - 36 * sx, 362 * sy, cx + 36 * sx, 434 * sy], fill=gold, outline=red, width=lw)
        d.polygon([P(x, y, side) for x, y in ((1040, 380), (1094, 394), (1086, 416), (1064, 432), (1066, 412),
                                              (1042, 414))], fill=gold, outline=red, width=lw)
        bx0, bx1 = sorted((P(1034, 384, side)[0], P(1046, 384, side)[0]))
        d.rectangle([bx0, 384 * sy, bx1, 412 * sy], fill=gold)                          # beak joins the head
        ex = P(1020, 390, side)[0]
        d.ellipse([ex - 7 * sx, 383 * sy, ex + 7 * sx, 397 * sy], fill=red)
        # leg and talons
        poly([(1006, 612), (1036, 616), (1062, 650), (1086, 664), (1084, 690), (1070, 676), (1076, 712),
              (1084, 742), (1052, 746), (1062, 722), (1046, 700), (1040, 724), (1024, 716), (1032, 690),
              (1012, 664)], side)
    # body: a spearhead pointing up between the necks, with a red line round it
    body = [(960, 428), (1032, 612), (888, 612)]
    d.polygon([P(x, y, 1) for x, y in body], fill=gold, outline=red, width=int(7 * sx))
    # tail: feathers fanned below the body
    tail = [(892, 616), (1028, 616), (1000, 690), (962, 742), (922, 690)]
    poly(tail, 1)
    for x in (930, 950, 970, 990):
        d.line([P(x, 622, 1), P(962 + (x - 960) * 0.35, 724, 1)], fill=red, width=int(6 * sx))
    return img.resize((W, H), Image.Resampling.LANCZOS)


def imperium_flag(w, h, image=None):
    """The Imperium's flag at w x h: the given picture cropped to the flag's shape, else the drawn one."""
    if image is None:
        image = imperium_aquila(max(w * 8, 656), max(h * 8, 416))
    img = image.convert("RGBA")
    scale = max(w / img.width, h / img.height)
    img = img.resize((max(w, round(img.width * scale)), max(h, round(img.height * scale))), Image.Resampling.LANCZOS)
    x0, y0 = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x0, y0, x0 + w, y0 + h))  # 32-bit RGBA, like the base game flags


# --------------------------------------------------------------------------
# the Necron Dynasty (flag, news picture, leader portrait, national spirits)
# --------------------------------------------------------------------------

NECRON_GREEN = (60, 235, 120, 255)
NECRON_DARK = (8, 14, 12, 255)


def necron_glyph(size=256, color=NECRON_GREEN, glow_radius=None):
    """A Necron dynasty sigil: a ring over a staff, a crossbar, two wings sweeping down and a crescent
    below, glowing."""
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = max(2, s // 22)
    d.ellipse([s * 0.38, s * 0.06, s * 0.62, s * 0.30], outline=color, width=w)                # ring
    d.line([(s * 0.5, s * 0.30), (s * 0.5, s * 0.86)], fill=color, width=w)                    # staff
    d.line([(s * 0.24, s * 0.40), (s * 0.76, s * 0.40)], fill=color, width=w)                  # crossbar
    for sd in (-1, 1):                                                                          # wings
        d.line([(s * 0.5 + sd * s * 0.06, s * 0.48), (s * 0.5 + sd * s * 0.36, s * 0.62),
                (s * 0.5 + sd * s * 0.40, s * 0.80)], fill=color, width=w, joint="curve")
        d.line([(s * 0.5 + sd * s * 0.06, s * 0.58), (s * 0.5 + sd * s * 0.24, s * 0.68),
                (s * 0.5 + sd * s * 0.26, s * 0.80)], fill=color, width=w, joint="curve")
    d.arc([s * 0.30, s * 0.66, s * 0.70, s * 0.96], 20, 160, fill=color, width=w)               # crescent
    d.ellipse([s * 0.47, s * 0.15, s * 0.53, s * 0.21], fill=color)                             # the eye in the ring
    halo = img.filter(ImageFilter.GaussianBlur(glow_radius or s / 28))
    out = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out.alpha_composite(halo)
    out.alpha_composite(halo)
    out.alpha_composite(img)
    return out


def necron_flag(w, h, emblem=None):
    """The Necron Dynasty's flag: the green sigil (or the given emblem picture) on a black field with a
    thin green border."""
    k = 8 if w >= 20 else 16
    W, H = w * k, h * k
    img = vgrad(W, H, (16, 30, 22, 255), (4, 8, 6, 255))
    d = ImageDraw.Draw(img)
    if w >= 20:
        b = max(2, H // 26)
        d.rectangle([b, b, W - 1 - b, H - 1 - b], outline=(30, 140, 70, 255), width=max(1, H // 60))
    if emblem is None:
        g = necron_glyph(int(H * 0.9))
    else:                                   # the emblem, glowing
        e = fit(emblem, int(W * 0.8), int(H * 0.84))
        g = Image.new("RGBA", e.size, (0, 0, 0, 0))
        halo = e.filter(ImageFilter.GaussianBlur(max(2, H / 40)))
        for layer in (halo, halo, e):
            g.alpha_composite(layer)
    img.alpha_composite(g, ((W - g.width) // 2, (H - g.height) // 2))
    return img.resize((w, h), Image.Resampling.LANCZOS)


def necron_scene(w=794, h=306):
    """The tomb world wakes: a night sky, a pyramid on the horizon pouring green light into the sky,
    ranks of glowing eyes in the dark below, the dynasty's sigil above."""
    img = vgrad(w, h, (6, 14, 12, 255), (18, 34, 26, 255))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(3)
    for _ in range(160):                                                         # stars
        x, y = rng.uniform(0, w), rng.uniform(0, h * 0.55)
        d.point((x, y), fill=(160, 220, 190, int(rng.uniform(60, 200))))
    beam = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam)
    bd.polygon([(w * 0.47, h * 0.42), (w * 0.53, h * 0.42), (w * 0.6, 0), (w * 0.4, 0)], fill=(80, 255, 140, 90))
    img.alpha_composite(beam.filter(ImageFilter.GaussianBlur(12)))
    d.polygon([(w * 0.28, h * 0.78), (w * 0.5, h * 0.40), (w * 0.72, h * 0.78)], fill=(34, 50, 42, 255),
              outline=(60, 235, 120, 200))
    for t in np.linspace(0.15, 0.95, 6):                                         # glowing courses
        y = h * (0.40 + 0.38 * t)
        half = w * 0.22 * t
        d.line([(w * 0.5 - half, y), (w * 0.5 + half, y)], fill=(60, 235, 120, 150), width=1)
    d.polygon([(0, h), (0, h * 0.78), (w, h * 0.74), (w, h)], fill=(8, 12, 10, 255))
    eyes = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ed = ImageDraw.Draw(eyes)
    for row in range(3):                                                         # the legions
        for i in range(34):
            x = 14 + i * (w - 28) / 33 + (row % 2) * 9
            y = h * (0.83 + row * 0.055)
            for dx in (-2.5, 2.5):
                ed.ellipse([x + dx - 1.3, y - 1.1, x + dx + 1.3, y + 1.1], fill=(90, 255, 150, 230))
    img.alpha_composite(eyes.filter(ImageFilter.GaussianBlur(1.6)))
    img.alpha_composite(eyes)
    g = necron_glyph(int(h * 0.36))
    img.alpha_composite(g, (int(w * 0.5 - g.width / 2), int(h * 0.02)))
    return img


def necron_overlord(w=312, h=420):
    """The Phaeron: a metal skull face with green eyes under a striped headdress."""
    img = vgrad(w, h, (20, 34, 28, 255), (4, 8, 6, 255))
    d = ImageDraw.Draw(img)
    cx = w / 2
    d.polygon([(cx - w * 0.42, h * 0.95), (cx - w * 0.30, h * 0.30), (cx + w * 0.30, h * 0.30),
               (cx + w * 0.42, h * 0.95)], fill=(26, 30, 30, 255))                           # headdress
    for i in range(7):
        y = h * (0.40 + i * 0.075)
        d.line([(cx - w * 0.33 - i * 3, y), (cx - w * 0.2, y)], fill=(170, 140, 60, 255), width=5)
        d.line([(cx + w * 0.2, y), (cx + w * 0.33 + i * 3, y)], fill=(170, 140, 60, 255), width=5)
    d.ellipse([cx - w * 0.2, h * 0.24, cx + w * 0.2, h * 0.62], fill=(120, 126, 128, 255))   # skull
    d.polygon([(cx - w * 0.14, h * 0.56), (cx + w * 0.14, h * 0.56), (cx + w * 0.09, h * 0.78),
               (cx - w * 0.09, h * 0.78)], fill=(104, 110, 112, 255))                         # jaw
    for i in range(5):
        x = cx - w * 0.07 + i * w * 0.035
        d.line([(x, h * 0.62), (x, h * 0.74)], fill=(50, 54, 56, 255), width=2)
    d.polygon([(cx - w * 0.2, h * 0.24), (cx + w * 0.2, h * 0.24), (cx + w * 0.26, h * 0.16),
               (cx - w * 0.26, h * 0.16)], fill=(170, 140, 60, 255))                          # crown band
    eyes = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ed = ImageDraw.Draw(eyes)
    for sd in (-1, 1):
        ed.polygon([(cx + sd * w * 0.04, h * 0.40), (cx + sd * w * 0.15, h * 0.37), (cx + sd * w * 0.14, h * 0.45),
                    (cx + sd * w * 0.05, h * 0.46)], fill=(70, 255, 140, 255))
    ed.ellipse([cx - 7, h * 0.2 - 7, cx + 7, h * 0.2 + 7], fill=(70, 255, 140, 255))           # gem
    img.alpha_composite(eyes.filter(ImageFilter.GaussianBlur(5)))
    img.alpha_composite(eyes)
    return img


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------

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


BUTTON = "gfx/FX/buttonstate.lua"
# Colour of the invisible buttons laid over the tabs: the game only takes clicks where a button's
# texture is not fully transparent, so they get the faintest alpha.
HIT = (0, 0, 0, 2)


def build(mod_root, pictures):
    missing = [p for p in PURPOSES if p not in pictures]
    if missing:
        raise SystemExit("cult_art: no picture for " + ", ".join(missing))
    pictures = dict(pictures)
    for c in CHAPTERS:   # our Primarch: the Chapter symbol in a laurel wreath
        pictures[f"primarch_{c}"] = (laurel_portrait(pictures[f"ch_{c}"], 256, 256), "contain")
    entries = []  # (kind, name, rel, extra lines)

    def sprite(name, img, rel, frames=1, kind="spriteType", effect=None, extra=()):
        path = f"{GFX_DIR}/{rel}.dds"
        save_dds(img, os.path.join(mod_root, path))
        lines = []
        if frames > 1:
            lines.append(f"noOfFrames = {frames}")
        if effect:
            lines.append(f'effectFile = "{effect}"')
        lines += list(extra)
        entries.append((kind, name, path, lines))

    sprite("GFX_goys40k_cult_window_bg", window_bg(), "window_bg", kind="corneredTileSpriteType",
           extra=("size = { x = 192 y = 192 }", "borderSize = { x = 48 y = 48 }", "tilingCenter = yes"))
    sprite("GFX_goys40k_cult_banner", banner(pictures["banner"]), "banner")
    sprite("GFX_goys40k_cult_category_banner", category_banner(pictures["category"]), "category_banner")
    sprite("GFX_goys40k_cult_devotion_bar", devotion_bar(), "devotion_bar", frames=21)
    # Tabs: an icon whose image switches between these two, under a transparent button.
    sprite("GFX_goys40k_cult_tab_on", tab(True), "tab_on")
    sprite("GFX_goys40k_cult_tab_off", tab(False), "tab_off")
    # (invisible but not fully transparent: the game only takes clicks where a button's texture has alpha)
    sprite("GFX_goys40k_cult_tab_hit", Image.new("RGBA", (180, 32), HIT), "tab_hit",
           kind="textSpriteType", effect=BUTTON)
    sprite("GFX_goys40k_cult_blank", Image.new("RGBA", (4, 4), (0, 0, 0, 0)), "blank")
    sprite("GFX_goys40k_cult_declare_button", declare_button(), "declare_button", kind="textSpriteType",
           effect=BUTTON)
    sprite("GFX_goys40k_cult_separator", separator(), "separator")
    sprite("GFX_goys40k_cult_row_bg", row_bg(), "row_bg")
    sprite("GFX_goys40k_cult_tick", tick(), "tick")
    for on in (True, False):
        sprite(f"GFX_goys40k_cult_link_{'on' if on else 'off'}", link(on), f"link_{'on' if on else 'off'}")
    for state in ("locked", "open", "ready", "done"):
        sprite(f"GFX_goys40k_cult_mframe_{state}", mission_frame(state), f"mframe_{state}")
    for m in MISSIONS:
        sprite(f"GFX_goys40k_cult_m_{m}", framed(pictures[f"m_{m}"], 64, 64, r=8, border=(20, 14, 10, 255),
                                                 width=1), f"mission_{m}", effect=BUTTON)
    for dname in DECISIONS:
        sprite(f"GFX_goys40k_cult_d_{dname}", framed(pictures[f"d_{dname}"], 30, 30, r=4, width=1),
               f"decision_{dname}")
    sprite("GFX_goys40k_cult_declare_icon", framed(pictures["declare"], 48, 48, r=6, border=GOLD_LIGHT),
           "declare_icon")
    for key, name in (("idea_cult", "GFX_idea_goys40k_imperial_cult"),
                      ("idea_sororitas", "GFX_idea_goys40k_adepta_sororitas"),
                      ("idea_imperium", "GFX_idea_goys40k_imperium_of_mankind")):
        sprite(name, framed(pictures[key], 64, 64, r=8), name[4:].lower())
    sprite("GFX_news_event_goys40k_imperium", news(pictures["news"]), "news_imperium")
    sprite("GFX_idea_goys40k_imperium_eternal", framed(pictures["idea_eternal"], 64, 64, r=8),
           "idea_goys40k_imperium_eternal")
    sprite("GFX_report_event_goys40k_fealty", news(pictures["fealty"], 210, 176), "report_fealty")

    # Chapter tab
    for state in ("card", "card_chosen", "card_dim"):
        sprite(f"GFX_goys40k_chapter_{state}", chapter_card(state), f"chapter_{state}")
    for c in CHAPTERS:
        sprite(f"GFX_goys40k_chapter_{c}", framed(pictures[f"ch_{c}"], 64, 64, r=8, pad=3), f"chapter_{c}")
        sprite(f"GFX_idea_goys40k_chapter_{c}", framed(pictures[f"ch_{c}"], 64, 64, r=8, pad=3),
               f"idea_goys40k_chapter_{c}")

    # Chapter Command window and the general traits of its offices
    sprite("GFX_goys40k_cult_command_button", command_button(), "command_button", kind="textSpriteType",
           effect=BUTTON)
    sprite("GFX_goys40k_command_banner", banner(pictures["command_banner"], 976, 90), "command_banner")
    sprite("GFX_goys40k_command_row_bg", row_bg(476, spec.CMD_ROW - 4), "command_row_bg")
    sprite("GFX_goys40k_command_entry_bg", row_bg(440, 38), "command_entry_bg")
    sprite("GFX_idea_goys40k_chapter_command", framed(pictures["idea_command"], 64, 64, r=8),
           "idea_goys40k_chapter_command")
    for r in ROLES:
        sprite(f"GFX_goys40k_role_{r}", framed(pictures[f"role_{r}"], 64, 64, r=8), f"role_{r}")
        sprite(f"GFX_trait_goys40k_role_{r}", trait_icon(pictures[f"role_{r}"]), f"trait_role_{r}")

    # The Primarch window, its national modifier and events
    sprite("GFX_goys40k_primarch_banner", banner(pictures["primarch_banner"], 976, 90), "primarch_banner")
    sprite("GFX_goys40k_primarch_panel_bg", row_bg(476, 466), "primarch_panel_bg")
    sprite("GFX_goys40k_primarch_portrait_none", primarch_portrait(pictures["primarch"]), "primarch_portrait_none")
    sprite("GFX_idea_goys40k_primarch", framed(pictures["primarch"], 64, 64, r=8), "idea_goys40k_primarch")
    sprite("GFX_report_event_goys40k_primarch", news(pictures["primarch"], 210, 176), "report_primarch")

    # Chapter missions (Chapter tab once the Chapter is chosen), battalions and Primarchs
    sprite("GFX_goys40k_chapter_unit_bg", row_bg(spec.UNIT_BOX_W, spec.UNIT_BOX_H), "chapter_unit_bg")
    sprite("GFX_idea_goys40k_chapter_traditions", framed(pictures["idea_traditions"], 64, 64, r=8),
           "idea_goys40k_chapter_traditions")
    for c in spec.CHAPTERS:
        i = c["id"]
        sprite(f"GFX_goys40k_primarch_{i}", framed(pictures[f"primarch_{i}"], 64, 64, r=8, border=GOLD_LIGHT),
               f"chapter_missions/primarch_{i}")
        sprite(f"GFX_goys40k_primarch_portrait_{i}", laurel_portrait(pictures[f"ch_{i}"]),
               f"chapter_missions/primarch_portrait_{i}")
        sprite(f"GFX_trait_goys40k_primarch_{i}", trait_icon(pictures[f"ch_{i}"]),
               f"chapter_missions/trait_primarch_{i}")
        for u in c["units"]:
            sprite(f"GFX_goys40k_unit_{u['id']}", framed(pictures[f"unit_{u['id']}"], 64, 64, r=8),
                   f"chapter_missions/unit_{u['id']}")
        for n, m in enumerate(c["missions"], 1):
            purpose, badge = chapter_mission_picture(c, m)
            img = framed(pictures[purpose], 64, 64, r=8, border=(20, 14, 10, 255), width=1)
            sprite(f"GFX_goys40k_cm_{i}_{n}", honours_badge(img) if badge else img,
                   f"chapter_missions/mission_{i}_{n}", effect=BUTTON)

    # High Lords of Terra (advisors)
    for h in HIGH_LORDS:
        sprite(f"GFX_portrait_goys40k_hl_{h}", portrait(pictures[f"hl_{h}"], 156, 210), f"portrait_hl_{h}")
        sprite(f"GFX_idea_goys40k_hl_{h}", advisor_portrait(pictures[f"hl_{h}"]), f"advisor_hl_{h}")

    sprite("GFX_sp_astartes_lectitio_divinitatus",
           framed(pictures["project"], 161, 98, r=6, bg_inner=(40, 26, 24, 255)), "sp_lectitio_divinitatus")

    # The Imperial Laws window (tools/build_imperial_laws.py)
    sprite("GFX_goys40k_laws_tab_on", law_tab(True), "laws/tab_on")
    sprite("GFX_goys40k_laws_tab_off", law_tab(False), "laws/tab_off")
    sprite("GFX_goys40k_laws_tab_hit", Image.new("RGBA", (216, 58), HIT), "laws/tab_hit",
           kind="textSpriteType", effect=BUTTON)
    sprite("GFX_goys40k_laws_card", law_panel(720, 150), "laws/card")
    sprite("GFX_goys40k_laws_row", law_panel(720, 88, 6), "laws/row")
    for t in laws_spec.TABS:
        pic = pictures[f"law_{t['id']}"]
        sprite(f"GFX_goys40k_laws_tab_{t['id']}", framed(pic, 48, 48, r=6, width=1), f"laws/tab_{t['id']}")
        sprite(f"GFX_goys40k_laws_card_{t['id']}", framed(pic, 64, 64, r=8), f"laws/card_{t['id']}")
    sprite("GFX_idea_goys40k_imperial_laws", framed(pictures["law_arbites"], 64, 64, r=8),
           "idea_goys40k_imperial_laws")

    # The Necron Dynasty (common/scripted_effects/goys40k_necrons.txt): drawn here, unless the caller
    # passes pictures for "necron_news", "necron_leader", "necron_reanimation", "necron_legions" and
    # "necron_flag" (the flag's emblem)
    sprite("GFX_news_event_goys40k_necrons", news(pictures.get("necron_news", (necron_scene(), "cover"))),
           "news_necrons")
    sprite("GFX_portrait_goys40k_necron_overlord",
           portrait(pictures.get("necron_leader", (necron_overlord(), "cover")), 156, 210), "portrait_necron_overlord")
    for key in ("reanimation", "legions"):
        icon = vgrad(128, 128, (20, 40, 30, 255), (4, 8, 6, 255))
        icon.alpha_composite(necron_glyph(128))
        sprite(f"GFX_idea_goys40k_necron_{key}",
               framed(pictures.get(f"necron_{key}", (icon, "cover")), 64, 64, r=8, border=(40, 150, 80, 255)),
               f"idea_goys40k_necron_{key}")

    # Flags (TGA, the three sizes the game uses): the Imperium (cosmetic tag; a picture of the flag
    # can be passed as "flag_image") and the Necron Dynasty.
    image = pictures.get("flag_image", (None,))[0]
    for sub, (w, h) in (("", (82, 52)), ("medium/", (41, 26)), ("small/", (10, 7))):
        necron = pictures.get("necron_flag", (None,))[0]
        for tag, img in ((COSMETIC_TAG, imperium_flag(w, h, image)), ("NEC", necron_flag(w, h, necron))):
            p = os.path.join(mod_root, "gfx", "flags", sub, f"{tag}.tga")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            img.save(p, format="TGA")

    out = ["# Generated by tools/cult_art.py (via tools/generate_art.py) - do not edit by hand.", "",
           "spriteTypes = {"]
    for kind, name, path, lines in entries:
        out.append(f"\t{kind} = {{")
        out.append(f'\t\tname = "{name}"')
        out.append(f'\t\ttextureFile = "{path}"')
        out += [f"\t\t{line}" for line in lines]
        out.append("\t\tlegacy_lazy_load = no")
        out.append("\t}")
    out.append("}")
    with open(os.path.join(mod_root, "interface", "goys40k_imperial_cult.gfx"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(out) + "\n")
    return len(entries)
