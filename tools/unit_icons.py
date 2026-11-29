"""Unit counter textures (shared by the art tools).

HOI4 sub-unit icons come in two textures, each with two frames side by side:
  GFX_unit_<unit>_icon_medium        152 x 42  (2 frames of 76 x 42)
  GFX_unit_<unit>_icon_medium_white   60 x 12  (2 frames of 30 x 12, on the map)
Frame 1 is the pictorial icon, frame 2 the NATO symbol; the game picks one
depending on the player's counter setting.
"""

from PIL import Image, ImageDraw

SS = 4

# unit -> NATO symbol kind
UNIT_KINDS = {
    "space_marine": "infantry",
    "space_marine_mechanized": "mechanized",
    "space_marine_bikers": "motorized",
    "astartes_dreadnought_battalion": "walker",
    "astartes_land_raider_battalion": "armor",
    "imperial_knight_battalion": "walker",
    "titan_battalion": "walker",
}
# the special battalions of the Chapters (tools/chapter_content.py)
from chapter_content import CHAPTER_CONTENT, UNIT_BASES  # noqa: E402
for _cid, _content in CHAPTER_CONTENT.items():
    for _u in _content["units"]:
        UNIT_KINDS[_u["id"]] = UNIT_BASES[_u["base"]]["kind"]
    UNIT_KINDS[f"goys40k_hero_{_cid}"] = UNIT_BASES[_content["primarch"]["hero"]["base"]]["kind"]
HERO_UNITS = {f"goys40k_hero_{_cid}" for _cid in CHAPTER_CONTENT}   # the Primarchs: gold box with a star


def _nato(w, h, kind, small, hero=False):
    """NATO-style unit symbol: grey box (gold for a Primarch), black frame and the branch marking."""
    W_, H_ = w * SS, h * SS
    img = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if small:
        bx0, by0, bx1, by1 = int(W_ * 0.08), int(H_ * 0.04), int(W_ * 0.92), int(H_ * 0.92)
        lw = max(1, SS)
    else:
        bx0, by0, bx1, by1 = int(W_ * 0.2), int(H_ * 0.2), int(W_ * 0.82), int(H_ * 0.82)
        lw = 2 * SS
    # vertical grey gradient like the base game counters
    for y in range(by0, by1):
        t = (y - by0) / max(1, by1 - by0)
        g = int(232 - 60 * t)
        d.line([(bx0, y), (bx1, y)], fill=(255, int(214 - 40 * t), int(110 - 50 * t), 255) if hero else (g, g, g, 255))
    d.rectangle([bx0, by0, bx1, by1], outline=(0, 0, 0, 255), width=lw)
    ix0, iy0, ix1, iy1 = bx0 + lw, by0 + lw, bx1 - lw, by1 - lw
    line = max(1, lw // 2 + (0 if small else SS // 2))
    cx, cy = (ix0 + ix1) / 2, (iy0 + iy1) / 2
    oval = [ix0 + (ix1 - ix0) * 0.18, iy0 + (iy1 - iy0) * 0.22,
            ix1 - (ix1 - ix0) * 0.18, iy1 - (iy1 - iy0) * 0.22]
    if kind in ("infantry", "motorized", "mechanized"):
        d.line([(ix0, iy0), (ix1, iy1)], fill=(0, 0, 0, 255), width=line)
        d.line([(ix0, iy1), (ix1, iy0)], fill=(0, 0, 0, 255), width=line)
    if kind == "motorized":
        d.line([(cx, iy0), (cx, iy1)], fill=(0, 0, 0, 255), width=line)
    if kind in ("mechanized", "armor", "walker"):
        d.rounded_rectangle(oval, radius=(oval[3] - oval[1]) / 2, outline=(0, 0, 0, 255), width=line)
    if kind == "walker":
        # two legs under the armour oval
        for fx in (0.38, 0.62):
            x = ix0 + (ix1 - ix0) * fx
            d.line([(x, oval[3]), (x, iy1)], fill=(0, 0, 0, 255), width=line)
    # elite marker: a small gold bar on top of the box (Adeptus Astartes); a Primarch gets a star
    if hero and not small:
        import math
        r1, r2, sy = (by1 - by0) * 0.2, (by1 - by0) * 0.08, by0 - (by1 - by0) * 0.06
        pts = [(cx + (r1 if k % 2 == 0 else r2) * math.sin(k * math.pi / 5),
                sy - (r1 if k % 2 == 0 else r2) * math.cos(k * math.pi / 5)) for k in range(10)]
        d.polygon(pts, fill=(255, 224, 150, 255), outline=(0, 0, 0, 255))
    elif not small:
        d.rectangle([cx - (bx1 - bx0) * 0.16, by0 - 3 * SS, cx + (bx1 - bx0) * 0.16, by0 - SS],
                    fill=(214, 170, 72, 255))
    return img.resize((w, h), Image.Resampling.LANCZOS)


def _silhouette(picture, w, h, colour):
    """Single-colour version of a picture (on-map icons are light silhouettes)."""
    p = picture.copy()
    p.thumbnail((w, h), Image.Resampling.LANCZOS)
    alpha = p.getchannel("A")
    solid = Image.new("RGBA", p.size, colour)
    solid.putalpha(alpha)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.alpha_composite(solid, ((w - p.width) // 2, (h - p.height) // 2))
    return out


def counters(unit, picture):
    """(medium 152x42, small 60x12) textures for a unit.

    picture: RGBA image (transparent background) used for the pictorial frame.
    """
    kind = UNIT_KINDS[unit]
    medium = Image.new("RGBA", (152, 42), (0, 0, 0, 0))
    pic = picture.copy()
    pic.thumbnail((70, 38), Image.Resampling.LANCZOS)
    # soft dark outline so light art reads on any background
    shadow = Image.new("RGBA", pic.size, (0, 0, 0, 160))
    shadow.putalpha(pic.getchannel("A").point(lambda a: min(160, a)))
    ox, oy = (76 - pic.width) // 2, (42 - pic.height) // 2
    medium.alpha_composite(shadow, (ox + 1, oy + 1))
    medium.alpha_composite(pic, (ox, oy))
    medium.alpha_composite(_nato(76, 42, kind, small=False, hero=unit in HERO_UNITS), (76, 0))

    small = Image.new("RGBA", (60, 12), (0, 0, 0, 0))
    small.alpha_composite(_silhouette(picture, 28, 12, (235, 235, 235, 255)), (1, 0))
    small.alpha_composite(_nato(30, 12, kind, small=True, hero=unit in HERO_UNITS), (30, 0))
    return medium, small
