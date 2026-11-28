"""Special project specialization sprites (shared by the art tools).

The game looks these up by naming convention for every specialization:
  GFX_specialization_<token>                   76 x 76   emblem
  GFX_mapicon_facility_specialization_<token>  90 x 30   map pin, 3 frames
                                                          (normal, hover, selected)
  GFX_technology_specialization_<token>        20 x 20   tag on technologies
"""

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

SS = 4


def _fit(img, w, h):
    p = img.copy()
    p.thumbnail((w, h), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.alpha_composite(p, ((w - p.width) // 2, (h - p.height) // 2))
    return out


def _tint(img, rgb):
    solid = Image.new("RGBA", img.size, rgb + (255,))
    solid.putalpha(img.getchannel("A"))
    return solid


def _shadowed(img, offset=1, alpha=170):
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    s = Image.new("RGBA", img.size, (0, 0, 0, alpha))
    s.putalpha(img.getchannel("A").point(lambda a: min(alpha, a)))
    out = Image.new("RGBA", (img.width + offset, img.height + offset), (0, 0, 0, 0))
    out.alpha_composite(s.filter(ImageFilter.GaussianBlur(0.8)), (offset, offset))
    out.alpha_composite(img, (0, 0))
    return out.crop((0, 0, img.width, img.height))


def _pin(emblem, ring, light):
    W, H = 30 * SS, 30 * SS
    pin = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(pin)
    cx, cy, r = W / 2, 13 * SS, 11.5 * SS
    d.polygon([(cx - 5 * SS, cy + 8 * SS), (cx + 5 * SS, cy + 8 * SS), (cx, H - 1.5 * SS)],
              fill=(18, 18, 20, 255))
    d.ellipse([cx - r - SS, cy - r - SS, cx + r + SS, cy + r + SS], fill=(0, 0, 0, 120))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(26, 26, 30, 255),
              outline=ring, width=int(1.6 * SS))
    pin = pin.resize((30, 30), Image.Resampling.LANCZOS)
    e = _fit(emblem, 19, 15)
    if light:
        e = _tint(e, (235, 235, 235))
    pin.alpha_composite(e, (6, 6))
    return pin


def specialization_sprites(emblem):
    """emblem: RGBA image with transparent background (e.g. the Imperial Aquila)."""
    icon = _shadowed(_fit(emblem, 72, 72), offset=2)
    icon = Image.alpha_composite(Image.new("RGBA", (76, 76), (0, 0, 0, 0)),
                                 _fit(icon, 76, 76))
    frames = Image.new("RGBA", (90, 30), (0, 0, 0, 0))
    frames.alpha_composite(_pin(emblem, (70, 70, 76, 255), light=False), (0, 0))
    frames.alpha_composite(_pin(emblem, (110, 110, 116, 255), light=True), (30, 0))
    frames.alpha_composite(_pin(emblem, (230, 200, 90, 255), light=False), (60, 0))
    tag = _shadowed(_fit(ImageEnhance.Contrast(emblem).enhance(1.2), 19, 19), offset=1)
    tag = Image.alpha_composite(Image.new("RGBA", (20, 20), (0, 0, 0, 0)), _fit(tag, 20, 20))
    return icon, frames, tag
