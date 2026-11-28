#!/usr/bin/env python3
"""Personal build of Goys40K with official Warhammer 40,000 artwork.

The public repository ships its own generated art.  This script builds a
second copy of the mod that uses official artwork from the Warhammer 40k
Fandom wiki (warhammer40k.fandom.com) instead:

  * downloads the images listed in ART_SOURCES into art_cache/ (gitignored),
  * copies goys40k/ to build/goys40k/ (gitignored) and replaces the module,
    technology, equipment, special-project and research-tab textures,
  * replaces the equipment designer with a loadout view that shows the
    artwork of every fitted module (armour, weapons, backpack, wargear),
  * writes build/Goys40K-install.zip (goys40k.mod + goys40k/).

The artwork is (c) Games Workshop.  It is for a personal, non-distributed
build only: never commit build/ or art_cache/, and don't upload the ZIP.

    python3 tools/build_official_art.py

Needs Pillow and numpy.
"""

import json
import os
import shutil
import struct
import sys
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD_SRC = os.path.join(REPO, "goys40k")
CACHE = os.path.join(REPO, "art_cache")
BUILD = os.path.join(REPO, "build")
MOD_OUT = os.path.join(BUILD, "goys40k")
WIKI_API = "https://warhammer40k.fandom.com/api.php"
UA = {"User-Agent": "goys40k-personal-mod-build/1.0"}

# key -> file name on warhammer40k.fandom.com
ART_SOURCES = {
    "bolter_mk4": "Mk IV Ultra Bolter 2.jpg",
    "bolter_godwyn": "Godwyn Ultima Pattern Bolter of the Exorcists Chapter.jpg",
    "storm_bolter": "StormBolter.jpg",
    "bolt_rifle": "BoltRifleRender.jpg",
    "sniper_rifle": "Astartes Sniper Rifle.jpg",
    "flamer": "Flamer.jpg",
    "meltagun": "Melta Gun.jpg",
    "plasma_gun": "Plasmagun8.jpg",
    "heavy_bolter": "Accatran Pattern.jpg",
    "missile_launcher": "Soundstrike Pattern Raptors.png",
    "lascannon": "SW Lascannon.png",
    "multi_melta": "MultiMeltaArt.jpg",
    "assault_cannon": "Astartes Mk II Absinia Pattern BA.jpg",
    "combat_knife": "Sol Pattern Combat Knife.jpg",
    "chainsword": "Astartes Chainsword 2.jpg",
    "power_sword": "Ingelldina-Pattern BA.jpg",
    "power_fist": "Powerfist.jpg",
    "lightning_claw": "Talon of Horus.png",
    "thunder_hammer": "Thunder Weapon.jpg",
    "bolt_pistol": "Godwyn-Ultima Bolt Pistol Minotaurs.jpg",
    "hand_flamer": "Phaestos Pattern Flamer WB.jpg",
    "plasma_pistol": "Cato 4.png",
    "inferno_pistol": "Inferno Pistol 'Melta' Pattern.jpg",
    "mk6": "UM Mk6power armor.jpg",
    "mk7": "UM Mk7powerarmor.jpg",
    "mk8": "UM Mk8power armor.jpg",
    "mk10": "MarkXTacticusArmour.png",
    "gravis": "An Inceptor of the Ultramarines Chapter unleashes the wrath of the Emperor.png",
    "terminator": "Standardterminator.JPG",
    "assault_terminator": "UltramarinesAssaultTerminator.jpg",
    "scout": "Raptors Scout Marine.jpg",
    "power_armour_schematic": "Power Armour Schematic.jpg",
    "jump_pack": "WE Assault Vet Mk II.jpg",
    "grenade_harness": "GrenadeHarness.jpg",
    "krak": "Krak Grenade2.jpg",
    "auspex": "Astartes Auspex Type 18.png",
    "vox": "Vox Servo-Skull.png",
    "purity_seals": "Purity Seals variants.jpg",
    "narthecium": "NartheciumPrimaris.png",
    "techmarine": "UM Techmarine.jpg",
    "teleport_homer": "Teleport Homer.png",
    "bolter_ammo": "SpecialIssueBolterAmmunition.png",
    "gene_seed": "Space Marine Implants chart.jpg",
    "crux": "CruxTerminatus8thEdition.png",
    "devastator": "DevastatorSquadAtavian.PNG",
    "power_weapons": "Cato Fall of Damnos-1-.jpg",
    "ultramarines_pad": "Ultramarines Livery.jpg",
    "assault_marine": "AssaultMarineRender.jpg",
    "drop_pod": "DropPod03.png",
    "primaris": "Black Dragons Primaris Intercessor.jpg",
    "tactical_battle": "UM Tactical Squad.png",
    "legion_tactical": "Laertes Tactical Squad.jpg",
    "aquila_gold": "AquilaBlack.jpg",
}

# art spec: (source key, options).  Options:
#   crop=(x0,y0,x1,y1) as fractions of the source image
#   bg="white"|"black"  remove the flat background touching the border
#   fit="contain"|"cover"
W = dict(bg="white", fit="contain")
MODULE_ART = {
    "astartes_boltgun": ("bolter_mk4", W),
    "astartes_boltgun_2": ("bolter_godwyn", W),
    "astartes_storm_bolter": ("storm_bolter", W),
    "astartes_bolt_rifle": ("bolt_rifle", dict(W, crop=(0, 0, 1, 0.9))),
    "astartes_sniper_rifle": ("sniper_rifle", W),
    "astartes_flamer": ("flamer", W),
    "astartes_meltagun": ("meltagun", W),
    "astartes_plasma_gun": ("plasma_gun", dict(W, crop=(0.0, 0.19, 1.0, 0.66))),
    "astartes_heavy_bolter": ("heavy_bolter", W),
    "astartes_missile_launcher": ("missile_launcher", W),
    "astartes_lascannon": ("lascannon", W),
    "astartes_multi_melta": ("multi_melta", W),
    "astartes_assault_cannon": ("assault_cannon", W),
    "astartes_combat_knife": ("combat_knife", W),
    "astartes_chainsword": ("chainsword", W),
    "astartes_power_sword": ("power_sword", W),
    "astartes_power_fist": ("power_fist", dict(fit="cover")),
    "astartes_lightning_claws": ("lightning_claw", dict(W, crop=(0.25, 0.18, 0.78, 0.92))),
    "astartes_thunder_hammer": ("thunder_hammer", W),
    "astartes_bolt_pistol": ("bolt_pistol", W),
    "astartes_hand_flamer": ("hand_flamer", W),
    "astartes_plasma_pistol": ("plasma_pistol", dict(W, crop=(0.0, 0.25, 1.0, 0.72))),
    "astartes_inferno_pistol": ("inferno_pistol", W),
    "astartes_mk6_corvus_armour": ("mk6", W),
    "astartes_mk7_aquila_armour": ("mk7", W),
    "astartes_mk8_errant_armour": ("mk8", W),
    "astartes_mk10_tacticus_armour": ("mk10", W),
    "astartes_gravis_armour": ("gravis", dict(fit="cover", crop=(0.25, 0.0, 0.85, 0.85))),
    "astartes_terminator_armour": ("terminator", W),
    "astartes_scout_armour": ("scout", W),
    "astartes_standard_power_pack": ("power_armour_schematic", dict(W, crop=(0.2, 0.2, 0.43, 0.37))),
    "astartes_jump_pack": ("jump_pack", W),
    "astartes_frag_grenades": ("grenade_harness", W),
    "astartes_krak_grenades": ("krak", W),
    "astartes_auspex": ("auspex", W),
    "astartes_vox_caster": ("vox", W),
    "astartes_purity_seals": ("purity_seals", W),
    "astartes_narthecium": ("narthecium", dict(fit="cover")),
    "astartes_servo_arm": ("techmarine", W),
    "astartes_teleport_homer": ("teleport_homer", W),
    "astartes_storm_shield": ("assault_terminator", dict(bg="black", fit="contain")),
    "astartes_kraken_rounds": ("bolter_ammo", dict(W, crop=(0.0, 0.0, 0.27, 1.0))),
    "astartes_vengeance_rounds": ("bolter_ammo", dict(W, crop=(0.24, 0.0, 0.51, 1.0))),
    "astartes_hellfire_rounds": ("bolter_ammo", dict(W, crop=(0.49, 0.0, 0.76, 1.0))),
}

TECH_ART = {
    "astartes_gene_seed": ("gene_seed", dict(fit="cover", crop=(0.15, 0.08, 0.85, 0.62))),
    "astartes_mk7_aquila": ("mk7", dict(W, crop=(0.1, 0.0, 0.9, 0.55))),
    "astartes_tactical_dreadnought": ("crux", W),
    "astartes_mk8_errant": ("mk8", dict(W, crop=(0.1, 0.0, 0.9, 0.55))),
    "astartes_primaris_project": ("primaris", dict(W, crop=(0.1, 0.0, 0.9, 0.6))),
    "astartes_bolt_patterns": ("bolter_godwyn", W),
    "astartes_promethium_and_melta": ("meltagun", W),
    "astartes_plasma_weaponry": ("plasma_gun", dict(W, crop=(0.0, 0.19, 1.0, 0.66))),
    "astartes_heavy_ordnance": ("lascannon", W),
    "astartes_chain_weapons": ("chainsword", W),
    "astartes_power_weapons": ("power_weapons", dict(fit="cover", crop=(0.2, 0.0, 0.8, 0.6))),
    "astartes_relic_weapons": ("thunder_hammer", W),
    "astartes_codex_astartes": ("ultramarines_pad", dict(fit="cover")),
    "astartes_jump_packs": ("assault_marine", W),
    "astartes_drop_pod_assault": ("drop_pod", W),
    "astartes_scout_company": ("scout", dict(W, crop=(0.0, 0.0, 1.0, 0.55))),
    "astartes_apothecarion": ("narthecium", dict(fit="cover")),
    "astartes_armorium": ("techmarine", dict(W, crop=(0.0, 0.0, 1.0, 0.6))),
}

EQUIPMENT_ART = {  # sprite -> (key, opts), 120x64
    "GFX_archetype_astartes_wargear_medium": ("tactical_battle", dict(fit="cover", crop=(0.05, 0.05, 0.95, 0.5))),
    "GFX_astartes_wargear_1_medium": ("legion_tactical", dict(fit="cover", crop=(0.0, 0.08, 1.0, 0.55))),
    "GFX_astartes_wargear_2_medium": ("tactical_battle", dict(fit="cover", crop=(0.05, 0.05, 0.95, 0.5))),
    "GFX_astartes_wargear_3_medium": ("gravis", dict(fit="cover", crop=(0.25, 0.05, 0.9, 0.45))),
}

PROJECT_ART = {  # sprite -> (key, opts), 161x98
    "GFX_sp_land_adeptus_astartes": ("gene_seed", dict(fit="cover", crop=(0.0, 0.05, 1.0, 0.65))),
    "GFX_sp_land_primaris_project": ("gravis", dict(fit="cover", crop=(0.1, 0.0, 0.95, 0.6))),
}

GOLD = (214, 170, 72, 255)
PLATE_BG = (22, 26, 34, 255)

# ---- equipment designer loadout layout (508 x 248 preview area) ------------
PANELS = {
    "primary": (4, 4, 168, 84),
    "melee": (4, 88, 168, 166),
    "sidearm": (4, 170, 168, 244),
    "armour": (172, 4, 336, 244),
    "backpack": (340, 4, 504, 84),
    "wg1": (340, 88, 420, 164),
    "wg2": (424, 88, 504, 164),
    "wg3": (340, 168, 420, 244),
    "wg4": (424, 168, 504, 244),
}
SLOT_PANELS = {
    "astartes_primary_weapon_slot": ["primary"],
    "astartes_melee_weapon_slot": ["melee"],
    "astartes_sidearm_slot": ["sidearm"],
    "astartes_armour_slot": ["armour"],
    "astartes_backpack_slot": ["backpack"],
    "astartes_wargear_slot_1": ["wg1"],
    "astartes_wargear_slot_2": ["wg2"],
    "astartes_wargear_slot_3": ["wg3"],
    "astartes_wargear_slot_4": ["wg4"],
}


# --------------------------------------------------------------------------

def api(params):
    url = WIKI_API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))


def fetch(key):
    os.makedirs(CACHE, exist_ok=True)
    index_path = os.path.join(CACHE, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    for f in os.listdir(CACHE):
        if os.path.splitext(f)[0] == key:
            if index.get(key) == ART_SOURCES[key]:
                return os.path.join(CACHE, f)
            os.remove(os.path.join(CACHE, f))  # source changed: fetch again
    title = "File:" + ART_SOURCES[key]
    d = api({"action": "query", "titles": title, "prop": "imageinfo", "iiprop": "url"})
    page = list(d["query"]["pages"].values())[0]
    if "imageinfo" not in page:
        sys.exit(f"Image not found on the wiki: {title}")
    url = page["imageinfo"][0]["url"]
    ext = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower() or ".jpg"
    data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
    path = os.path.join(CACHE, key + ext)
    with open(path, "wb") as f:
        f.write(data)
    index[key] = ART_SOURCES[key]
    with open(index_path, "w") as f:
        json.dump(index, f, indent=1)
    time.sleep(0.2)
    print(f"  downloaded {title}")
    return path


def remove_background(img, mode, tol=228):
    """Make the flat white/black background that touches the border transparent."""
    a = np.asarray(img.convert("RGBA")).astype(np.int16)
    rgb = a[..., :3]
    if mode == "white":
        cand = rgb.min(axis=2) >= tol
    else:
        cand = rgb.max(axis=2) <= 255 - tol
    h, w = cand.shape
    seen = np.zeros_like(cand)
    stack = [(y, x) for x in range(w) for y in (0, h - 1) if cand[y, x]]
    stack += [(y, x) for y in range(h) for x in (0, w - 1) if cand[y, x]]
    while stack:
        y, x = stack.pop()
        if seen[y, x] or not cand[y, x]:
            continue
        seen[y, x] = True
        if y > 0:
            stack.append((y - 1, x))
        if y < h - 1:
            stack.append((y + 1, x))
        if x > 0:
            stack.append((y, x - 1))
        if x < w - 1:
            stack.append((y, x + 1))
    alpha = np.where(seen, 0, a[..., 3]).astype(np.uint8)
    out = Image.fromarray(a.astype(np.uint8), "RGBA")
    mask = Image.fromarray(alpha, "L").filter(ImageFilter.GaussianBlur(0.6))
    out.putalpha(mask)
    return out


_loaded = {}


def art(key, opts, max_side=900):
    cache_key = (key, tuple(sorted((k, str(v)) for k, v in opts.items())))
    if cache_key in _loaded:
        return _loaded[cache_key]
    img = Image.open(fetch(key)).convert("RGBA")
    crop = opts.get("crop")
    if crop:
        x0, y0, x1, y1 = crop
        img = img.crop((int(x0 * img.width), int(y0 * img.height),
                        int(x1 * img.width), int(y1 * img.height)))
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.Resampling.LANCZOS)
    if opts.get("bg"):
        img = remove_background(img, opts["bg"], opts.get("tol", 228))
        bbox = img.getchannel("A").point(lambda v: 255 if v > 10 else 0).getbbox()
        if bbox:
            img = img.crop(bbox)
    _loaded[cache_key] = img
    return img


def fit(img, w, h, mode="contain", pad=0):
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bw, bh = w - 2 * pad, h - 2 * pad
    if mode == "cover":
        s = max(bw / img.width, bh / img.height)
        r = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                       Image.Resampling.LANCZOS)
        x, y = (r.width - bw) // 2, (r.height - bh) // 2
        r = r.crop((x, y, x + bw, y + bh))
        out.alpha_composite(r, (pad, pad))
    else:
        s = min(bw / img.width, bh / img.height)
        r = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                       Image.Resampling.LANCZOS)
        out.alpha_composite(r, (pad + (bw - r.width) // 2, pad + (bh - r.height) // 2))
    return out


def framed(img, w, h, mode, radius=None, border=GOLD, bg=PLATE_BG, pad=None):
    """Artwork on a dark plate with a gold rim (the game's icon frame style)."""
    radius = radius if radius is not None else max(3, min(w, h) // 8)
    pad = pad if pad is not None else max(2, min(w, h) // 14)
    plate = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(plate)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=bg)
    inner = fit(img, w - 2, h - 2, mode, pad=0 if mode == "cover" else pad)
    mask = Image.new("L", (w - 2, h - 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 3, h - 3], radius=max(1, radius - 1), fill=255)
    inner.putalpha(ImageChopsMultiply(inner.getchannel("A"), mask))  # clip to the rounded plate
    plate.alpha_composite(inner, (1, 1))
    ImageDraw.Draw(plate).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, outline=border,
                                            width=max(1, min(w, h) // 30))
    return plate


def ImageChopsMultiply(a, b):
    from PIL import ImageChops
    return ImageChops.multiply(a, b)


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


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
              "C:/Windows/Fonts/timesbd.ttf", "/Library/Fonts/Times New Roman Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# --------------------------------------------------------------------------

def sprite_textures():
    """sprite name -> texture path, from the mod's generated .gfx file."""
    import re
    text = open(os.path.join(MOD_SRC, "interface", "goys40k_astartes.gfx"), encoding="utf-8").read()
    return dict(re.findall(r'name = "([^"]+)"\s*textureFile = "([^"]+)"', text))


def build_textures(tex):
    def out(sprite, img):
        save_dds(img, os.path.join(MOD_OUT, tex[sprite]))

    for module, (key, opts) in MODULE_ART.items():
        out(f"GFX_EMI_{module}", framed(art(key, opts), 68, 42, opts.get("fit", "contain")))
    for t, (key, opts) in TECH_ART.items():
        out(f"GFX_{t}_medium", framed(art(key, opts), 64, 64, opts.get("fit", "contain")))
    for sprite, (key, opts) in EQUIPMENT_ART.items():
        out(sprite, framed(art(key, opts), 120, 64, opts.get("fit", "contain"), radius=5))
    for sprite, (key, opts) in PROJECT_ART.items():
        out(sprite, framed(art(key, opts), 161, 98, opts.get("fit", "contain"), radius=6))

    # Research tab: the Imperial Aquila, two frames (selected / normal).
    eagle = art("aquila_gold", dict(bg="black", crop=(0.15, 0.1, 0.85, 0.9)))
    frames = Image.new("RGBA", (182, 61), (0, 0, 0, 0))
    for i, (inset, bright) in enumerate(((2, 1.0), (5, 0.75))):
        f = Image.new("RGBA", (91, 61), (0, 0, 0, 0))
        d = ImageDraw.Draw(f)
        d.rounded_rectangle([inset, inset, 90 - inset, 60 - 2], radius=6, fill=(14, 15, 19, 255),
                            outline=(110, 92, 48, 255) if i == 0 else (70, 70, 74, 255), width=2)
        e = fit(eagle, 91 - 2 * inset - 12, 61 - inset - 14)
        if bright < 1:
            e = Image.fromarray((np.asarray(e).astype(np.float32) * [bright, bright, bright, 1]).astype(np.uint8))
        f.alpha_composite(e, (inset + 6, inset + 6))
        frames.alpha_composite(f, (i * 91, 0))
    out("GFX_astartes_folder_tab", frames)

    # Research tab watermark: faint Aquila.
    wm = fit(eagle, 540, 324)
    a = np.asarray(wm).astype(np.float32)
    a[..., 3] *= 0.10
    out("GFX_astartes_techtree_watermark", Image.fromarray(a.astype(np.uint8)))


def build_thumbnail():
    size = 256
    img = framed(art("tactical_battle", dict(fit="cover", crop=(0.0, 0.0, 1.0, 0.7))), size, size,
                 "cover", radius=0, border=(0, 0, 0, 0))
    eagle = art("aquila_gold", dict(bg="black", crop=(0.15, 0.1, 0.85, 0.9)))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 204, size, size], fill=(8, 8, 12, 230))
    img.alpha_composite(fit(eagle, 70, 34), (93, 206))
    d.text((size // 2, 247), "ADEPTUS ASTARTES", font=font(19), fill=(240, 205, 120, 255),
           anchor="ms", stroke_width=1, stroke_fill=(0, 0, 0, 255))
    img.convert("RGB").save(os.path.join(MOD_OUT, "thumbnail.png"))


def build_designer():
    """Loadout view: one panel per slot showing the fitted module's artwork."""
    import re
    mods_txt = open(os.path.join(MOD_SRC, "common", "units", "equipment", "goys40k_astartes_wargear.txt"),
                    encoding="utf-8").read()
    module_file = open(os.path.join(MOD_SRC, "common", "units", "equipment", "modules",
                                    "goys40k_astartes_modules.txt"), encoding="utf-8").read()
    module_cat = dict(re.findall(r"\n\t(astartes_\w+) = \{\s*\n\t\tabbreviation = \"\w+\"\s*\n\t\tcategory = (\w+)",
                                 module_file))
    slot_cats = {}
    for m in re.finditer(r"\t\t\t(astartes_\w+_slot(?:_\d)?) = \{\s*required = \w+\s*allowed_module_categories = \{([^}]*)\}",
                         mods_txt):
        slot_cats[m.group(1)] = m.group(2).split()
    if set(slot_cats) != set(SLOT_PANELS):
        sys.exit(f"designer: slot mismatch {sorted(slot_cats)}")

    sprites = []  # (name, rel texture)
    gfx_dir = "gfx/interface/goys40k/designer_art"

    def sprite(name, img):
        rel = f"{gfx_dir}/{name[4:].lower()}.dds"
        save_dds(img, os.path.join(MOD_OUT, rel))
        sprites.append((name, rel))
        return name

    # Base overlay: dark panels with gold frames.
    base = Image.new("RGBA", (508, 248), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    for x0, y0, x1, y1 in PANELS.values():
        d.rounded_rectangle([x0, y0, x1, y1], radius=5, fill=(8, 11, 18, 165),
                            outline=(170, 136, 60, 200), width=1)
    eagle = art("aquila_gold", dict(bg="black", crop=(0.15, 0.1, 0.85, 0.9)))
    wm = np.asarray(fit(eagle, 150, 80)).astype(np.float32)
    wm[..., 3] *= 0.18
    ax0, ay0, ax1, ay1 = PANELS["armour"]
    base.alpha_composite(Image.fromarray(wm.astype(np.uint8)), (ax0 + 7, ay0 + 80))
    base_sprite = sprite("GFX_astartes_ld_base", base)

    # Highlight frames, one per panel size.
    hl = {}
    for pname, (x0, y0, x1, y1) in PANELS.items():
        w, h = x1 - x0 + 7, y1 - y0 + 7
        key = (w, h)
        if key not in hl:
            g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            gd = ImageDraw.Draw(g)
            gd.rounded_rectangle([1, 1, w - 2, h - 2], radius=6, outline=(255, 214, 110, 255), width=3)
            g = Image.alpha_composite(g.filter(ImageFilter.GaussianBlur(2)), g)
            hl[key] = sprite(f"GFX_astartes_ld_hl_{w}x{h}", g)

    # Module artwork, one sprite per (module, panel size).
    art_sprites = {}

    def module_sprite(module, pname):
        x0, y0, x1, y1 = PANELS[pname]
        w, h = x1 - x0 - 6, y1 - y0 - 6
        k = (module, w, h)
        if k not in art_sprites:
            key, opts = MODULE_ART[module]
            img = fit(art(key, opts), w, h, opts.get("fit", "contain"), pad=0)
            if opts.get("fit") == "cover":
                mask = Image.new("L", (w, h), 0)
                ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=4, fill=255)
                img.putalpha(ImageChopsMultiply(img.getchannel("A"), mask))
            art_sprites[k] = sprite(f"GFX_astartes_ld_{module[9:]}_{w}x{h}", img)
        return art_sprites[k], (x0 + 3, y0 + 3)

    def icon(name, spr, pos, t):
        return [f"{t}iconType = {{", f'{t}\tname = "{name}"', f'{t}\tspriteType = "{spr}"',
                f"{t}\tposition = {{ x={pos[0]} y={pos[1]} }}", f"{t}\talwaystransparent = yes", f"{t}}}"]

    def window(name, body, t):
        return ([f"{t}containerWindowType = {{", f'{t}\tname = "{name}"', f"{t}\tposition = {{ x=0 y=0 }}",
                 f"{t}\tsize = {{ width=100% height=100% }}"] + body + [f"{t}}}"])

    lines = ["# Generated by tools/build_official_art.py (personal build).", "",
             "guiTypes = {", "\tcontainerWindowType = {",
             '\t\tname = "equipment_designer_astartes_wargear"',
             "\t\tposition = { x=0 y=0 }", "\t\tsize = { width=508 height=248 }", ""]
    lines += icon("equipment_image_overlay", base_sprite, (0, 0), "\t\t")
    lines += ["", "\t\tcontainerWindowType = {", '\t\t\tname = "module_slots"',
              "\t\t\tposition = { x=0 y=0 }", "\t\t\tsize = { width=100% height=100% }", ""]
    for slot, panels in SLOT_PANELS.items():
        pname = panels[0]
        x0, y0, x1, y1 = PANELS[pname]
        body = []
        modules = [m for m, c in module_cat.items() if c in slot_cats[slot]]
        for m in modules:
            spr, pos = module_sprite(m, pname)
            body += window(m, icon("loadout", spr, pos, "\t\t\t\t\t"), "\t\t\t\t")
        hspr = hl[(x1 - x0 + 7, y1 - y0 + 7)]
        body += window(f"{slot}@highlight", icon("highlight", hspr, (x0 - 3, y0 - 3), "\t\t\t\t\t"), "\t\t\t\t")
        lines += window(slot, body, "\t\t\t") + [""]
    lines += ["\t\t}", "\t}", "}"]
    gui = os.path.join(MOD_OUT, "interface", "equipmentdesigner", "tanks", "goys40k_astartes_wargear.gui")
    with open(gui, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    gfx = ["# Generated by tools/build_official_art.py (personal build).", "", "spriteTypes = {"]
    for name, rel in sprites:
        gfx += ["\tspriteType = {", f'\t\tname = "{name}"', f'\t\ttextureFile = "{rel}"',
                "\t\tlegacy_lazy_load = no", "\t}"]
    gfx.append("}")
    with open(os.path.join(MOD_OUT, "interface", "goys40k_astartes_designer_art.gfx"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write("\n".join(gfx) + "\n")
    # The generated blueprint parts are no longer used in this build.
    shutil.rmtree(os.path.join(MOD_OUT, "gfx", "interface", "goys40k", "designer"), ignore_errors=True)
    gfx_main = os.path.join(MOD_OUT, "interface", "goys40k_astartes.gfx")
    text = open(gfx_main, encoding="utf-8").read()
    text = re.sub(r'\tspriteType = \{\n\t\tname = "GFX_astartes_bp_[^"]+"\n[^}]*\}\n', "", text)
    with open(gfx_main, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_credits():
    lines = ["Goys40K personal build - artwork credits", "",
             "Warhammer 40,000 artwork (c) Games Workshop Limited, taken from the",
             "Warhammer 40k Fandom wiki (https://warhammer40k.fandom.com). Included",
             "for personal, non-commercial use only. Do not redistribute this build.", ""]
    for key, name in sorted(ART_SOURCES.items()):
        lines.append(f"{key:24s} https://warhammer40k.fandom.com/wiki/File:{urllib.parse.quote(name.replace(' ', '_'))}")
    with open(os.path.join(MOD_OUT, "ART_CREDITS.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    print("Fetching artwork...")
    for key in ART_SOURCES:
        fetch(key)
    shutil.rmtree(MOD_OUT, ignore_errors=True)
    shutil.copytree(MOD_SRC, MOD_OUT)
    tex = sprite_textures()
    print("Rendering textures...")
    build_textures(tex)
    build_thumbnail()
    print("Building equipment designer loadout view...")
    build_designer()
    write_credits()
    zpath = os.path.join(BUILD, "Goys40K-install.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(REPO, "goys40k.mod"), "goys40k.mod")
        for d, _, files in os.walk(MOD_OUT):
            for f in sorted(files):
                p = os.path.join(d, f)
                z.write(p, os.path.relpath(p, BUILD).replace(os.sep, "/"))
    print(f"Wrote {MOD_OUT}")
    print(f"Wrote {zpath}")


if __name__ == "__main__":
    main()
