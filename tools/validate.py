#!/usr/bin/env python3
"""Static checks for the Goys40K mod (no game install needed).

Parses the mod's script, GUI and GFX files and cross-checks every reference:
equipment slots <-> module categories, techs -> modules/equipment/units,
tech tree layout, localisation keys, sprite names and texture files.

    python3 tools/validate.py
Exit status is non-zero if anything is wrong.
"""

import glob
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("GOYS40K_MOD_DIR") or os.path.join(REPO, "goys40k")  # mod folder to check

# Sprites the mod uses from the base game.
VANILLA_SPRITES = {
    "GFX_technology_unavailable_item_bg", "GFX_technology_medium", "GFX_tech_bonus",
    "GFX_design_team_icon", "GFX_tiled_window_2b_border", "GFX_techtree_stripes",
}
VANILLA_TEXTURE_PREFIXES = ("gfx/interface/counters/",)
VANILLA_SPECIALIZATIONS = {"specialization_land", "specialization_naval", "specialization_air",
                           "specialization_nuclear"}
VANILLA_LAND_REWARDS = {f"sp_land_generic_reward_{r}" for r in (
    "scientist_xp_1", "scientist_xp_2", "scientist_xp_3", "army_xp_1", "army_xp_2", "army_xp_3",
    "major_progress_1", "major_progress_2", "major_progress_3", "test_failure_1",
    "test_failure_2", "test_failure_3", "armor_tech_1", "armor_tech_2", "armor_tech_3",
    "artillery_tech_1", "artillery_tech_2", "artillery_tech_3", "armor_bonus_1",
    "armor_bonus_2", "armor_bonus_3", "engine_bonus_1", "engine_bonus_2", "engine_bonus_3",
    "artillery_bonus_1", "artillery_bonus_2", "artillery_bonus_3", "resource_scarcity",
    "critical_failure")}

errors = []


def err(msg):
    errors.append(msg)


# --------------------------------------------------------------------------
# Minimal Paradox script parser
# --------------------------------------------------------------------------

TOKEN = re.compile(r'"[^"\n]*"|[{}]|<=|>=|!=|[=<>]|[^\s{}=<>"#]+|#[^\n]*')


def tokenize(text):
    return [t for t in TOKEN.findall(text) if not t.startswith("#")]


def parse(tokens, i=0, top=True):
    """Return (list of (key, op, value), next index).  Bare values in a block
    are stored with key None."""
    items = []
    n = len(tokens)
    while i < n:
        t = tokens[i]
        if t == "}":
            if top:
                raise SyntaxError("unexpected }")
            return items, i + 1
        if t == "{":
            val, i = parse(tokens, i + 1, top=False)
            items.append((None, None, val))
            continue
        if i + 1 < n and tokens[i + 1] in ("=", "<", ">", "<=", ">=", "!="):
            op = tokens[i + 1]
            if i + 2 >= n:
                raise SyntaxError(f"missing value after {t} {op}")
            v = tokens[i + 2]
            if v == "{":
                val, i = parse(tokens, i + 3, top=False)
            else:
                val, i = v.strip('"'), i + 3
            items.append((t, op, val))
        else:
            items.append((None, None, t.strip('"')))
            i += 1
    if not top:
        raise SyntaxError("missing }")
    return items, i


def load(rel):
    path = os.path.join(ROOT, rel)
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    try:
        items, _ = parse(tokenize(text))
    except SyntaxError as e:
        err(f"{rel}: syntax error: {e}")
        return []
    return items


def get(block, key):
    return [v for k, _, v in block if k == key]


def first(block, key, default=None):
    vals = get(block, key)
    return vals[0] if vals else default


def values(block):
    return [v for k, _, v in block if k is None and isinstance(v, str)]


# --------------------------------------------------------------------------

def read_descriptor(path):
    raw = open(path, "rb").read()
    if raw.startswith(b"\xef\xbb\xbf"):
        err(f"{os.path.relpath(path, REPO)}: must not start with a BOM (launcher can't parse it)")
    text = raw.decode("utf-8-sig")
    return dict(re.findall(r'^\s*(\w+)\s*=\s*"([^"]*)"', text, re.M))


def check_launcher_files():
    """The launcher reads <Documents>/.../mod/goys40k.mod, follows its path= to
    the mod folder, and reads descriptor.mod there.  Any mismatch means the mod
    shows up but can't be enabled."""
    outer_path = os.path.join(REPO, "goys40k.mod")
    inner_path = os.path.join(ROOT, "descriptor.mod")
    if not os.path.isfile(outer_path):
        err("goys40k.mod (launcher file) missing next to the mod folder")
        return
    if not os.path.isfile(inner_path):
        err("goys40k/descriptor.mod missing")
        return
    outer, inner = read_descriptor(outer_path), read_descriptor(inner_path)
    folder = os.path.basename(ROOT)
    if outer.get("path") != f"mod/{folder}":
        err(f'goys40k.mod: path must be "mod/{folder}" (the mod folder name), got {outer.get("path")!r}')
    if "path" in inner:
        err("goys40k/descriptor.mod must not contain path=")
    for key in ("name", "version", "supported_version", "picture"):
        if outer.get(key) != inner.get(key):
            err(f"goys40k.mod and descriptor.mod disagree on {key}")
        if not outer.get(key):
            err(f"goys40k.mod: missing {key}")
    pic = inner.get("picture")
    if pic and not os.path.isfile(os.path.join(ROOT, pic)):
        err(f"descriptor picture {pic} not found in the mod folder")


def main():
    check_launcher_files()

    # ---- modules ---------------------------------------------------------
    mod_file = "common/units/equipment/modules/goys40k_astartes_modules.txt"
    modules = {}
    for k, _, v in first(load(mod_file), "equipment_modules", []):
        if k == "limit":
            continue
        if k in modules:
            err(f"duplicate module {k}")
        modules[k] = v
    categories = {}
    for name, body in modules.items():
        cat = first(body, "category")
        if not cat:
            err(f"module {name} has no category")
        categories.setdefault(cat, []).append(name)
        parent = first(body, "parent")
        if parent and parent not in modules:
            err(f"module {name}: unknown parent {parent}")
        for fb in get(body, "forbid_module_categories"):
            for c in values(fb):
                if c not in {first(b, "category") for b in modules.values()}:
                    err(f"module {name}: forbids unknown category {c}")

    # ---- equipment -------------------------------------------------------
    eq_file = "common/units/equipment/goys40k_astartes_wargear.txt"
    equipment = dict((k, v) for k, _, v in first(load(eq_file), "equipments", []))
    arch = equipment.get("astartes_wargear")
    slots = {}
    if not arch:
        err("archetype astartes_wargear missing")
    else:
        for slot, _, body in first(arch, "module_slots", []):
            slots[slot] = [c for c in values(first(body, "allowed_module_categories", []))]
            for c in slots[slot]:
                if c not in categories:
                    err(f"slot {slot}: category {c} has no modules")
        if len(slots) > 9:
            err(f"{len(slots)} module slots; the land designer lays out at most 9")
        used = {c for cs in slots.values() for c in cs}
        for c in categories:
            if c not in used:
                err(f"module category {c} is not allowed in any slot")
        for slot, _, mod in first(arch, "default_modules", []):
            if slot not in slots:
                err(f"default_modules: unknown slot {slot}")
            elif mod != "empty":
                if mod not in modules:
                    err(f"default_modules: unknown module {mod}")
                elif first(modules[mod], "category") not in slots[slot]:
                    err(f"default_modules: {mod} not allowed in {slot}")
        for lim in get(arch, "module_count_limit"):
            m, c = first(lim, "module"), first(lim, "category")
            if m and m not in modules:
                err(f"module_count_limit: unknown module {m}")
            if c and c not in categories:
                err(f"module_count_limit: unknown category {c}")
    for name, body in equipment.items():
        if name == "astartes_wargear":
            continue
        if first(body, "archetype") != "astartes_wargear":
            err(f"{name}: wrong archetype")
        p = first(body, "parent")
        if p and p not in equipment:
            err(f"{name}: unknown parent {p}")

    # ---- sub-unit --------------------------------------------------------
    units = dict((k, v) for k, _, v in first(load("common/units/goys40k_space_marines.txt"),
                                             "sub_units", []))
    for name, body in units.items():
        for k, _, v in first(body, "need", []):
            if k not in equipment:
                err(f"unit {name}: needs unknown equipment {k}")

    # ---- technologies ----------------------------------------------------
    tech_file = "common/technologies/goys40k_astartes.txt"
    raw = first(load(tech_file), "technologies", [])
    consts = {k: v for k, _, v in raw if k and k.startswith("@")}
    techs = {k: v for k, _, v in raw if k and not k.startswith("@")}
    tags = load("common/technology_tags/goys40k_technology_tags.txt")
    folders = {k for k, _, _ in first(tags, "technology_folders", [])}
    tech_cats = set(values(first(tags, "technology_categories", [])))
    unlocked_modules, unlocked_eq, unlocked_units = {}, set(), set()
    children = {}
    positions = {}
    for name, body in techs.items():
        for b in get(body, "enable_equipment_modules"):
            for m in values(b):
                if m not in modules:
                    err(f"tech {name}: unknown module {m}")
                unlocked_modules.setdefault(m, []).append(name)
        for b in get(body, "enable_equipments"):
            for e in values(b):
                if e not in equipment:
                    err(f"tech {name}: unknown equipment {e}")
                unlocked_eq.add(e)
        for b in get(body, "enable_subunits"):
            for u in values(b):
                if u not in units:
                    err(f"tech {name}: unknown sub-unit {u}")
                unlocked_units.add(u)
        for p in get(body, "path"):
            t = first(p, "leads_to_tech")
            if t not in techs:
                err(f"tech {name}: path to unknown tech {t}")
            children.setdefault(name, []).append(t)
        for c in values(first(body, "categories", [])):
            if c not in tech_cats:
                err(f"tech {name}: unknown category {c}")
        f = first(body, "folder")
        if not f or first(f, "name") not in folders:
            err(f"tech {name}: missing or unknown folder")
        else:
            pos = first(f, "position")
            x = first(pos, "x")
            y = first(pos, "y")
            x = float(consts.get(x, x))
            y = float(consts.get(y, y))
            positions[name] = (x, y)
        for unit in units:
            if any(k == unit for k, _, _ in body):
                pass  # unit stat bonuses are allowed
    for m in modules:
        if m not in unlocked_modules:
            err(f"module {m} is never unlocked by a technology")
        elif len(unlocked_modules[m]) > 1:
            err(f"module {m} unlocked by several techs: {unlocked_modules[m]}")
    for e in equipment:
        if e != "astartes_wargear" and e not in unlocked_eq:
            err(f"equipment {e} is never unlocked")
    for u in units:
        if u not in unlocked_units:
            err(f"sub-unit {u} is never unlocked")
    roots = [t for t in techs if not any(t in c for c in children.values())]
    if roots != ["astartes_gene_seed"]:
        err(f"tech tree roots should be exactly astartes_gene_seed, got {roots}")
    seen, stack = set(), list(roots)
    while stack:
        t = stack.pop()
        if t not in seen:
            seen.add(t)
            stack.extend(children.get(t, []))
    for t in techs:
        if t not in seen:
            err(f"tech {t} is not reachable from the root")
    items = sorted(positions.items(), key=lambda kv: kv[1])
    for i, (a, pa) in enumerate(items):
        for b, pb in items[i + 1:]:
            # items are 204x72 px on a 70px grid: need 3 columns or 2 rows apart
            if abs(pa[0] - pb[0]) < 3 and abs(pa[1] - pb[1]) < 2:
                err(f"techs {a} {pa} and {b} {pb} overlap in the research tab")

    # ---- special projects ------------------------------------------------
    sp_file = "common/special_projects/projects/goys40k_astartes_projects.txt"
    projects = {k: v for k, _, v in load(sp_file) if k}
    sp_loc = []
    for name, body in projects.items():
        sp_loc += [name, name + "_desc"]
        if first(body, "specialization") not in VANILLA_SPECIALIZATIONS:
            err(f"project {name}: unknown specialization")
        for p in values(first(body, "special_project_parent", [])):
            if p not in projects:
                err(f"project {name}: unknown parent project {p}")
        for r in values(first(body, "generic_prototype_rewards", [])):
            if r not in VANILLA_LAND_REWARDS:
                err(f"project {name}: unknown generic reward {r}")
        outputs = [first(body, "project_output", [])]
        for rk, _, rbody in first(body, "unique_prototype_rewards", []):
            sp_loc += [rk, rk + "_desc"]
            for opt in get(rbody, "option"):
                sp_loc.append(first(opt, "token"))
                outputs.append(first(opt, "iteration_output", []))
        for out in outputs:
            for b in get(out, "enable_subunits"):
                for u in values(b):
                    if u not in units:
                        err(f"project {name}: unknown sub-unit {u}")
            for b in get(out, "enable_equipments"):
                for e in values(b):
                    if e not in equipment:
                        err(f"project {name}: unknown equipment {e}")
            for b in get(out, "enable_equipment_modules"):
                for m in values(b):
                    if m not in modules:
                        err(f"project {name}: unknown module {m}")
            for b in get(out, "equipment_bonus"):
                for k, _, _ in b:
                    if k not in equipment:
                        err(f"project {name}: equipment_bonus for unknown equipment {k}")
            for ce in get(out, "country_effects"):
                for st in get(ce, "set_technology"):
                    for k, _, _ in st:
                        if k != "popup" and k not in techs:
                            err(f"project {name}: set_technology unknown tech {k}")
    tech_text = open(os.path.join(ROOT, tech_file), encoding="utf-8").read()
    for ref in re.findall(r"sp:(\w+)", tech_text):
        if ref not in projects:
            err(f"technologies reference unknown special project {ref}")

    # ---- localisation ----------------------------------------------------
    loc = {}
    for p in glob.glob(os.path.join(ROOT, "localisation", "**", "*.yml"), recursive=True):
        raw_b = open(p, "rb").read()
        rel = os.path.relpath(p, ROOT)
        if not raw_b.startswith(b"\xef\xbb\xbf"):
            err(f"{rel}: must be UTF-8 with BOM")
        lines = raw_b.decode("utf-8-sig").splitlines()
        if not re.match(r"^l_\w+:\s*$", lines[0]):
            err(f"{rel}: first line must be the language header")
        for n, line in enumerate(lines[1:], 2):
            if not line.strip() or line.strip().startswith("#"):
                continue
            m = re.match(r'^ (\S+?):\d* "(.*)"\s*(#.*)?$', line)
            if not m:
                err(f"{rel}:{n}: malformed line: {line!r}")
                continue
            if '"' in m.group(2):
                err(f"{rel}:{n}: unescaped quote in text")
            if m.group(1) in loc:
                err(f"{rel}:{n}: duplicate key {m.group(1)}")
            loc[m.group(1)] = m.group(2)
    need = []
    for m in modules:
        need += [m, m + "_desc"]
    for c in categories:
        need.append(f"EQ_MOD_CAT_{c}_TITLE")
    for s in slots:
        need.append(f"EQ_MOD_SLOT_{s}_TITLE")
    for t in techs:
        need += [t, t + "_desc"]
    for u in units:
        need += [u, u + "_desc"]
    for e in equipment:
        need += [e, e + "_desc"]
        if e != "astartes_wargear":
            need.append(e + "_short")
    need += sorted(folders) + [f + "_desc" for f in folders] + sorted(tech_cats) + sp_loc
    snippet = open(os.path.join(REPO, "tools", "techtree_patch", "astartes_folder.gui"),
                   encoding="utf-8").read()
    need += re.findall(r'text = "([A-Z][A-Z_]+)"', snippet)
    for k in need:
        if k not in loc:
            err(f"missing localisation key {k}")

    # ---- sprites and textures -------------------------------------------
    sprites = {}
    for p in glob.glob(os.path.join(ROOT, "interface", "**", "*.gfx"), recursive=True):
        text = open(p, encoding="utf-8-sig").read()
        for m in re.finditer(r'name\s*=\s*"([^"]+)"\s*textureFile\s*=\s*"([^"]+)"', text, re.S | re.I):
            sprites[m.group(1)] = m.group(2)
    for name, tex in sprites.items():
        if tex.startswith(VANILLA_TEXTURE_PREFIXES):
            continue
        if not os.path.isfile(os.path.join(ROOT, tex)):
            err(f"sprite {name}: texture {tex} not found")
    for m in modules:
        if f"GFX_EMI_{m}" not in sprites:
            err(f"module {m} has no GFX_EMI_ icon")
    for t in techs:
        if f"GFX_{t}_medium" not in sprites:
            err(f"tech {t} has no GFX_{t}_medium icon")
    for e in equipment:
        key = "GFX_archetype_astartes_wargear_medium" if e == "astartes_wargear" else f"GFX_{e}_medium"
        if key not in sprites:
            err(f"equipment {e} has no picture sprite {key}")
    for proj in projects:
        if f"GFX_{proj}" not in sprites:
            err(f"special project {proj} has no GFX_{proj} icon")
    for u in units:
        if f"GFX_unit_{u}_icon_medium" not in sprites:
            err(f"sub-unit {u} has no icon sprite")
    gui_files = glob.glob(os.path.join(ROOT, "interface", "**", "*.gui"), recursive=True)
    gui_files.append(os.path.join(REPO, "tools", "techtree_patch", "astartes_folder.gui"))
    gui_files.append(os.path.join(REPO, "tools", "techtree_patch", "astartes_folder_tab.gui"))
    for p in gui_files:
        rel = os.path.relpath(p, ROOT)
        text = open(p, encoding="utf-8-sig", errors="replace").read()
        if rel.endswith("countrytechtreeview.gui"):
            if "astartes_folder" not in text:
                err(f"{rel}: Astartes folder missing - run tools/build_techtree_gui.py")
            refs = re.findall(r'(?:spriteType|quadTextureSprite)\s*=\s*"(GFX_astartes[^"]*)"', text)
        else:
            refs = re.findall(r'(?:spriteType|quadTextureSprite)\s*=\s*"([^"]+)"', text)
            depth = 0
            for ch in re.sub(r'#[^\n]*|"[^"\n]*"', "", text):
                depth += (ch == "{") - (ch == "}")
                if depth < 0:
                    break
            if depth != 0:
                err(f"{rel}: unbalanced braces")
        for r in refs:
            if r not in sprites and r not in VANILLA_SPRITES:
                err(f"{rel}: unknown sprite {r}")

    # ---- equipment designer layout --------------------------------------
    dgui = os.path.join(ROOT, "interface", "equipmentdesigner", "tanks", "goys40k_astartes_wargear.gui")
    text = open(dgui, encoding="utf-8").read()
    if 'name = "equipment_designer_astartes_wargear"' not in text:
        err("designer window must be named equipment_designer_astartes_wargear")
    names = set(re.findall(r'name = "([^"]+)"', text))
    for s in slots:
        if s not in names:
            err(f"designer GUI has no window for slot {s}")
        if f"{s}@highlight" not in names:
            err(f"designer GUI has no highlight for slot {s}")
    for c, mods in categories.items():
        # a window per category, or (official-art build) a window per module
        if c not in names and not all(m in names for m in mods):
            err(f"designer GUI has no window for category {c} or its modules")

    # ---- every script file parses --------------------------------------
    for p in glob.glob(os.path.join(ROOT, "common", "**", "*.txt"), recursive=True):
        load(os.path.relpath(p, ROOT))

    if errors:
        print(f"{len(errors)} problem(s):")
        for e in errors:
            print("  - " + e)
        sys.exit(1)
    print(f"OK: {len(modules)} modules in {len(categories)} categories, {len(slots)} slots, "
          f"{len(techs)} techs, {len(loc)} localisation keys, {len(sprites)} sprites.")


if __name__ == "__main__":
    main()
