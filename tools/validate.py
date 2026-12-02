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
    "GFX_closebutton", "GFX_button_123x34", "GFX_button_221x34", "GFX_tiled_window_transparent",
}
# Text icons (£name -> GFX_name) and decision (category) icons used from the base game.
VANILLA_TEXT_ICONS = {"trigger_yes", "trigger_no", "pol_power", "stability_texticon",
                      "army_experience", "manpower_texticon"}
VANILLA_CATEGORY_ICONS = {"generic_industry", "generic_propaganda", "generic_political_actions"}
# Base-game battalions and support companies (templates made by script may use them, e.g. the Necrons).
VANILLA_SUB_UNITS = {"infantry", "artillery_brigade", "anti_tank_brigade", "anti_air_brigade", "cavalry",
                     "motorized", "mechanized", "light_armor", "medium_armor", "heavy_armor", "engineer",
                     "recon", "artillery", "military_police", "maintenance_company", "field_hospital",
                     "logistics_company", "signal_company"}
VANILLA_DECISION_ICONS = {"generic_research", "generic_political_discourse", "generic_construction"}
VANILLA_FONTS = {"hoi_16mbs", "hoi_18mbs", "hoi_20b", "hoi_36header"}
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



# --------------------------------------------------------------------------
# Imperial Cult (scripted GUI, generated by tools/build_imperial_cult.py)
# --------------------------------------------------------------------------

def variables_exclusive(va, vb):
    """Two `visible` blocks that can't both hold because of a variable: `check_variable = { x = 1 }`
    against `check_variable = { x = 2 }`, or against `NOT = { check_variable = { x > 0 } }`."""
    def equals(block):
        return {k: v for key, _, b in block if key == "check_variable" for k, op, v in b if op == "="}

    def not_positive(block):
        return {k for key, _, b in block if key == "NOT" for kk, _, bb in b if kk == "check_variable"
                for k, op, v in bb if op == ">" and v == "0"}
    ea, eb = equals(va), equals(vb)
    if any(ea[k] != eb[k] for k in set(ea) & set(eb)):
        return True
    return any(k in not_positive(vb) and float(v) > 0 for k, v in ea.items()) or \
        any(k in not_positive(va) and float(v) > 0 for k, v in eb.items())


def gui_elements(path):
    """name -> (kind, block) for every element of a .gui file, and the top-level windows."""
    items = load(os.path.relpath(path, ROOT))
    elements, windows = {}, {}

    def walk(block, top):
        for k, _, v in block:
            if isinstance(v, list):
                name = first(v, "name")
                if name:
                    if name in elements:
                        err(f"{os.path.relpath(path, ROOT)}: duplicate element name {name}")
                    elements[name] = (k, v)
                    if top:
                        windows[name] = v
                walk(v, False)
    for _, _, gt in items:
        if isinstance(gt, list):
            walk(gt, True)
    return elements, windows


def names_in(block):
    out = set()
    for k, _, v in block:
        if isinstance(v, list):
            n = first(v, "name")
            if n:
                out.add(n)
            out |= names_in(v)
    return out


def check_imperial_cult(loc, sprites):
    """The generated windows (the Imperial Cult window and its companions, the Imperial Laws)."""
    pairs = [("interface/goys40k_imperial_cult.gui", "common/scripted_guis/goys40k_imperial_cult.txt",
              "tools/build_imperial_cult.py"),
             ("interface/goys40k_imperial_laws.gui", "common/scripted_guis/goys40k_imperial_laws.txt",
              "tools/build_imperial_laws.py")]
    elements, windows = {}, {}
    for gui_rel, sg_rel, tool in pairs:
        if not os.path.isfile(os.path.join(ROOT, gui_rel)) or not os.path.isfile(os.path.join(ROOT, sg_rel)):
            err(f"{gui_rel} missing - run {tool}")
            return 0
        e, w = gui_elements(os.path.join(ROOT, gui_rel))
        for name in set(e) & set(elements):
            err(f"{gui_rel}: element name {name} is also used by another window")
        elements.update(e)
        windows.update(w)

    def defined(folder):
        out = {}
        for f in glob.glob(os.path.join(ROOT, "common", folder, "*.txt")):
            out.update({k: v for k, _, v in load(os.path.relpath(f, ROOT)) if k})
        return out
    s_triggers, s_effects = defined("scripted_triggers"), defined("scripted_effects")
    s_loc = {}
    for f in glob.glob(os.path.join(ROOT, "common", "scripted_localisation", "*.txt")):
        for k, _, v in load(os.path.relpath(f, ROOT)):
            if k == "defined_text":
                s_loc[first(v, "name")] = v
    for name, body in s_loc.items():
        for t in get(body, "text"):
            key = first(t, "localization_key")
            if key not in loc:
                err(f"scripted localisation {name}: unknown key {key}")

    # every "goys40k_xxx = yes" in script refers to a scripted trigger/effect
    def check_calls(block, where, kind):
        for k, _, v in block:
            if isinstance(v, list):
                check_calls(v, where, "trigger" if k in ("limit", "trigger", "visible", "enable",
                                                         "allowed", "available") else kind)
            elif v == "yes" and k and k.startswith("goys40k_"):
                pool = s_triggers if kind == "trigger" else s_effects
                if k not in pool:
                    err(f"{where}: unknown scripted {kind} {k}")
    for name, body in s_triggers.items():
        check_calls(body, f"scripted trigger {name}", "trigger")
    for name, body in s_effects.items():
        check_calls(body, f"scripted effect {name}", "effect")

    # scripted GUIs: windows, and every element named by an effect/trigger/property
    categories = {}
    for f in glob.glob(os.path.join(ROOT, "common/decisions/categories/*.txt")):
        categories.update({k: v for k, _, v in load(os.path.relpath(f, ROOT)) if k})
    guis = {}
    for _, sg_rel, _ in pairs:
        guis.update({k: v for k, _, v in first(load(sg_rel), "scripted_gui", [])})
    for gname, g in guis.items():
        win = first(g, "window_name")
        if win not in windows:
            err(f"scripted GUI {gname}: window {win} not found in the generated .gui files")
            continue
        inside = names_in(windows[win])
        # dynamic lists: the gridbox is in the window, its entries are separate containers
        for grid, _, dl in first(g, "dynamic_lists", []):
            if grid not in inside or elements[grid][0] != "gridboxtype":
                err(f"scripted GUI {gname}: dynamic list {grid} has no gridbox in {win}")
            entry = first(dl, "entry_container")
            if entry not in windows:
                err(f"scripted GUI {gname}: dynamic list {grid}: unknown entry container {entry}")
            else:
                inside |= names_in(windows[entry])
        for k, _, v in first(g, "effects", []):
            el = re.sub(r"_(click|right_click|alt_click|shift_click|control_click)$", "", k)
            if el not in inside:
                err(f"scripted GUI {gname}: effect {k} has no element {el}")
            elif elements[el][0] != "buttonType":
                err(f"scripted GUI {gname}: {el} is not a button")
            check_calls(v, f"scripted GUI {gname} {k}", "effect")
        for k, _, v in first(g, "triggers", []):
            el = re.sub(r"_(click_enabled|visible)$", "", k)
            if el == k or el not in inside:
                err(f"scripted GUI {gname}: trigger {k} has no element")
            elif k.endswith("_visible") and elements[el][0] == "containerWindowType":
                # the game ignores these: a hidden tab stays visible.  Give the container its
                # own scripted GUI (parent_scripted_gui) with a `visible` block instead.
                err(f"scripted GUI {gname}: {k} hides a container window, which does not work")
            check_calls(v, f"scripted GUI {gname} {k}", "trigger")
        for k, _, v in first(g, "properties", []):
            if k not in inside:
                err(f"scripted GUI {gname}: property for unknown element {k}")
            image = first(v, "image")
            if image:
                m = re.fullmatch(r"\[(\w+)\]", image)
                if not m or m.group(1) not in s_loc:
                    err(f"scripted GUI {gname}: image of {k} is not a scripted localisation: {image}")
                    continue
                for t in get(s_loc[m.group(1)], "text"):
                    sprite = loc.get(first(t, "localization_key"), "")
                    if sprite not in sprites and sprite not in VANILLA_SPRITES:
                        err(f"scripted GUI {gname}: image of {k} can be {sprite!r}, not a sprite")
        check_calls(first(g, "visible", []), f"scripted GUI {gname} visible", "trigger")
        parent = first(g, "parent_scripted_gui")
        if parent and parent not in guis:
            err(f"scripted GUI {gname}: unknown parent_scripted_gui {parent}")

    # child windows of the same parent that overlap must never be visible together:
    # one needs a condition the other has negated (e.g. the two tabs)
    def canon(item):
        k, op, v = item
        return f"{k}{op}{' '.join(canon(x) for x in v) if isinstance(v, list) else v}"

    def rect(win):
        pos, size = first(windows[win], "position", []), first(windows[win], "size", [])
        try:
            x, y = int(first(pos, "x")), int(first(pos, "y"))
            return x, y, x + int(first(size, "width")), y + int(first(size, "height"))
        except (TypeError, ValueError):
            return None
    children = [(n, g) for n, g in guis.items() if first(g, "parent_scripted_gui")]
    for i, (a, ga) in enumerate(children):
        for b, gb in children[i + 1:]:
            if first(ga, "parent_scripted_gui") != first(gb, "parent_scripted_gui"):
                continue
            ra, rb = rect(first(ga, "window_name")), rect(first(gb, "window_name"))
            if not ra or not rb or ra[2] <= rb[0] or rb[2] <= ra[0] or ra[3] <= rb[1] or rb[3] <= ra[1]:
                continue
            va = {canon(x) for x in first(ga, "visible", [])}
            vb = {canon(x) for x in first(gb, "visible", [])}
            nots_a = {canon(x) for k, _, v in first(ga, "visible", []) if k == "NOT" for x in v}
            nots_b = {canon(x) for k, _, v in first(gb, "visible", []) if k == "NOT" for x in v}
            if not (va & nots_b or vb & nots_a or variables_exclusive(first(ga, "visible", []),
                                                                     first(gb, "visible", []))):
                err(f"scripted GUIs {a} and {b} overlap and can be visible at the same time")
        if first(g, "context_type") == "decision_category" and \
                not any(first(c, "scripted_gui") == gname for c in categories.values()):
            err(f"scripted GUI {gname}: no decision category uses it")
    for cname, c in categories.items():
        sg = first(c, "scripted_gui")
        if sg and sg not in guis:
            err(f"decision category {cname}: unknown scripted GUI {sg}")
        icon = first(c, "icon")
        if icon and icon not in VANILLA_CATEGORY_ICONS and f"GFX_decision_category_{icon}" not in sprites:
            err(f"decision category {cname}: unknown icon {icon}")
        check_calls(first(c, "visible", []), f"decision category {cname}", "trigger")
    for f in glob.glob(os.path.join(ROOT, "common/decisions/*.txt")):
        for _, _, body in load(os.path.relpath(f, ROOT)):
            for d, _, db in body:
                icon = first(db, "icon")
                if icon and icon not in VANILLA_DECISION_ICONS and f"GFX_decision_{icon}" not in sprites:
                    err(f"decision {d}: unknown icon {icon}")

    # GUI: text keys, fonts and sprites
    for name, (kind, b) in elements.items():
        for key in ("text", "buttonText", "pdx_tooltip"):
            v = first(b, key)
            if v and v not in loc:
                err(f"Imperial Cult GUI {name}: missing localisation {key} {v}")
        for key in ("font", "buttonFont"):
            v = first(b, key)
            if v and v not in VANILLA_FONTS:
                err(f"Imperial Cult GUI {name}: unknown font {v}")
        if kind == "instantTextBoxType" and not first(b, "font"):
            err(f"Imperial Cult GUI {name}: text box without a font")

    # localisation: nested $keys$, [scripted loc] and £icons
    for k, text in loc.items():
        for ref in re.findall(r"\$([A-Za-z0-9_\.]+)\$", text):
            # nested keys aren't resolved in scripted GUI texts and tooltips: write the text instead
            # ($PARAM|Y$-style engine parameters don't match this pattern)
            err(f"localisation {k}: nested key ${ref}$ - write the text instead")
        for ref in re.findall(r"\[([A-Za-z0-9_\.?|]+)\]", text):
            if ref.startswith("?") or "." in ref:
                continue
            if ref not in s_loc:
                err(f"localisation {k}: unknown scripted localisation [{ref}]")
        if re.fullmatch(r"GFX_\w+", text) and text not in sprites and text not in VANILLA_SPRITES:
            err(f"localisation {k}: unknown sprite {text}")
        for ref in re.findall(r"£(\w+)", text):
            if ref not in VANILLA_TEXT_ICONS and f"GFX_{ref}" not in sprites:
                err(f"localisation {k}: unknown text icon £{ref}")

    # national spirits, leader traits, dynamic modifier, events, cosmetic tag
    for f in glob.glob(os.path.join(ROOT, "common/ideas/*.txt")):
        for cat, _, body in first(load(os.path.relpath(f, ROOT)), "ideas", []):
            for idea, _, ib in body:
                for key in (idea, idea + "_desc"):
                    if key not in loc:
                        err(f"idea {idea}: missing localisation {key}")
                pic = first(ib, "picture")
                if pic and f"GFX_idea_{pic}" not in sprites:
                    err(f"idea {idea}: no sprite GFX_idea_{pic}")
    for f in glob.glob(os.path.join(ROOT, "common/country_leader/*.txt")):
        for trait, _, _ in first(load(os.path.relpath(f, ROOT)), "leader_traits", []):
            if trait not in loc:
                err(f"leader trait {trait}: missing localisation")
    for f in glob.glob(os.path.join(ROOT, "common/dynamic_modifiers/*.txt")):
        for dm, _, body in load(os.path.relpath(f, ROOT)):
            if dm not in loc:
                err(f"dynamic modifier {dm}: missing localisation")
            if first(body, "icon") not in sprites:
                err(f"dynamic modifier {dm}: unknown icon {first(body, 'icon')}")
            for k, _, v in body:
                if isinstance(v, str) and v.startswith("goys40k_"):
                    if not any(re.search(rf"\b{v}\b", open(p, encoding="utf-8").read())
                               for p in glob.glob(os.path.join(ROOT, "common/scripted_effects/*.txt"))):
                        err(f"dynamic modifier {dm}: variable {v} is never set")
    event_ids = set()
    for f in glob.glob(os.path.join(ROOT, "events/*.txt")):
        for k, _, body in load(os.path.relpath(f, ROOT)):
            if k in ("country_event", "news_event"):
                event_ids.add(first(body, "id"))
                if first(body, "hidden") == "yes":
                    continue
                for key in [first(body, "title"), first(body, "desc")] + \
                        [first(o, "name") for o in get(body, "option")]:
                    if key not in loc:
                        err(f"event {first(body, 'id')}: missing localisation {key}")
                if first(body, "picture") not in sprites:
                    err(f"event {first(body, 'id')}: unknown picture {first(body, 'picture')}")
    all_script = "".join(open(p, encoding="utf-8").read()
                         for p in glob.glob(os.path.join(ROOT, "common", "**", "*.txt"), recursive=True))
    for ev in re.findall(r"news_event = \{ id = ([\w\.]+)", all_script) + \
            re.findall(r"country_event = \{ id = ([\w\.]+)", all_script):
        if ev not in event_ids:
            err(f"unknown event {ev}")
    for tag in set(re.findall(r"set_cosmetic_tag = (\w+)", all_script)):
        for key in (tag, tag + "_DEF", tag + "_ADJ"):
            if key not in loc:
                err(f"cosmetic tag {tag}: missing localisation {key}")
        for sub in ("", "medium/", "small/"):
            if not os.path.isfile(os.path.join(ROOT, "gfx", "flags", sub, tag + ".tga")):
                err(f"cosmetic tag {tag}: flag gfx/flags/{sub}{tag}.tga missing")
    for f in glob.glob(os.path.join(ROOT, "common/on_actions/*.txt")):
        check_calls(first(load(os.path.relpath(f, ROOT)), "on_actions", []), os.path.relpath(f, ROOT), "effect")

    # general (unit leader) traits: localisation and the 23x33 trait icon
    leader_traits = set()
    for f in glob.glob(os.path.join(ROOT, "common/unit_leader/*.txt")):
        for trait, _, body in first(load(os.path.relpath(f, ROOT)), "leader_traits", []):
            leader_traits.add(trait)
            if trait not in loc:
                err(f"general trait {trait}: missing localisation")
            if f"GFX_trait_{trait}" not in sprites:
                err(f"general trait {trait}: no GFX_trait_{trait} icon")
    for ref in set(re.findall(r"(?:add_unit_leader_trait|remove_unit_leader_trait|has_trait) = (\w+)", all_script)):
        if ref not in leader_traits:
            err(f"unknown general trait {ref}")

    # characters (advisors): name, portraits, advisor traits
    country_traits = set()
    for f in glob.glob(os.path.join(ROOT, "common/country_leader/*.txt")):
        country_traits |= {k for k, _, _ in first(load(os.path.relpath(f, ROOT)), "leader_traits", [])}
    characters = set()
    for f in glob.glob(os.path.join(ROOT, "common/characters/*.txt")):
        for ch, _, body in first(load(os.path.relpath(f, ROOT)), "characters", []):
            characters.add(ch)
            if first(body, "name") not in loc:
                err(f"character {ch}: missing localisation {first(body, 'name')}")
            for kind, _, sizes in first(body, "portraits", []):
                for size, _, sprite in sizes:
                    if sprite not in sprites:
                        err(f"character {ch}: unknown {kind} {size} portrait {sprite}")
            for adv in get(body, "advisor"):
                for t in values(first(adv, "traits", [])):
                    if t not in country_traits:
                        err(f"character {ch}: unknown advisor trait {t}")
                    elif t not in loc:
                        err(f"advisor trait {t}: missing localisation")
    for ref in set(re.findall(r"recruit_character = (\w+)", all_script)):
        if ref not in characters:
            err(f"recruit_character: unknown character {ref}")

    # division name lists, war goals, decisions with targets
    unit_names = set()
    for f in glob.glob(os.path.join(ROOT, "common/units/*.txt")):
        unit_names |= {k for k, _, _ in first(load(os.path.relpath(f, ROOT)), "sub_units", [])}
    for f in glob.glob(os.path.join(ROOT, "common/units/names_divisions/*.txt")):
        for group, _, body in load(os.path.relpath(f, ROOT)):
            if first(body, "name") not in loc:
                err(f"division names {group}: missing localisation {first(body, 'name')}")
            if not values(first(body, "for_countries", [])):
                err(f"division names {group}: for_countries is empty")
            for u in values(first(body, "division_types", [])):
                if u not in unit_names:
                    err(f"division names {group}: unknown division type {u}")
    wargoals = set()
    for f in glob.glob(os.path.join(ROOT, "common/wargoals/*.txt")):
        for wg, _, _ in first(load(os.path.relpath(f, ROOT)), "wargoal_types", []):
            wargoals.add(wg)
            for key in (wg, wg + "_desc", wg + "_short_desc"):
                if key not in loc:
                    err(f"war goal {wg}: missing localisation {key}")
    events_script = "".join(open(p, encoding="utf-8").read() for p in glob.glob(os.path.join(ROOT, "events", "*.txt")))
    for ref in set(re.findall(r"create_wargoal = \{[^}]*type = (\w+)", all_script + events_script)):
        if ref not in wargoals and ref.startswith("goys40k_"):
            err(f"create_wargoal: unknown war goal {ref}")
    return len(elements)


def check_countries(loc, sprites):
    """Countries the mod adds (common/country_tags): a tag the base game doesn't use, the country
    file, a history file, flags in the three sizes, names; the scripted effects the mod calls exist;
    country leader portraits exist."""
    vanilla = set(open(os.path.join(REPO, "tools", "data", "vanilla_country_tags.txt"),
                       encoding="utf-8").read().split())
    for f in glob.glob(os.path.join(ROOT, "common/country_tags/*.txt")):
        for tag, _, path in load(os.path.relpath(f, ROOT)):
            if tag in vanilla:
                err(f"country {tag}: the base game already uses this tag")
            if not os.path.isfile(os.path.join(ROOT, "common", path)):
                err(f"country {tag}: missing common/{path}")
            if not glob.glob(os.path.join(ROOT, "history", "countries", f"{tag} - *.txt")):
                err(f"country {tag}: no history/countries/{tag} - *.txt")
            for sub in ("", "medium/", "small/"):
                if not os.path.isfile(os.path.join(ROOT, "gfx", "flags", sub, tag + ".tga")):
                    err(f"country {tag}: flag gfx/flags/{sub}{tag}.tga missing")
            for key in (tag, tag + "_DEF", tag + "_ADJ"):
                if key not in loc:
                    err(f"country {tag}: missing localisation {key}")
    effects = set()
    for f in glob.glob(os.path.join(ROOT, "common/scripted_effects/*.txt")):
        effects |= {k for k, _, _ in load(os.path.relpath(f, ROOT)) if k}
    script = "".join(open(p, encoding="utf-8-sig").read() for p in
                     glob.glob(os.path.join(ROOT, "common", "**", "*.txt"), recursive=True) +
                     glob.glob(os.path.join(ROOT, "events", "*.txt")))
    triggers = set()
    for f in glob.glob(os.path.join(ROOT, "common/scripted_triggers/*.txt")):
        triggers |= {k for k, _, _ in load(os.path.relpath(f, ROOT)) if k}
    for name in set(re.findall(r"\b(goys40k_\w+) = yes", script)):
        if name not in effects and name not in triggers:
            err(f"scripted effect or trigger {name} is used but not defined")
    for pic in set(re.findall(r'picture = "(GFX_portrait_\w+)"', script)):
        if pic not in sprites:
            err(f"unknown portrait {pic}")


def check_unit_models(units):
    """3D unit models: a sub-unit with a goys40k_ sprite needs <sprite>_entity; entities, their
    meshes and attachments must exist, and every .mesh must parse and find its textures.  Skinned
    meshes must use the base game infantry skeleton (tools/data/infantry_skeleton.json)."""
    import json
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import pdx_mesh
    entities, meshes = {}, {}
    for f in glob.glob(os.path.join(ROOT, "gfx/entities/*.asset")):
        for k, _, body in load(os.path.relpath(f, ROOT)):
            if k == "entity":
                entities[first(body, "name")] = body
    for f in glob.glob(os.path.join(ROOT, "gfx/entities/*.gfx")):
        for k, _, body in load(os.path.relpath(f, ROOT)):
            if k == "objectTypes":
                for kk, _, mb in body:
                    if kk == "pdxmesh":
                        meshes[first(mb, "name")] = first(mb, "file")
    for u, body in units.items():
        sprite = first(body, "sprite")
        if sprite and sprite.startswith("goys40k_") and f"{sprite}_entity" not in entities:
            err(f"sub-unit {u}: no entity {sprite}_entity for its sprite")
    skeleton = [b["name"] for b in json.load(open(os.path.join(REPO, "tools/data/infantry_skeleton.json")))["bones"]]
    for name, body in entities.items():
        mesh = first(body, "pdxmesh")
        if mesh not in meshes:
            err(f"entity {name}: unknown pdxmesh {mesh}")
        for a in get(body, "attach"):
            for k, _, target in a:
                if k != "name" and target not in entities:
                    err(f"entity {name}: attaches unknown entity {target}")
    for mname, rel in meshes.items():
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            err(f"pdxmesh {mname}: missing file {rel}")
            continue
        tree = pdx_mesh.read(open(path, "rb").read())
        for n in tree.walk():
            mat = n.child("material")
            if mat is None:
                continue
            for key in ("diff", "n", "spec"):
                tex = mat.prop(key)
                if tex and not os.path.exists(os.path.join(os.path.dirname(path), tex[0])):
                    err(f"{rel}: missing texture {tex[0]}")
            skin = n.child("skin")
            if skin is not None:
                sk = next((c for c in tree.walk() if c.name == "skeleton"), None)
                if sk is None or [b.name for b in sk.children] != skeleton:
                    err(f"{rel}: skinned mesh without the base game infantry skeleton")
                ix = skin.prop("ix")
                if ix and max(ix) >= len(skeleton):
                    err(f"{rel}: bone index out of range")


def main():
    check_launcher_files()

    # ---- modules ---------------------------------------------------------
    modules = {}
    for mod_file in sorted(glob.glob(os.path.join(ROOT, "common/units/equipment/modules/goys40k_*.txt"))):
        for k, _, v in first(load(os.path.relpath(mod_file, ROOT)), "equipment_modules", []):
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
    equipment = {}
    for eq_file in sorted(glob.glob(os.path.join(ROOT, "common/units/equipment/goys40k_*.txt"))):
        for k, _, v in first(load(os.path.relpath(eq_file, ROOT)), "equipments", []):
            if k in equipment:
                err(f"duplicate equipment {k}")
            equipment[k] = v
    archetypes = {k for k, v in equipment.items() if first(v, "is_archetype") == "yes"}
    designable = {}  # archetype -> {slot: [categories]}
    for a in sorted(archetypes):
        arch = equipment[a]
        if not get(arch, "module_slots"):
            continue
        slots = {}
        for slot, _, body in first(arch, "module_slots", []):
            slots[slot] = [c for c in values(first(body, "allowed_module_categories", []))]
            for c in slots[slot]:
                if c not in categories:
                    err(f"{a} slot {slot}: category {c} has no modules")
        if len(slots) > 9:
            err(f"{a}: {len(slots)} module slots; the land designer lays out at most 9")
        designable[a] = slots
        for slot, _, mod in first(arch, "default_modules", []):
            if slot not in slots:
                err(f"{a} default_modules: unknown slot {slot}")
            elif mod != "empty":
                if mod not in modules:
                    err(f"{a} default_modules: unknown module {mod}")
                elif first(modules[mod], "category") not in slots[slot]:
                    err(f"{a} default_modules: {mod} not allowed in {slot}")
        for slot in slots:
            if slot not in {k for k, _, _ in first(arch, "default_modules", [])}:
                err(f"{a} default_modules: slot {slot} has no default")
        for lim in get(arch, "module_count_limit"):
            m, c = first(lim, "module"), first(lim, "category")
            if m and m not in modules:
                err(f"{a} module_count_limit: unknown module {m}")
            if c and c not in categories:
                err(f"{a} module_count_limit: unknown category {c}")
    all_slots = {s_: cs for slots in designable.values() for s_, cs in slots.items()}
    if len(all_slots) != sum(len(v) for v in designable.values()):
        err("module slot names must be unique across equipment types")
    used = {c for cs in all_slots.values() for c in cs}
    for c in categories:
        if c not in used:
            err(f"module category {c} is not allowed in any slot")
    slots = all_slots
    for name, body in equipment.items():
        if name in archetypes:
            continue
        if first(body, "archetype") not in archetypes:
            err(f"{name}: unknown archetype {first(body, 'archetype')}")
        p = first(body, "parent")
        if p and p not in equipment:
            err(f"{name}: unknown parent {p}")

    # ---- sub-unit --------------------------------------------------------
    units = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "common/units/goys40k_*.txt"))):
        units.update((k, v) for k, _, v in first(load(os.path.relpath(f, ROOT)), "sub_units", []))
    for name, body in units.items():
        need = [k for k, _, _ in first(body, "need", [])]
        for k in need:
            if k not in archetypes:
                err(f"unit {name}: needs unknown equipment archetype {k}")
        t = first(body, "transport")
        if t and t not in need:
            err(f"unit {name}: transport {t} is not in need")
        for e in values(first(body, "essential", [])):
            if e not in need:
                err(f"unit {name}: essential {e} is not in need")

    # ---- technologies ----------------------------------------------------
    tech_file = "common/technologies/goys40k_astartes.txt"
    raw = first(load(tech_file), "technologies", [])
    consts = {k: v for k, _, v in raw if k and k.startswith("@")}
    techs = {k: v for k, _, v in raw if k and not k.startswith("@")}
    tags = load("common/technology_tags/goys40k_technology_tags.txt")
    folders = {k for k, _, _ in first(tags, "technology_folders", [])}
    tech_cats = set(values(first(tags, "technology_categories", [])))
    unlocked_modules, unlocked_eq, unlocked_units = {}, set(), set()
    enabled_buildings = set()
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
        for eb in get(body, "enable_building"):
            enabled_buildings.add(first(eb, "building"))
        for unit in units:
            if any(k == unit for k, _, _ in body):
                pass  # unit stat bonuses are allowed
    for m in modules:
        if m not in unlocked_modules:
            err(f"module {m} is never unlocked by a technology")
        elif len(unlocked_modules[m]) > 1:
            err(f"module {m} unlocked by several techs: {unlocked_modules[m]}")
    for e in equipment:
        if e not in archetypes and e not in unlocked_eq:
            err(f"equipment {e} is never unlocked")
    # battalions can also be unlocked by script (e.g. the Chapter missions)
    script = "".join(open(p, encoding="utf-8").read()
                     for p in glob.glob(os.path.join(ROOT, "common", "**", "*.txt"), recursive=True))
    for u in set(re.findall(r"\bunlock_subunit = (\w+)", script)):
        if u not in units:
            err(f"unlock_subunit: unknown sub-unit {u}")
        unlocked_units.add(u)
    # ... or exist only in divisions spawned from a template made by script (the Primarchs' hero
    # divisions): those templates' regiments, and every create_unit template must be made somewhere
    made = {}
    for m in re.finditer(r'division_template = \{\s*name = "([^"]+)"\s*regiments = \{(.*?)\n\s*\}', script, re.S):
        made[m.group(1)] = re.findall(r"(\w+) = \{ x = \d+ y = \d+ \}", m.group(2))
        for u in made[m.group(1)]:
            if u not in units and u not in VANILLA_SUB_UNITS:
                err(f"division template {m.group(1)}: unknown sub-unit {u}")
            unlocked_units.add(u)
    for t in set(re.findall(r'create_unit = \{\s*division = "(?:[^"\\]|\\.)*?division_template = \\"([^"\\]+)\\"', script)):
        if t not in made:
            err(f"create_unit: division template {t!r} is never made by a division_template effect")
    for target in set(re.findall(r"\badd_unit_bonus = \{ (\w+) = \{", script)):
        if target not in units and not target.startswith("category_"):
            err(f"add_unit_bonus: unknown sub-unit {target}")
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
    projects = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "common/special_projects/projects/goys40k_*.txt"))):
        projects.update({k: v for k, _, v in load(os.path.relpath(f, ROOT)) if k})
    sp_loc = []
    mod_specs = {}
    for f in glob.glob(os.path.join(ROOT, "common/special_projects/specialization/*.txt")):
        mod_specs.update({k: v for k, _, v in load(os.path.relpath(f, ROOT)) if k})
    known_specs = VANILLA_SPECIALIZATIONS | set(mod_specs)
    buildings = {}
    for f in glob.glob(os.path.join(ROOT, "common/buildings/*.txt")):
        buildings.update({k: v for k, _, v in first(load(os.path.relpath(f, ROOT)), "buildings", [])})
    for spec in mod_specs:
        sp_loc += [spec, spec + "_short", spec + "_speed_factor"]
        facilities = [b for b, body in buildings.items()
                      if spec in values(first(body, "specialization", []))]
        if len(facilities) != 1:
            err(f"specialization {spec}: needs exactly one facility building, found {facilities}")
    building_text = "".join(open(p, encoding="utf-8").read() for p in
                            glob.glob(os.path.join(ROOT, "common", "**", "*.txt"), recursive=True))
    for b in enabled_buildings:
        if b not in buildings:
            err(f"enable_building: unknown building {b}")
    for b, body in buildings.items():
        # every mod building is either unlocked by a tech, or built by script (is_buildable = no),
        # or a facility
        if first(body, "is_buildable") == "no":
            if not re.search(rf"type = {b}\b", building_text):
                err(f"building {b}: is_buildable = no but nothing builds it")
        elif b not in enabled_buildings and not values(first(body, "specialization", [])):
            err(f"building {b}: not unlocked by any technology")
        sp_loc += [b, b + "_plural", b + "_desc"]
        for spec in values(first(body, "specialization", [])):
            if spec not in known_specs:
                err(f"building {b}: unknown specialization {spec}")
        if values(first(body, "specialization", [])) and "facility" not in values(first(body, "tags", [])):
            err(f"building {b}: special project facilities need tags = {{ facility }}")
        if not first(body, "icon_frame"):
            err(f"building {b}: no icon_frame")
    decisions = {}
    for f in glob.glob(os.path.join(ROOT, "common/decisions/*.txt")):
        for cat, _, body in load(os.path.relpath(f, ROOT)):
            for d, _, _ in body:
                decisions[d] = cat
    cats = set()
    for f in glob.glob(os.path.join(ROOT, "common/decisions/categories/*.txt")):
        cats |= {k for k, _, _ in load(os.path.relpath(f, ROOT)) if k}
    for d, cat in decisions.items():
        if cat not in cats:
            err(f"decision {d}: unknown category {cat}")
        sp_loc += [d, d + "_desc"]
    sp_loc += sorted(cats)
    for name, body in projects.items():
        sp_loc += [name, name + "_desc"]
        if first(body, "specialization") not in known_specs:
            err(f"project {name}: unknown specialization {first(body, 'specialization')}")
        for k, _, _ in first(body, "breakthrough_cost", []):
            if k not in known_specs:
                err(f"project {name}: breakthrough cost in unknown specialization {k}")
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
    for t, body in techs.items():
        for spec in values(first(body, "special_project_specialization", [])):
            if spec not in known_specs:
                err(f"tech {t}: unknown special_project_specialization {spec}")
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
    strip_frames = None
    for p in glob.glob(os.path.join(ROOT, "interface", "**", "*.gfx"), recursive=True):
        text = open(p, encoding="utf-8-sig").read()
        if os.path.basename(p) == "countrystateview.gfx":
            # base game file overridden for one sprite: the building icon strip
            m = re.search(r'name = "GFX_buildings_strip"\s*textureFile = "([^"]+)"\s*noOfFrames = (\d+)', text)
            if not m:
                err("interface/countrystateview.gfx: GFX_buildings_strip missing - run tools/generate_art.py")
                continue
            sprites["GFX_buildings_strip"] = m.group(1)
            strip_frames = int(m.group(2))
            tex = os.path.join(ROOT, m.group(1))
            if os.path.isfile(tex):
                d = open(tex, "rb").read(32)
                w, h = int.from_bytes(d[16:20], "little"), int.from_bytes(d[12:16], "little")
                if (w, h) != (strip_frames * 46, 46):
                    err(f"building icon strip is {w}x{h}, expected {strip_frames} frames of 46x46")
            vanilla = os.path.join(REPO, "tools", "data", "countrystateview_vanilla.gfx")
            ours = text.splitlines()
            if ours and ours[0].startswith("# Goys40K"):
                ours = ours[3:]  # the generated header
            base = open(vanilla, encoding="utf-8-sig").read().splitlines()
            diff = [i for i, (a, b) in enumerate(zip(ours, base)) if a != b]
            if len(ours) != len(base) or len(diff) != 2:
                err("interface/countrystateview.gfx: must be the base game file with only GFX_buildings_strip "
                    "changed - run tools/generate_art.py")
            continue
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
        key = f"GFX_{first(equipment[e], 'picture')}_medium" if e in archetypes else f"GFX_{e}_medium"
        if key not in sprites:
            err(f"equipment {e} has no picture sprite {key}")
    for proj in projects:
        if f"GFX_{proj}" not in sprites:
            err(f"special project {proj} has no GFX_{proj} icon")
    for spec in mod_specs:
        for key in (f"GFX_{spec}", f"GFX_mapicon_facility_{spec}", f"GFX_technology_{spec}"):
            if key not in sprites:
                err(f"specialization {spec} has no {key} sprite")
    for b, body in buildings.items():
        frame = first(body, "icon_frame")
        if frame and strip_frames and not 1 <= int(frame) <= strip_frames:
            err(f"building {b}: icon_frame {frame} is outside the building icon strip (1-{strip_frames})")
        icon = first(body, "special_icon")
        if icon and icon not in sprites:
            err(f"building {b}: unknown special_icon {icon}")
    for u in units:
        for key in (u, u + "_desc"):
            if key not in loc:
                err(f"sub-unit {u}: missing localisation {key}")
        for suffix in ("_icon_medium", "_icon_medium_white"):
            if f"GFX_unit_{u}{suffix}" not in sprites:
                err(f"sub-unit {u} has no GFX_unit_{u}{suffix} sprite")
    check_unit_models(units)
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

    n_cult = check_imperial_cult(loc, sprites)
    check_countries(loc, sprites)

    # ---- equipment designer layout --------------------------------------
    for a, aslots in sorted(designable.items()):
        dgui = os.path.join(ROOT, "interface", "equipmentdesigner", "tanks", f"goys40k_{a}.gui")
        if not os.path.isfile(dgui):
            err(f"designer GUI for {a} missing: {os.path.relpath(dgui, ROOT)}")
            continue
        text = open(dgui, encoding="utf-8").read()
        names = set(re.findall(r'name = "([^"]+)"', text))
        variants = [e for e in equipment if first(equipment[e], "archetype") == a]
        if f"equipment_designer_{a}" not in names and \
                not all(f"equipment_designer_{v}" in names for v in variants):
            err(f"{a}: designer window equipment_designer_{a} (or one per variant) missing")
        cats = {c for cs in aslots.values() for c in cs}
        for s_ in aslots:
            if s_ not in names:
                err(f"{a} designer GUI has no window for slot {s_}")
            if f"{s_}@highlight" not in names:
                err(f"{a} designer GUI has no highlight for slot {s_}")
        for c in cats:
            # a window per category, or a window per module
            if c not in names and not all(m in names for m in categories[c]):
                err(f"{a} designer GUI has no window for category {c} or its modules")

    # ---- debug mode sets every technology -------------------------------
    debug_rel = "common/decisions/goys40k_debug_decisions.txt"
    if not os.path.isfile(os.path.join(ROOT, debug_rel)):
        err("debug decisions missing - run tools/build_imperial_cult.py")
    else:
        dbg = open(os.path.join(ROOT, debug_rel), encoding="utf-8").read()
        set_techs = set(re.findall(r"^\t+(\w+) = 1$", dbg, re.M))
        for t in techs:
            if t not in set_techs:
                err(f"debug mode does not set tech {t} - run tools/build_imperial_cult.py")

    # ---- every script file parses --------------------------------------
    for p in glob.glob(os.path.join(ROOT, "common", "**", "*.txt"), recursive=True):
        load(os.path.relpath(p, ROOT))

    if errors:
        print(f"{len(errors)} problem(s):")
        for e in errors:
            print("  - " + e)
        sys.exit(1)
    print(f"OK: {len(modules)} modules in {len(categories)} categories, {len(slots)} slots, "
          f"{len(techs)} techs, {len(loc)} localisation keys, {len(sprites)} sprites, "
          f"Imperial Cult window with {n_cult} elements.")


if __name__ == "__main__":
    main()
