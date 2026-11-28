"""Panel-style equipment designer layouts (shared by the art tools).

The equipment designer preview is 508 x 248 pixels.  A layout splits it into
panels; each module slot owns one panel, and every module that fits the slot
gets a window named after the module, showing its picture in that panel
(the game shows the window whose name matches the fitted module).  An
optional chassis panel shows a picture of the equipment variant itself, in
which case one designer window is generated per variant.
"""

import re

W, H = 508, 248

LAYOUTS = {
    "astartes_wargear": {
        "panels": {
            "primary": (4, 4, 168, 84),
            "melee": (4, 88, 168, 166),
            "sidearm": (4, 170, 168, 244),
            "armour": (172, 4, 336, 244),
            "backpack": (340, 4, 504, 84),
            "wg1": (340, 88, 420, 164),
            "wg2": (424, 88, 504, 164),
            "wg3": (340, 168, 420, 244),
            "wg4": (424, 168, 504, 244),
        },
        "slots": {
            "astartes_primary_weapon_slot": "primary",
            "astartes_melee_weapon_slot": "melee",
            "astartes_sidearm_slot": "sidearm",
            "astartes_armour_slot": "armour",
            "astartes_backpack_slot": "backpack",
            "astartes_wargear_slot_1": "wg1",
            "astartes_wargear_slot_2": "wg2",
            "astartes_wargear_slot_3": "wg3",
            "astartes_wargear_slot_4": "wg4",
        },
        "chassis": None,
    },
    "astartes_dreadnought": {
        "panels": {
            "left_arm": (4, 4, 168, 122),
            "right_arm": (4, 126, 168, 244),
            "chassis": (172, 4, 336, 244),
            "plating": (340, 4, 504, 62),
            "pilot": (340, 66, 504, 124),
            "carapace": (340, 128, 504, 186),
            "sys1": (340, 190, 420, 244),
            "sys2": (424, 190, 504, 244),
        },
        "slots": {
            "astartes_dread_left_arm_slot": "left_arm",
            "astartes_dread_right_arm_slot": "right_arm",
            "astartes_dread_plating_slot": "plating",
            "astartes_dread_pilot_slot": "pilot",
            "astartes_dread_carapace_slot": "carapace",
            "astartes_dread_system_slot_1": "sys1",
            "astartes_dread_system_slot_2": "sys2",
        },
        "chassis": "chassis",
    },
}


def read_slots(equipment_text, archetype):
    """slot -> allowed categories for an archetype, from an equipment file."""
    m = re.search(r"\n\t" + archetype + r" = \{(.*?)\n\t\}", equipment_text, re.S)
    if not m:
        raise ValueError(f"archetype {archetype} not found")
    slots = {}
    for s in re.finditer(r"\t\t\t(\w+) = \{\s*required = \w+\s*allowed_module_categories = \{([^}]*)\}",
                         m.group(1)):
        slots[s.group(1)] = s.group(2).split()
    return slots


def read_module_categories(module_text):
    """module -> category, from a module file."""
    return dict(re.findall(r"\n\t(\w+) = \{\s*\n\t\tabbreviation = \"\w+\"\s*\n\t\tcategory = (\w+)", module_text))


def build(archetype, variants, slot_cats, module_cat, module_img, chassis_img, frame_imgs, sprite):
    """Return the designer .gui text.

    module_img(module, w, h) -> RGBA image for a module in a panel of that size
    chassis_img(variant, w, h) -> RGBA image of the variant (layouts with a chassis panel)
    frame_imgs() -> (base_overlay_508x248, highlight(w, h) function)
    sprite(name, img) -> registers a texture and returns the sprite name
    """
    layout = LAYOUTS[archetype]
    panels, slot_panel = layout["panels"], layout["slots"]
    if set(slot_panel) != set(slot_cats):
        raise ValueError(f"{archetype}: layout slots {sorted(slot_panel)} != equipment slots {sorted(slot_cats)}")
    base_img, highlight_img = frame_imgs(panels)
    base = sprite(f"GFX_{archetype}_ld_base", base_img)
    hl_cache, art_cache = {}, {}

    def hl_sprite(w, h):
        if (w, h) not in hl_cache:
            hl_cache[(w, h)] = sprite(f"GFX_{archetype}_ld_hl_{w}x{h}", highlight_img(w, h))
        return hl_cache[(w, h)]

    def art_sprite(module, w, h):
        if (module, w, h) not in art_cache:
            art_cache[(module, w, h)] = sprite(f"GFX_{archetype}_ld_{module}_{w}x{h}", module_img(module, w, h))
        return art_cache[(module, w, h)]

    def icon(name, spr, pos, t):
        return [f"{t}iconType = {{", f'{t}\tname = "{name}"', f'{t}\tspriteType = "{spr}"',
                f"{t}\tposition = {{ x={pos[0]} y={pos[1]} }}", f"{t}\talwaystransparent = yes", f"{t}}}"]

    def window(name, body, t):
        return ([f"{t}containerWindowType = {{", f'{t}\tname = "{name}"', f"{t}\tposition = {{ x=0 y=0 }}",
                 f"{t}\tsize = {{ width=100% height=100% }}"] + body + [f"{t}}}"])

    slot_lines = []
    for slot, pname in slot_panel.items():
        x0, y0, x1, y1 = panels[pname]
        w, h = x1 - x0 - 6, y1 - y0 - 6
        body = []
        for m in sorted(mm for mm, c in module_cat.items() if c in slot_cats[slot]):
            body += window(m, icon("loadout", art_sprite(m, w, h), (x0 + 3, y0 + 3), "\t\t\t\t\t\t"),
                           "\t\t\t\t\t")
        body += window(f"{slot}@highlight",
                       icon("highlight", hl_sprite(x1 - x0 + 7, y1 - y0 + 7), (x0 - 3, y0 - 3), "\t\t\t\t\t\t"),
                       "\t\t\t\t\t")
        slot_lines += window(slot, body, "\t\t\t\t") + [""]

    def designer_window(name, chassis_sprite):
        out = ["\tcontainerWindowType = {", f'\t\tname = "{name}"', "\t\tposition = { x=0 y=0 }",
               f"\t\tsize = {{ width={W} height={H} }}", ""]
        out += icon("equipment_image_overlay", base, (0, 0), "\t\t")
        if chassis_sprite:
            cx0, cy0, _, _ = panels[layout["chassis"]]
            out += icon("equipment_image", chassis_sprite, (cx0 + 3, cy0 + 3), "\t\t")
        out += ["", "\t\tcontainerWindowType = {", '\t\t\tname = "module_slots"',
                "\t\t\tposition = { x=0 y=0 }", "\t\t\tsize = { width=100% height=100% }", ""]
        out += slot_lines
        out += ["\t\t}", "\t}", ""]
        return out

    lines = ["# Generated - do not edit by hand.", "#",
             f"# Equipment designer for {archetype}: one panel per module slot, showing",
             "# the picture of the fitted module (window named after the module).", "",
             "guiTypes = {"]
    if layout["chassis"]:
        cx0, cy0, cx1, cy1 = panels[layout["chassis"]]
        for v in variants:
            spr = sprite(f"GFX_{v}_ld_chassis", chassis_img(v, cx1 - cx0 - 6, cy1 - cy0 - 6))
            lines += designer_window(f"equipment_designer_{v}", spr)
    else:
        lines += designer_window(f"equipment_designer_{archetype}", None)
    lines.append("}")
    return "\n".join(lines) + "\n"
