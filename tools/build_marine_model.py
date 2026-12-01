#!/usr/bin/env python3
"""Build the Space Marine 3D unit model (map units of the Space Marine battalions).

Needs Blender as a Python module:  pip install bpy numpy pillow scikit-image   (then run this file
with that Python; about fifteen minutes).  Writes, inside goys40k/gfx/models/units/goys40k/:
  space_marine.mesh                      the power-armoured Space Marine
  space_marine_bolter.mesh               his boltgun (muzzle and cartridge locators)
  space_marine[_bolter]_{diffuse,normal,specular}.dds
The boltgun is designed in tools/bolter_design.py; --bolter rebuilds only it (a few minutes).

How it is made, like a game artist's asset:
  * tools/marine_geometry.py models every armour piece as a signed distance field: rounded
    boxes, superellipsoids and tubes combined with booleans and smooth blends, plates as shells
    with a real thickness and chamfered edges, panel lines, vents and grilles cut into them, rims,
    ridges, layered plates, rivets and relief decals raised from them.  Marching cubes on a fine
    grid make the sculpt (about 9 million triangles); on a coarse grid, reduced by Blender's
    decimation to a budget per part, the game mesh.
  * The game mesh is skinned to the base game's infantry skeleton (tools/data/
    infantry_skeleton.json), so it plays the base game's infantry animations and holds its weapon
    on the same hand node, and UV unwrapped.
  * Cycles bakes the sculpt onto it: tangent-space normals, ambient occlusion, curvature, paint
    colours and decals, material masks, and wear masks (chipped edges, scratches, dust).
  * The textures are composed from those: chipped paint showing steel, lighter worn edges,
    scratches, grime in the recesses, dust on the legs, tarnished gold; gloss and metalness
    follow.  They use the base game's packing: diffuse RGB; normal map with X in alpha and Y in
    green; specular map with specular in green, metalness in blue and gloss in alpha.

Coordinates: the game's space is left-handed, Y up, units face -Z; Blender's is right-handed, Z
up.  A game point (x, y, z) is Blender (x, z, y) (the model faces -Y, his left is +X); the mirror
flips the triangle winding, texture V is flipped and so is the normal map's green channel.
"""

import io
import math
import os
import struct
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import bolter_design  # noqa: E402
import marine_design as design  # noqa: E402
import marine_geometry as geo  # noqa: E402
import pdx_mesh  # noqa: E402
from marine_geometry import BONE_INDEX, BONES as _BONES_NP, SKELETON  # noqa: E402

OUT_DIR = os.path.join(REPO, "goys40k", "gfx/models/units/goys40k")
PREVIEW_DIR = os.environ.get("GOYS40K_PREVIEW_DIR")          # optional: render previews here
TEX = int(os.environ.get("GOYS40K_MARINE_TEX", "2048"))      # body texture size (baked at twice that)
BONES = {k: Vector(v) for k, v in _BONES_NP.items()}

# ---- paint and materials (sRGB values as they end up in the diffuse map) --------------------------
STEEL = (0.52, 0.53, 0.55)
DUST = (0.46, 0.41, 0.33)
GRIME = (0.10, 0.08, 0.06)
# name -> (colour, specular, metalness, gloss, painted: can chip to steel)
MATERIALS = {
    "armour": ((0.042, 0.105, 0.40), 0.6, 0.1, 0.78, True),
    "trim": ((0.66, 0.46, 0.17), 0.85, 0.95, 0.74, True),
    "joint": ((0.055, 0.055, 0.06), 0.30, 0.05, 0.38, False),
    "metal": ((0.48, 0.49, 0.51), 0.70, 0.90, 0.62, False),
    "lens": ((0.92, 0.10, 0.06), 0.95, 0.10, 0.95, False),
    "wax": ((0.45, 0.05, 0.05), 0.45, 0.00, 0.55, False),
    "parchment": ((0.80, 0.74, 0.58), 0.12, 0.00, 0.15, False),
    "leather": ((0.17, 0.105, 0.06), 0.3, 0.00, 0.4, False),
    "cloth": ((0.52, 0.45, 0.33), 0.10, 0.00, 0.12, False),
    "white": ((0.72, 0.7, 0.62), 0.35, 0.05, 0.45, True),
    "gun_casing": ((0.075, 0.075, 0.085), 0.42, 0.45, 0.42, True),
    "copper": ((0.46, 0.2, 0.11), 0.65, 0.85, 0.5, False),
    "steel": ((0.46, 0.47, 0.5), 0.6, 0.5, 0.45, False),
}
GOLD = MATERIALS["trim"][0]
RED = (0.46, 0.035, 0.025)
WHITE = MATERIALS["white"][0]


# --------------------------------------------------------------------------------------------
# decals
# --------------------------------------------------------------------------------------------

def _alpha(img, size, luminance=False):
    """Alpha of the image (times its brightness if luminance: dark lines become holes), cropped to
    its drawing and fitted (aspect kept) in size (w, h)."""
    img = img.convert("RGBA")
    if luminance:
        a = np.asarray(img).astype(np.float32)
        lum = a[..., :3].mean(-1) / 255
        a[..., 3] = a[..., 3] * np.clip((lum - 0.25) / 0.5, 0, 1)
        img = Image.fromarray(a.astype(np.uint8), "RGBA")
    img = img.crop(img.getchannel("A").getbbox())
    w, h = (size, size) if isinstance(size, int) else size
    img.thumbnail((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.alpha_composite(img, ((w - img.width) // 2, (h - img.height) // 2))
    return np.asarray(canvas)[..., 3].astype(np.float32) / 255


def decal_alphas():
    """Alpha arrays (rows top-down) of the decals: the Aquila, a skull, the Chapter mark and the
    tactical arrow."""
    import generate_art
    white = (255, 255, 255, 255)
    skull = generate_art.glyph_picture("skull", 400, 400, line=(0, 0, 0, 255), fill=white, width=2.2)
    mark = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    d = ImageDraw.Draw(mark)
    d.ellipse([110, 110, 290, 290], outline=white, width=34)
    d.ellipse([170, 170, 230, 230], fill=white)
    for side in (-1, 1):
        d.polygon([(200 + side * 100, 200), (200 + side * 190, 120), (200 + side * 170, 190), (200 + side * 195, 215),
                   (200 + side * 160, 250)], fill=white)
    arrow = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    ImageDraw.Draw(arrow).polygon([(200, 50), (350, 210), (275, 210), (275, 350), (125, 350), (125, 210), (50, 210)],
                                  fill=white)
    chapter = generate_art.glyph_picture("ultramarines", 400, 400, line=(255, 255, 255, 255), fill=white)
    star = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    pts = []
    for k in range(24):                                   # a twelve-pointed star with uneven rays
        r = (190 if k % 4 == 0 else 150) if k % 2 == 0 else 78
        a = math.pi * k / 12 + 0.13
        pts.append((200 + r * math.cos(a), 200 + r * math.sin(a)))
    ImageDraw.Draw(star).polygon(pts, fill=white)
    scroll = Image.new("RGBA", (1000, 220), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scroll)
    for k, ch in enumerate("ULTRA"):                      # engraved block capitals
        x0 = 140 + k * 150
        if ch == "U":
            sd.line([(x0, 40), (x0, 170), (x0 + 90, 170), (x0 + 90, 40)], fill=white, width=22)
        elif ch == "L":
            sd.line([(x0, 40), (x0, 170), (x0 + 90, 170)], fill=white, width=22)
        elif ch == "T":
            sd.line([(x0 - 10, 45), (x0 + 100, 45)], fill=white, width=22)
            sd.line([(x0 + 45, 45), (x0 + 45, 175)], fill=white, width=22)
        elif ch == "R":
            sd.line([(x0, 175), (x0, 45), (x0 + 80, 45), (x0 + 90, 100), (x0, 105), (x0 + 95, 175)], fill=white,
                    width=22)
        else:
            sd.line([(x0, 175), (x0 + 45, 40), (x0 + 90, 175)], fill=white, width=22)
            sd.line([(x0 + 20, 125), (x0 + 70, 125)], fill=white, width=18)
    winged = np.asarray(_winged_skull_decal().resize((704, 320), Image.Resampling.LANCZOS)).astype(np.float32) / 255
    return {"aquila": winged, "skull": _alpha(skull, 256, luminance=True),
            "chapter": _alpha(chapter, 256), "arrow": _alpha(arrow, 256), "star": _alpha(star, 256),
            "scroll": np.asarray(scroll.resize((500, 110), Image.Resampling.LANCZOS))[..., 3].astype(np.float32) / 255}


def bl_image(name, alpha):
    img = bpy.data.images.new(name, alpha.shape[1], alpha.shape[0], alpha=True)
    img.colorspace_settings.name = "Non-Color"     # before the pixels: changing it reloads the image
    rgba = np.dstack([np.ones_like(alpha)] * 3 + [alpha])
    img.pixels = np.flipud(rgba).ravel()
    img.pack()
    return img


# --------------------------------------------------------------------------------------------
# Blender objects from the surfaces
# --------------------------------------------------------------------------------------------

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat


def build_object(surfs, name, high):
    """Join the surfaces (game mesh or sculpt) into one object.  The game mesh gets bone vertex
    groups and sharp edges above 40 degrees.  Every vertex keeps its position in the attribute
    "orig" (the paint is evaluated there) and an exploded position: each group of surfaces is moved
    to its own spot so that the bake rays only find that group's sculpt.  Returns
    (object, positions, exploded positions)."""
    verts, faces, fmat, weights, shifts, gouges, stances = [], [], [], {}, [], [], []
    mats = []
    groups = list(dict.fromkeys(s.group for s in surfs))
    off = 0
    for s in surfs:
        if s.lod not in ("both", "high" if high else "low"):
            continue
        v, f = s.mesh(high)
        gouges.append(s.paint_mask if high else np.zeros(len(v)))
        side = getattr(s, "stance_side", None)
        stances.append(design.to_stance(np.asarray(v, np.float32), side) if side else np.zeros((len(v), 3)))
        k = groups.index(s.group)
        shifts.append(np.tile([40.0 * (k % 12 + 1), 40.0 * (k // 12 + 1), 0.0], (len(v), 1)))
        if s.material not in mats:
            mats.append(s.material)
        mi = mats.index(s.material)
        verts.append(v)
        faces.append(np.asarray(f, np.int64) + off)
        fmat.append(np.full(len(f), mi, np.int32))
        if not high:
            for bone, w in geo.weights_for(s.weight, v).items():
                weights.setdefault(bone, []).append((np.arange(off, off + len(v)), w))
        off += len(v)
    P = np.vstack(verts)
    faces, fmat = np.vstack(faces), np.concatenate(fmat)
    me = geo.mesh_from_arrays(name, P, faces)
    attr = me.attributes.new("orig", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", P.astype(np.float32).ravel())
    sa = me.attributes.new("stance", "FLOAT_VECTOR", "POINT")
    sa.data.foreach_set("vector", np.vstack(stances).astype(np.float32).ravel())
    ga = me.attributes.new("gouge", "FLOAT", "POINT")
    ga.data.foreach_set("value", np.concatenate(gouges).astype(np.float32))
    me.polygons.foreach_set("material_index", fmat)
    me.polygons.foreach_set("use_smooth", [True] * len(faces))
    if not high:
        me.set_sharp_from_angle(angle=math.radians(40))
    me.validate()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for m in mats:
        me.materials.append(make_material(m))
    if not high:
        for bone, lists in weights.items():
            idx = np.concatenate([i for i, _ in lists])
            w = np.round(np.concatenate([w for _, w in lists]), 3)
            keep = w > 1e-3
            g = ob.vertex_groups.new(name=bone)
            for val in np.unique(w[keep]):
                g.add(idx[keep & (w == val)].tolist(), float(val), "REPLACE")
    return ob, P, P + np.vstack(shifts)


def set_positions(ob, P):
    ob.data.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
    ob.data.update()


def select_only(*obs, active=None):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or obs[0]


def unwrap(ob, margin=0.003):
    select_only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=margin, area_weight=0.0,
                             scale_to_bounds=False)
    bpy.ops.uv.pack_islands(margin=margin, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")


# --------------------------------------------------------------------------------------------
# bake materials: every material has named Emission nodes for the passes
# --------------------------------------------------------------------------------------------

class Shader:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.attr = self.node("ShaderNodeAttribute")
        self.attr.attribute_name = "orig"
        self.pos = self.attr.outputs["Vector"]
        self.sep = self.node("ShaderNodeSeparateXYZ")
        self.link(self.pos, self.sep.inputs[0])
        self.geo = self.node("ShaderNodeNewGeometry")
        self.nsep = self.node("ShaderNodeSeparateXYZ")
        self.link(self.geo.outputs["Normal"], self.nsep.inputs[0])
        st = self.node("ShaderNodeAttribute")          # the pauldrons' positions in the stance space
        st.attribute_name = "stance"
        self.ssep = self.node("ShaderNodeSeparateXYZ")
        self.link(st.outputs["Vector"], self.ssep.inputs[0])

    def node(self, kind):
        return self.nt.nodes.new(kind)

    def link(self, a, b):
        self.nt.links.new(a, b)

    def val(self, x, sock):
        if isinstance(x, (int, float)):
            sock.default_value = x
        elif isinstance(x, tuple):
            sock.default_value = (*x, 1) if len(x) == 3 else x
        else:
            self.link(x, sock)

    def math(self, op, a, b=None, clamp=False):
        n = self.node("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is not None:
                self.val(x, n.inputs[i])
        return n.outputs[0]

    def mix(self, a, b, fac, blend="MIX"):
        n = self.node("ShaderNodeMix")
        n.data_type = "RGBA"
        n.blend_type = blend
        ins = {i.identifier: i for i in n.inputs}
        self.val(a, ins["A_Color"])
        self.val(b, ins["B_Color"])
        self.val(fac, ins["Factor_Float"])
        return next(o for o in n.outputs if o.identifier == "Result_Color")

    def noise(self, scale, detail=4.0, vector=None):
        n = self.node("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        self.link(vector if vector is not None else self.pos, n.inputs["Vector"])
        return n.outputs["Fac"]

    def smooth(self, e0, e1, x):
        n = self.node("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        n.inputs["From Min"].default_value = e0
        n.inputs["From Max"].default_value = e1
        self.link(x, n.inputs["Value"])
        return n.outputs["Result"]

    def projected(self, img, axis_u, u0, u1, axis_v, v0, v1, facing, sign, sep=None):
        sep = sep or self.sep
        u = self.math("DIVIDE", self.math("SUBTRACT", sep.outputs[axis_u], u0), u1 - u0)
        v = self.math("DIVIDE", self.math("SUBTRACT", sep.outputs[axis_v], v0), v1 - v0)
        comb = self.node("ShaderNodeCombineXYZ")
        self.link(u, comb.inputs[0])
        self.link(v, comb.inputs[1])
        tex = self.node("ShaderNodeTexImage")
        tex.image = img
        tex.extension = "CLIP"
        tex.interpolation = "Cubic"
        self.link(comb.outputs[0], tex.inputs[0])
        face = self.math("MULTIPLY", self.nsep.outputs[facing], sign)
        face = self.math("MULTIPLY", self.math("SUBTRACT", face, 0.3), 3.0, clamp=True)
        return self.math("MULTIPLY", tex.outputs["Alpha"], face)

    def emit(self, name, value):
        em = self.node("ShaderNodeEmission")
        em.name = name
        self.val(value if not isinstance(value, (int, float)) else (value, value, value), em.inputs["Color"])

    def rgb(self, r, g, b):
        c = self.node("ShaderNodeCombineColor")
        for k, x in enumerate((r, g, b)):
            self.val(x, c.inputs[k])
        return c.outputs[0]


def setup_materials(ob, imgs, dust_on=True):
    """Bake outputs of every material: bake_color (paint with decals and variation), bake_mask
    (specular, metalness, gloss), bake_wear (chips, scratches, dust), bake_curv (curvature)."""
    for slot in ob.material_slots:
        mat = slot.material
        if mat.node_tree.nodes.get("bake_color"):
            continue
        name = mat.name.split(".")[0]
        col, spec, metal, gloss, painted = MATERIALS[name]
        sh = Shader(mat)
        color = col
        if name == "armour":
            sep = sh.sep.outputs
            aq = sh.projected(imgs["aquila"], *design.AQUILA)
            outer = sh.math("GREATER_THAN", sh.ssep.outputs[0], 1.3)
            ch = sh.math("MULTIPLY", sh.projected(imgs["chapter"], *design.CHAPTER_PAULDRON, sep=sh.ssep),
                         sh.math("MULTIPLY", outer, sh.math("GREATER_THAN", sep[0], 0.0)))
            kn = sh.math("MULTIPLY", sh.projected(imgs["chapter"], *design.CHAPTER_KNEE),
                         sh.math("LESS_THAN", sep[2], 2.7))
            ar = sh.math("MULTIPLY", sh.projected(imgs["star"], *design.STAR_PAULDRON, sep=sh.ssep),
                         sh.math("MULTIPLY", outer, sh.math("LESS_THAN", sep[0], 0.0)))
            ax = sh.math("ABSOLUTE", sep[0])
            top = sh.math("MULTIPLY", sh.math("GREATER_THAN", sep[2], design.STRIPE_TOP),
                          sh.math("LESS_THAN", sep[1], design.STRIPE_BACK))
            white = sh.math("MULTIPLY", top, sh.math("LESS_THAN", ax, design.STRIPE_WHITE))
            red = sh.math("MULTIPLY", top, sh.math("LESS_THAN", ax, design.STRIPE_RED))
            color = sh.mix(sh.mix(sh.mix(col, GOLD, aq), WHITE, sh.math("MAXIMUM", ch, kn)), WHITE, white)
            color = sh.mix(sh.mix(color, RED, red), RED, ar)          # the veteran's red star
            gold = aq
        else:
            gold = None
        # paint variation: large soft blotches and a fine mottle
        var = sh.math("ADD", sh.math("MULTIPLY", sh.noise(3.0, 3.0), 0.16),
                      sh.math("MULTIPLY", sh.noise(40.0, 2.0), 0.08))
        var = sh.math("ADD", var, 0.88)
        if name in ("armour", "white"):     # a little lighter towards the top, as painted from above
            var = sh.math("MULTIPLY", var, sh.math("ADD", sh.math("MULTIPLY", sh.smooth(1.0, 7.0, sh.sep.outputs[2]),
                                                                   0.12), 0.92))
        if name == "steel":                 # worn: rubbed brighter in patches, fine grain
            var = sh.math("ADD", sh.math("MULTIPLY", sh.smooth(0.35, 0.7, sh.noise(14.0, 4.0)), 0.2),
                          sh.math("ADD", sh.math("MULTIPLY", sh.noise(110.0, 2.0), 0.1), 0.8))
        if name == "leather":               # grain and worn, lighter patches
            var = sh.math("ADD", sh.math("MULTIPLY", sh.noise(160.0, 2.0), 0.22),
                          sh.math("ADD", sh.math("MULTIPLY", sh.noise(6.0, 3.0), 0.25), 0.62))
        if name == "cloth":                 # weave and dirt soaking up from the hem
            weave = sh.math("MULTIPLY", sh.math("SINE", sh.math("MULTIPLY", sh.sep.outputs[0], 900)),
                            sh.math("SINE", sh.math("MULTIPLY", sh.sep.outputs[2], 900)))
            var = sh.math("ADD", sh.math("MULTIPLY", weave, 0.05),
                          sh.math("ADD", sh.math("MULTIPLY", sh.smooth(2.8, 3.6, sh.sep.outputs[2]), 0.22), 0.7))
        color = sh.mix(color, sh.rgb(var, var, var), 1.0, "MULTIPLY")
        if name == "parchment":
            lines = sh.math("MULTIPLY", sh.math("GREATER_THAN", sh.math("SINE", sh.math("MULTIPLY", sh.sep.outputs[2],
                                                                                         260)), 0.6),
                            sh.math("GREATER_THAN", sh.noise(30.0, 2.0), 0.45))
            color = sh.mix(color, (0.22, 0.17, 0.12), sh.math("MULTIPLY", lines, 0.8))
        sh.emit("bake_color", color)
        mask = sh.rgb(spec, metal, gloss)
        if gold is not None:
            mask = sh.mix(mask, (0.75, 0.9, 0.7), gold)
        sh.emit("bake_mask", mask)
        # wear: chipped edges (painted materials), scratches, dust from the ground up
        curv = sh.smooth(0.47, 0.58, sh.geo.outputs["Pointiness"])
        if painted:
            chips = sh.math("MULTIPLY", sh.smooth(0.55, 0.85, curv),
                            sh.math("GREATER_THAN", sh.noise(18.0, 6.0), 0.5))
            spots = sh.math("GREATER_THAN", sh.noise(55.0, 3.0), 0.74)
            chips = sh.math("MAXIMUM", chips, sh.math("MULTIPLY", spots, 0.8))
            gat = sh.node("ShaderNodeAttribute")
            gat.attribute_name = "gouge"
            scr = sh.math("MULTIPLY", gat.outputs["Fac"], 1.5, clamp=True)                  # claw marks
        else:
            chips, scr = 0.0, 0.0
        z = sh.sep.outputs[2]
        dust = sh.math("MULTIPLY", sh.smooth(1.5, 0.05, z), sh.math("ADD", sh.math("MULTIPLY", sh.noise(8.0, 4.0), 0.7),
                                                                      0.3))
        up = sh.math("MULTIPLY", sh.smooth(0.4, 0.9, sh.nsep.outputs[2]), sh.math("MULTIPLY", sh.noise(12.0, 3.0), 0.5))
        dust = sh.math("MINIMUM", sh.math("ADD", dust, up), 1.0)
        if name in ("lens",) or not dust_on:
            dust = 0.0
        sh.emit("bake_wear", sh.rgb(chips, scr, dust))
        sh.emit("bake_curv", sh.rgb(curv, 1.0 if painted else 0.0, curv))


def bake(low, highs, kind, size, samples=1):
    """Bake one pass from the sculpt onto the game mesh; returns a float array (rows top-down)."""
    img = bpy.data.images.new(f"bake_{kind}", size, size, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    for ob in [low] + list(highs):
        for slot in ob.material_slots:
            nt = slot.material.node_tree
            out = nt.nodes.get("Material Output") or nt.nodes.new("ShaderNodeOutputMaterial")
            if kind in ("color", "mask", "wear", "curv"):
                nt.links.new(nt.nodes[f"bake_{kind}"].outputs[0], out.inputs["Surface"])
            elif kind in ("normal", "ao"):
                bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")
                nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
            tex = nt.nodes.get("bake_target") or nt.nodes.new("ShaderNodeTexImage")
            tex.name = "bake_target"
            tex.image = img
            nt.nodes.active = tex
    sc = bpy.context.scene
    sc.cycles.samples = samples
    select_only(*highs, low, active=low)
    kw = dict(use_selected_to_active=True, cage_extrusion=0.06, max_ray_distance=0.15, margin=12,
              use_clear=True)
    if kind == "normal":
        bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", **kw)
    elif kind == "ao":
        sc.world.light_settings.distance = 0.5
        bpy.ops.object.bake(type="AO", **kw)
    else:
        bpy.ops.object.bake(type="EMIT", **kw)
    a = np.empty(size * size * 4, np.float32)          # read without a Python copy (4096^2 images)
    img.pixels.foreach_get(a)
    for ob in [low] + list(highs):
        for slot in ob.material_slots:
            slot.material.node_tree.nodes["bake_target"].image = None
    bpy.data.images.remove(img)
    return np.flipud(a.reshape(size, size, 4)).copy()


def downsample(a, size):
    if a.shape[0] == size:
        return a
    f = a.shape[0] // size
    return a.reshape(size, f, size, f, -1).mean((1, 3))


def scratch_lines(size, seed=7):
    """Fine scratches (texture space): thousands of thin straight lines of random length and
    direction, denser in some areas than in others, and a few long ones."""
    from PIL import ImageFilter
    rng = np.random.default_rng(seed)
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    for _ in range(int(size * size / 230)):
        x, y = rng.uniform(0, size, 2)
        a = rng.uniform(0, math.pi)
        length = size * rng.uniform(0.003, 0.022) * (3.0 if rng.random() < 0.08 else 1.0)
        d.line([(x, y), (x + math.cos(a) * length, y + math.sin(a) * length)], fill=int(rng.uniform(70, 255)),
               width=1)
    lines = np.asarray(img).astype(np.float32) / 255
    field = Image.fromarray((rng.random((32, 32)) * 255).astype(np.uint8)).resize((size, size),
                                                                                    Image.Resampling.BICUBIC)
    field = np.asarray(field.filter(ImageFilter.GaussianBlur(size / 64))).astype(np.float32) / 255
    return lines * np.clip((field - 0.3) * 2.2, 0.15, 1.0)


def compose(p, lighten=1.0, drybrush=0.0):
    """Diffuse, normal and specular maps (uint8 RGBA) from the baked passes; drybrush > 0 catches the
    raised edges in light steel, as a drybrushed model (the boltgun)."""
    col = p["color"][..., :3]
    ao = np.clip(p["ao"][..., :1], 0, 1)
    curv = np.clip(p["curv"][..., :1], 0, 1)
    chips, scr, dust = (np.clip(p["wear"][..., k:k + 1], 0, 1) for k in range(3))
    mask = p["mask"][..., :3]
    convex = np.clip((curv - 0.55) / 0.3, 0, 1)
    cavity = np.clip((0.5 - curv) / 0.25, 0, 1)
    metallic = np.clip((mask[..., 1:2] - 0.6) / 0.3, 0, 1)
    # worn edges: the paint lightens before it chips; chips and scratches show bare steel; polished
    # metal (the gold trim) gets bright edges and dark, tarnished recesses
    paint = col * (1 + 0.45 * convex + 0.35 * metallic * convex) + 0.05 * convex
    paint = paint * (1 - 0.45 * metallic * cavity) + np.array((0.16, 0.1, 0.03)) * 0.45 * metallic * cavity
    steel = np.array(STEEL) * (0.75 + 0.25 * np.clip(curv * 1.4, 0, 1))
    d = paint * (1 - chips) + steel * chips
    # scratches: the clear coat scuffed lighter (faint ones) down to bare steel (claw marks)
    bare = np.array([0.62, 0.64, 0.66])
    scuff = np.clip(scr * 2, 0, 1) * 0.3
    gouge = np.clip(scr * 2 - 1, 0, 1)
    d = d * (1 - scuff) + (d * 1.6 + 0.05) * scuff
    d = d * (1 - 0.85 * gouge) + bare * 0.85 * gouge
    # fine scratches through the clear coat: pale lines on the paint and the gold
    painted = np.clip(p["curv"][..., 1:2], 0, 1)
    lines = scratch_lines(col.shape[0])[..., None] * painted
    d = d * (1 - 0.6 * lines) + (0.42 + 0.5 * d) * 0.6 * lines
    # grime in the recesses, dust on the legs and upper faces, occlusion
    grime = np.clip(cavity * 0.4 + (1 - ao) * 0.2, 0, 0.55)
    d = d * (1 - grime) + np.array(GRIME) * grime
    d = d * (1 - 0.3 * dust) + np.array(DUST) * 0.3 * dust
    if drybrush:
        catch = np.clip((curv - 0.52) / 0.14, 0, 1) * drybrush
        d = d * (1 - catch) + np.array((0.6, 0.61, 0.63)) * catch
    d = d * (0.58 + 0.42 * ao) * lighten
    diffuse = np.dstack([np.clip(d, 0, 1), np.ones(d.shape[:2])])
    # normal map: Blender bakes +Y along +V (up the image); the game's +Y runs down the image
    n = p["normal"][..., :3] * 2 - 1
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    nx, ny = n[..., 0], -n[..., 1]
    normal = np.dstack([ny * 0.5 + 0.5, ny * 0.5 + 0.5, np.zeros_like(nx), nx * 0.5 + 0.5])
    # specular map: chips are bare metal, dust and grime are matte
    spec = mask[..., 0:1] * (1 - chips) + 0.75 * chips
    metal = mask[..., 1:2] * (1 - chips) + 0.9 * chips
    gl = mask[..., 2:3] * (1 - chips) + 0.7 * chips
    gl = gl * (1 - 0.5 * scr) + 0.25 * scr
    gl = gl * (1 - 0.3 * lines)
    rough = np.clip(dust * 0.8 + grime * 0.5, 0, 1)
    spec = spec * (1 - 0.7 * rough) * (0.55 + 0.45 * ao)
    gl = gl * (1 - 0.75 * rough) + 0.1 * convex
    specular = np.dstack([np.zeros(d.shape[:2]), np.clip(spec[..., 0], 0, 1), np.clip(metal[..., 0], 0, 1),
                          np.clip(gl[..., 0], 0, 1)])
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)  # noqa: E731
    return to8(diffuse), to8(normal), to8(specular)


def bake_all(low, high, size, name, lighten=1.0, drybrush=0.0):
    """Bake the passes at twice the texture size, downsample, compose and save the DDS files.
    low and high are (object, positions, exploded positions): the surface passes are baked
    exploded, the occlusion assembled."""
    (lo, lp, lx), (hi, hp, hx) = low, high
    passes = {}
    set_positions(lo, lx)
    set_positions(hi, hx)
    for kind in ("normal", "color", "mask", "wear", "curv"):
        passes[kind] = downsample(bake(lo, [hi], kind, size * 2, 1), size)
        print(f"  baked {name} {kind}", flush=True)
    set_positions(lo, lp)
    set_positions(hi, hp)
    passes["ao"] = bake(lo, [hi], "ao", size, 32)
    print(f"  baked {name} ao", flush=True)
    d, n, s = compose(passes, lighten, drybrush)
    for kind, arr in (("diffuse", d), ("normal", n), ("specular", s)):
        save_dds_dxt5(arr, os.path.join(OUT_DIR, f"{name}_{kind}.dds"))
    return passes, d, s


# --------------------------------------------------------------------------------------------
# the build
# --------------------------------------------------------------------------------------------

def build():
    reset_scene()
    setup_render()
    sc = bpy.context.scene
    sc.cycles.device = "CPU"
    alphas = decal_alphas()
    imgs = {k: bl_image(k, a) for k, a in alphas.items()}

    surfs = design.marine(alphas)
    lowt = build_object(surfs, "space_marine", high=False)
    hight = build_object(surfs, "space_marine_sculpt", high=True)
    low, high = lowt[0], hight[0]
    print(f"marine: game mesh {len(low.data.polygons)} faces, sculpt {len(high.data.polygons)} faces", flush=True)
    unwrap(low)
    setup_materials(low, imgs)
    passes, d, s = bake_all(lowt, hight, TEX, "space_marine")
    buf = mesh_buffers(low, skinned=True)
    write_mesh(os.path.join(OUT_DIR, "space_marine.mesh"),
               [mesh_shape("space_marine", buf, "space_marine", True), collision_shape(buf)],
               locator_nodes(SKELETON["locators"]))
    print(f"space_marine.mesh: {len(buf['p'])} vertices, {len(buf['tri'])} triangles", flush=True)

    glow = build_bolter(imgs, alphas)

    if PREVIEW_DIR:
        high.hide_render = True
        preview_material(low, passes, d, s, "body")
        render_previews(low, glow)


def build_bolter(imgs, alphas):
    """The boltgun (tools/bolter_design.py): mesh, textures and locators; returns the game mesh."""
    gsurfs = bolter_design.bolter(alphas)
    glowt = build_object(gsurfs, "space_marine_bolter", high=False)
    ghight = build_object(gsurfs, "space_marine_bolter_sculpt", high=True)
    glow, ghigh = glowt[0], ghight[0]
    unwrap(glow, margin=0.005)
    setup_materials(glow, imgs, dust_on=False)
    setup_materials(ghigh, imgs, dust_on=False)       # the sculpt has pieces of its own (the reliefs)
    gpasses, gd, gs = bake_all(glowt, ghight, TEX // 2, "space_marine_bolter", lighten=1.1, drybrush=0.75)
    gbuf = mesh_buffers(glow, skinned=False)
    write_mesh(os.path.join(OUT_DIR, "space_marine_bolter.mesh"),
               [mesh_shape("space_marine_bolter", gbuf, "space_marine_bolter", False)],
               locator_nodes(weapon_locators(*bolter_design.locators())))
    print(f"space_marine_bolter.mesh: {len(gbuf['p'])} vertices, {len(gbuf['tri'])} triangles", flush=True)
    ghigh.hide_render = True
    preview_material(glow, gpasses, gd, gs, "gun")
    return glow


def build_bolter_only():
    """python tools/build_marine_model.py --bolter: only the boltgun (a few minutes), with preview
    pictures of it alone."""
    reset_scene()
    setup_render()
    alphas = decal_alphas()
    imgs = {k: bl_image(k, a) for k, a in alphas.items()}
    glow = build_bolter(imgs, alphas)
    if PREVIEW_DIR:
        sc = bpy.context.scene
        sc.cycles.samples = 64
        sc.render.resolution_x, sc.render.resolution_y = 900, 640
        lighting("studio")
        render_views(os.path.join(PREVIEW_DIR, "bolter_side.png"), [(90, 0), (-90, 0)], Vector((0, -1.1, -0.1)),
                     dist=7.5)
        render_views(os.path.join(PREVIEW_DIR, "bolter_3q.png"), [(60, 18), (130, 25), (-35, 30)],
                     Vector((0, -1.1, -0.1)), dist=7.5)


def preview_material(ob, passes, diffuse, specular, name):
    """The baked textures on the game mesh (Blender's own normal bake, gloss as roughness)."""
    def img(arr, key, color=True):
        im = bpy.data.images.new(f"{name}_{key}", arr.shape[1], arr.shape[0], alpha=True, float_buffer=not color)
        if not color:
            im.colorspace_settings.name = "Non-Color"
        a = arr.astype(np.float32)
        if a.max() > 1.5:
            a = a / 255
        im.pixels = np.flipud(a).ravel()
        im.pack()
        return im
    mat = bpy.data.materials.new(f"{name}_preview")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img(diffuse, "diff")
    nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img(passes["normal"], "nrm", color=False)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    ts = nt.nodes.new("ShaderNodeTexImage")
    ts.image = img(specular, "spec", color=False)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(ts.outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[2], bsdf.inputs["Metallic"])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(ts.outputs["Alpha"], inv.inputs[1])
    nt.links.new(inv.outputs[0], bsdf.inputs["Roughness"])
    ob.data.materials.clear()
    ob.data.materials.append(mat)


def make_rig():
    """An armature with the base game's infantry skeleton in its bind pose."""
    sc = bpy.context.scene
    arm = bpy.data.armatures.new("rig")
    rig = bpy.data.objects.new("rig", arm)
    sc.collection.objects.link(rig)
    select_only(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    children = {}
    for b in SKELETON["bones"]:
        if b["pa"] is not None:
            children.setdefault(b["pa"], []).append(b)
    ebones = {}
    for b in SKELETON["bones"]:
        eb = arm.edit_bones.new(b["name"])
        head = BONES[b["name"]]
        kids = children.get(b["ix"], [])
        tail = BONES[kids[0]["name"]] if kids else head + Vector((0, 0, 0.2))
        if (tail - head).length < 0.05:
            tail = head + Vector((0, 0, 0.2))
        eb.head, eb.tail = head, tail
        ebones[b["ix"]] = eb
    for b in SKELETON["bones"]:
        if b["pa"] is not None:
            ebones[b["ix"]].parent = ebones[b["pa"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def pose_world(rig, name, axis, deg):
    """Turn a bone (and its children) about a world axis through its head."""
    pb = rig.pose.bones[name]
    head = pb.matrix.to_translation()
    R = Matrix.Rotation(math.radians(deg), 4, axis)
    pb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ pb.matrix
    bpy.context.view_layer.update()


def stance(rig):
    """The arms lowered as in the base game's stances, the forearms forward."""
    for side, sgn in (("Left", 1), ("Right", -1)):
        pose_world(rig, side + "Arm", "Y", sgn * design.STANCE)
        pose_world(rig, side + "ForeArm", "X", -50)


def render_previews(body, gun):
    """Views in the base game's stance (arms lowered) through an armature with its skeleton (checks
    the weights, the boltgun on the right hand node), close-ups, a marching pose and a map view."""
    sc = bpy.context.scene
    rig = make_rig()
    mod = body.modifiers.new("rig", "ARMATURE")
    mod.object = rig
    gun.parent = rig
    gun.parent_type = "BONE"
    gun.parent_bone = "Right_Hand_node"
    gun.matrix_world = node_matrix_blender("Right_Hand_node")
    stance(rig)
    target = Vector((0, 0, 3.8))
    sc.cycles.samples = 96
    lighting("studio")
    gun.hide_render = True                 # the preview stance is not the game's rifle hold
    render_views(os.path.join(PREVIEW_DIR, "marine_stance.png"), [(0, 6), (35, 12), (160, 12)], target)
    render_views(os.path.join(PREVIEW_DIR, "marine_close.png"), [(22, 8), (-35, 5)], Vector((0, 0, 5.75)),
                 dist=6.0)
    render_views(os.path.join(PREVIEW_DIR, "marine_head.png"), [(0, 4), (35, 8)], Vector((0, -0.1, 6.65)), dist=3.0)
    render_views(os.path.join(PREVIEW_DIR, "marine_legs.png"), [(25, 5), (-150, 10)], Vector((0, 0, 2.2)),
                 dist=8.0)
    gun.hide_render = False
    pb = rig.pose.bones
    for n, r in (("LeftUpLeg", (-30, 0, 0)), ("RightUpLeg", (25, 0, 0)), ("LeftLeg", (40, 0, 0)),
                 ("back_mid", (8, 0, 10))):
        pb[n].rotation_mode = "XYZ"
        pb[n].rotation_euler = tuple(math.radians(x) for x in r)
    render_views(os.path.join(PREVIEW_DIR, "marine_pose.png"), [(25, 15), (-60, 15)], target)
    sc.render.resolution_x, sc.render.resolution_y = 160, 200
    lighting("map")
    render_views(os.path.join(PREVIEW_DIR, "marine_map.png"), [(20, 55), (-40, 55), (160, 55)], target, dist=24)


# --------------------------------------------------------------------------------------------
# helpers shared with the export
# --------------------------------------------------------------------------------------------

def _node(name, depth, props=(), children=()):
    n = pdx_mesh.Node(name, depth)
    n.props = list(props)
    n.children = list(children)
    return n


def mesh_buffers(ob, skinned):
    """Vertex buffer of the object in game space: positions, normals, tangents, UVs, triangles and
    (if skinned) 4 bone indices and weights per vertex."""
    me = ob.data
    me.calc_loop_triangles()
    uv = me.uv_layers.active.data
    cn = me.corner_normals
    group_bone = {g.index: BONE_INDEX[g.name] for g in ob.vertex_groups}
    keys, verts, tris = {}, [], []
    for lt in me.loop_triangles:
        idx = []
        for li in lt.loops:
            vi = me.loops[li].vertex_index
            n = cn[li].vector
            u = uv[li].uv
            key = (vi, round(u.x, 5), round(u.y, 5), round(n.x, 3), round(n.y, 3), round(n.z, 3))
            if key not in keys:
                keys[key] = len(verts)
                verts.append((vi, (u.x, u.y), (n.x, n.y, n.z)))
            idx.append(keys[key])
        tris.append((idx[0], idx[2], idx[1]))      # the mirror to game space flips the winding
    co = np.array([me.vertices[v[0]].co[:] for v in verts], np.float64)
    P = co[:, [0, 2, 1]]
    N = np.array([v[2] for v in verts])[:, [0, 2, 1]]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    U = np.array([(v[1][0], 1 - v[1][1]) for v in verts])
    T = np.array(tris, np.int64)
    # tangents along +U, bitangent cross(N, T) * w along +V (the base game's convention)
    e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    d1, d2 = U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    tg = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    bg = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    tan, bit = np.zeros_like(P), np.zeros_like(P)
    for k in range(3):
        np.add.at(tan, T[:, k], tg)
        np.add.at(bit, T[:, k], bg)
    tan -= N * np.einsum("ij,ij->i", tan, N)[:, None]
    bad = np.linalg.norm(tan, axis=1) < 1e-9
    tan[bad] = np.cross(N[bad], [0, 1, 0]) + 1e-6
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    w = np.where(np.einsum("ij,ij->i", np.cross(N, tan), bit) < 0, -1.0, 1.0)
    TA = np.hstack([tan, w[:, None]])
    out = dict(p=P, n=N, ta=TA, u0=U, tri=T)
    if skinned:
        IX = np.full((len(verts), 4), -1, np.int64)
        W = np.zeros((len(verts), 4))
        for k, v in enumerate(verts):
            gw = sorted(((group_bone[g.group], g.weight) for g in me.vertices[v[0]].groups if g.weight > 1e-4),
                        key=lambda x: -x[1])[:4]
            if not gw:
                gw = [(BONE_INDEX["back_mid"], 1.0)]
            tot = sum(x[1] for x in gw)
            for j, (b, wt) in enumerate(gw):
                IX[k, j], W[k, j] = b, wt / tot
        out.update(ix=IX, w=W)
    return out


def mesh_shape(name, buf, texture_base, skinned):
    fl = lambda a: [float(x) for x in np.asarray(a).ravel()]  # noqa: E731
    it = lambda a: [int(x) for x in np.asarray(a).ravel()]   # noqa: E731
    material = _node("material", 4, [("shader", "s", ["PdxMeshAdvanced"]),
                                     ("diff", "s", [f"{texture_base}_diffuse.dds"]),
                                     ("n", "s", [f"{texture_base}_normal.dds"]),
                                     ("spec", "s", [f"{texture_base}_specular.dds"])])
    aabb = _node("aabb", 4, [("min", "f", fl(buf["p"].min(0))), ("max", "f", fl(buf["p"].max(0)))])
    children = [aabb, material]
    if skinned:
        children.append(_node("skin", 4, [("bones", "i", [4]), ("ix", "i", it(buf["ix"])), ("w", "f", fl(buf["w"]))]))
    mesh = _node("mesh", 3, [("p", "f", fl(buf["p"])), ("n", "f", fl(buf["n"])), ("ta", "f", fl(buf["ta"])),
                             ("u0", "f", fl(buf["u0"])), ("tri", "i", it(buf["tri"]))], children)
    shape_children = [mesh]
    if skinned:
        shape_children.append(skeleton_node(zero=False))
    return _node(f"{name}:MeshShape", 2, [], shape_children)


def skeleton_node(zero):
    bones = []
    for b in SKELETON["bones"]:
        props = [("ix", "i", [b["ix"]])]
        if b["pa"] is not None:
            props.append(("pa", "i", [b["pa"]]))
        props.append(("tx", "f", [0.0] * 12 if zero else [float(x) for x in b["tx"]]))
        bones.append(_node(b["name"], 4, props))
    return _node("skeleton", 3, [], bones)


def collision_shape(buf):
    lo, hi = buf["p"].min(0), buf["p"].max(0)
    lo = [lo[0] * 0.55, 0.0, lo[2] * 0.7]
    hi = [hi[0] * 0.55, hi[1] * 0.95, hi[2] * 0.7]
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    p = [x0, y0, z0, x1, y0, z0, x0, y1, z0, x1, y1, z0, x0, y1, z1, x1, y1, z1, x0, y0, z1, x1, y0, z1]
    tri = [0, 2, 1, 2, 3, 1, 2, 4, 3, 4, 5, 3, 4, 6, 5, 6, 7, 5, 6, 0, 7, 0, 1, 7, 1, 3, 7, 3, 5, 7, 6, 4, 0, 4, 2, 0]
    mesh = _node("mesh", 3, [("p", "f", [float(v) for v in p]), ("tri", "i", tri)],
                 [_node("aabb", 4, [("min", "f", [float(v) for v in lo]), ("max", "f", [float(v) for v in hi])]),
                  _node("material", 4, [("shader", "s", ["Collision"])])])
    return _node("collisionShape", 2, [], [mesh, skeleton_node(zero=True)])


def locator_nodes(locs):
    out = []
    for loc in locs:
        out.append(_node(loc["name"], 2, [(n, t, v) for n, t, v in loc["props"]]))
    return _node("locator", 1, [], out)


def write_mesh(path, shapes, locators=None):
    root = _node("", 0, [("pdxasset", "i", [1, 0])], [_node("object", 1, [], shapes)])
    if locators is not None:
        root.children.append(locators)
    data = pdx_mesh.write(root)
    assert pdx_mesh.write(pdx_mesh.read(data)) == data
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return root




def save_dds_dxt5(arr, path):
    img = Image.fromarray(arr, "RGBA")
    levels, payload = 0, bytearray()
    w, h = img.size
    while True:
        import io
        buf = io.BytesIO()
        img.resize((w, h), Image.Resampling.LANCZOS if levels else Image.Resampling.NEAREST).save(
            buf, "DDS", pixel_format="DXT5")
        data = buf.getvalue()
        payload += data[128:]
        levels += 1
        if w == 1 and h == 1:
            break
        w, h = max(1, w // 2), max(1, h // 2)
    W, H = img.size
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000      # caps height width pixelformat mipmapcount linearsize
    header = struct.pack("<4sIIIIIII44sIIIIIIIIIIIII", b"DDS ", 124, flags, H, W, max(1, (W + 3) // 4) * 16 * max(1, (H + 3) // 4),
                         0, levels, b"\0" * 44, 32, 0x4, 0x35545844, 0, 0, 0, 0, 0,
                         0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + payload)




def setup_render(res=(520, 640)):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 24
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.film_transparent = False
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    # map lighting (like the game's: a high sun and a bright sky) and studio lighting (a dark
    # backdrop, a key light and a rim light that move with the camera)
    lights = {}
    for key, energy, rot, parent in (("map_sun", 3.5, (45, 10, -30), None), ("key", 5.5, (-35, -40, 0), co),
                                     ("fill", 0.5, (-10, 50, 0), co), ("rim", 9.0, (-150, -35, 0), co)):
        sun = bpy.data.lights.new(key, "SUN")
        sun.energy = energy
        sun.angle = math.radians(8)
        so = bpy.data.objects.new(key, sun)
        sc.collection.objects.link(so)
        so.parent = parent
        so.rotation_euler = tuple(math.radians(x) for x in rot)
        lights[key] = so
    lights["rim"].data.color = (0.8, 0.88, 1.0)
    sc["lights"] = list(lights)
    lighting("map")
    return co


def lighting(mode):
    """'map' or 'studio' lighting for the previews."""
    sc = bpy.context.scene
    bg = sc.world.node_tree.nodes["Background"]
    studio = mode == "studio"
    bg.inputs[0].default_value = (0.035, 0.037, 0.045, 1) if studio else (0.32, 0.34, 0.38, 1)
    bg.inputs[1].default_value = 0.6 if studio else 0.8
    for name in sc["lights"]:
        bpy.data.objects[name].hide_render = (name == "map_sun") == studio


def render_views(path, views, target=Vector((0, 0, 3.7)), dist=15.5, lens=55):
    """views: [(azimuth degrees, elevation degrees)] - renders them side by side into path."""
    sc = bpy.context.scene
    co = sc.camera
    co.data.lens = lens
    imgs = []
    for k, (az, el) in enumerate(views):
        a, e = math.radians(az), math.radians(el)
        co.location = target + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
        direction = target - co.location
        co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        tmp = path + f".{k}.png"
        sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        imgs.append(Image.open(tmp).convert("RGB"))
        os.remove(tmp)
    sheet = Image.new("RGB", (sum(i.width for i in imgs), imgs[0].height))
    x = 0
    for i in imgs:
        sheet.paste(i, (x, 0))
        x += i.width
    sheet.save(path)




def weapon_locators(muzzle, cartridge):
    """The base game rifle's locators (rotation and particle scale) moved to the boltgun."""
    out = []
    for loc in SKELETON["weapon_locators"]:
        props = {n: (t, list(v)) for n, t, v in loc["props"]}
        p = muzzle if loc["name"] == "muzzle" else cartridge
        tx = np.array(props["tx"][1]).reshape(4, 4)
        scale = np.linalg.norm(tx[0, :3])
        tx[3, :3] = np.array(p) * scale
        props["p"] = ("f", [float(x) for x in p])
        props["tx"] = ("f", [float(x) for x in tx.ravel()])
        out.append(dict(name=loc["name"], props=[[n, props[n][0], props[n][1]] for n in ("p", "q", "tx")]))
    return out




def node_matrix_blender(name):
    """World matrix (Blender space) of a skeleton node in bind pose, from its inverse bind
    transform (v_local = v_world @ R + T in game space)."""
    b = next(b for b in SKELETON["bones"] if b["name"] == name)
    m = np.array(b["tx"]).reshape(4, 3)
    A = np.linalg.inv(m[:3]).T                 # v_world = A @ (v_local - T)
    bvec = -A @ m[3]
    S = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
    Ab, bb = S @ A @ S, S @ bvec
    M = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            M[i][j] = Ab[i, j]
        M[i][3] = bb[i]
    return M




def _winged_skull_decal(size=(880, 400)):
    """The Ultramarines' winged skull of the breastplate (the skull itself is modelled): two wings
    of long primaries rising outwards with a layer of coverts, from a horseshoe frame round the
    skull.  Not cropped: its frame is centred where the modelled skull is (AQUILA)."""
    W, H = size
    S = 2
    img = Image.new("L", (W * S, H * S), 0)
    d = ImageDraw.Draw(img)
    cx, cy = W / 2, H * 0.695

    def feather(base, ang, length, w0, side):
        a = math.radians(ang)
        ux, uy = side * math.cos(a), -math.sin(a)
        nx, ny = -uy, ux
        pts_l, pts_r = [], []
        for k in range(9):
            t = k / 8
            bend = 0.08 * length * t * t                      # the tips curl up a little
            px = base[0] + ux * length * t + side * 0.0
            py = base[1] + uy * length * t - bend
            w = w0 * (1 - 0.75 * t) * (0.6 + 0.4 * math.sin(math.pi * min(1.0, t * 1.6 + 0.2)))
            pts_l.append(((px + nx * w / 2) * S, (py + ny * w / 2) * S))
            pts_r.append(((px - nx * w / 2) * S, (py - ny * w / 2) * S))
        poly = pts_l + pts_r[::-1]
        d.polygon(poly, fill=255)
        d.line(pts_l + [pts_l[0]], fill=0, width=3 * S)        # a gap above each feather

    for side in (-1, 1):
        for k in reversed(range(7)):                           # primaries, highest first
            base = (cx + side * (70 + 6 * k), 232 - 6 * k)
            feather(base, 6 + 6 * k, 360 - 15 * k, 34, side)
        for k in reversed(range(5)):                           # coverts over their roots
            base = (cx + side * (62 + 8 * k), 246 - 5 * k)
            feather(base, 12 + 7 * k, 175 - 12 * k, 30, side)
    r = 86
    d.arc([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], start=-35, end=215, fill=255, width=20 * S)
    for a in (-35, 215):                                       # flared ends of the horseshoe
        ex, ey = cx + (r - 10) * math.cos(math.radians(a)), cy + (r - 10) * math.sin(math.radians(a))
        d.ellipse([(ex - 16) * S, (ey - 16) * S, (ex + 16) * S, (ey + 16) * S], fill=255)
    return img.resize(size, Image.Resampling.LANCZOS)


def _aquila_decal(size=(880, 400)):
    """The Imperial Aquila of the breastplate: a double-headed eagle with compact wings of three
    layered rows of feathers (the image has the aspect of the area it is projected on)."""
    W, H = size
    S = 2
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = W * S / 2, H * S * 0.44
    white = (255, 255, 255, 255)
    for side in (-1, 1):
        for row, (n, reach, drop, width) in enumerate(((6, 0.40, 0.0, 20), (5, 0.3, 0.25, 17), (4, 0.2, 0.5, 15))):
            for k in range(n):               # each row of feathers fans out and down from the shoulder
                t = k / (n - 1)
                root = (cx + side * S * (40 + 14 * row), cy + S * (10 + 46 * row + 10 * t))
                ang = math.radians(22 - 70 * t - 12 * row)
                length = W * S * (reach - 0.08 * t)
                tip = (root[0] + side * length * math.cos(ang), root[1] - length * math.sin(ang) + S * drop * 40)
                w = S * width * (1 - 0.35 * t)
                nx, ny = -(tip[1] - root[1]), tip[0] - root[0]
                nl = math.hypot(nx, ny) or 1
                nx, ny = nx / nl * w, ny / nl * w
                mid = ((root[0] * 0.4 + tip[0] * 0.6), (root[1] * 0.4 + tip[1] * 0.6))
                d.polygon([(root[0] + nx * 0.7, root[1] + ny * 0.7), (mid[0] + nx, mid[1] + ny), tip,
                           (mid[0] - nx * 0.7, mid[1] - ny * 0.7), (root[0] - nx * 0.7, root[1] - ny * 0.7)],
                          fill=white)
        hx, hy = cx + side * S * 44, cy - S * 58                     # the two heads, looking outward
        d.ellipse([hx - S * 34, hy - S * 32, hx + S * 34, hy + S * 32], fill=white)
        d.polygon([(hx + side * S * 20, hy - S * 16), (hx + side * S * 70, hy + S * 6), (hx + side * S * 16, hy + S * 22)],
                  fill=white)
    d.rounded_rectangle([cx - S * 42, cy - S * 44, cx + S * 42, cy + S * 170], radius=S * 30, fill=white)
    return img.resize(size, Image.Resampling.LANCZOS)




if __name__ == "__main__":
    build_bolter_only() if "--bolter" in sys.argv else build()
