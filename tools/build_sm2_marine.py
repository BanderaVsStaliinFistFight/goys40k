#!/usr/bin/env python3
"""Personal build: the Space Marine unit model made from the Space Marine 2 model in the repository
(cc_sm_constructor_soldier.rar, the game's "constructor" soldier with every armour variant).

Run with Blender as a Python module (pip install bpy numpy pillow):

    python tools/build_sm2_marine.py [path/to/cc_sm_constructor_soldier.fbx]

(without an argument it extracts the .rar from the repository root with unar or bsdtar).  It writes
space_marine.mesh and its three textures to art_cache/sm2_marine/; tools/build_official_art.py puts
them into the personal build (build/goys40k).  The model is (c) Saber Interactive / Focus
Entertainment / Games Workshop: the outputs are for that personal build only - art_cache/ and
build/ are never committed.

What it does:
  * keeps the battle-brother's default armour (helmet, gorget, cuirass, pauldrons, arms, belt, hip
    plates, greaves, knee pads, boots, backpack) out of the 251 variant meshes,
  * retargets it to the base game's infantry skeleton: scaled to the skeleton (x2.7, ~7 units tall),
    each limb turned to the skeleton's bind-pose direction and stretched so that the elbows, wrists,
    knees and ankles sit on the skeleton's joints (the shoulders and hips keep their place: a Space
    Marine is broader than the base game's soldier), the fingers closed into a grip for the
    boltgun; the weights of its 229 bones go to the skeleton's 33,
  * removes the faces nothing can see (the undersuit under the plates),
  * reduces every piece to a game-mesh budget (about 18,000 triangles in all, more on the helmet
    and hands),
  * packs the model's own UV islands into one atlas and bakes the full model onto it with Cycles
    (normals, occlusion, curvature, paint, wear) in Ultramarines colours - the model comes without its textures - with
    the Chapter badge on the left pauldron and the tactical arrow on the right.
Set GOYS40K_PREVIEW_DIR to render preview pictures (through the skeleton, holding the boltgun).
"""

import math
import os
import shutil
import subprocess
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_marine_model as bm  # noqa: E402
import marine_geometry as geo  # noqa: E402
import pdx_mesh  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAR = os.path.join(REPO, "cc_sm_constructor_soldier.rar")
OUT = os.path.join(REPO, "art_cache", "sm2_marine")
SRC = os.path.join(OUT, "src")
TARGET_TRIS = int(os.environ.get("GOYS40K_SM2_TRIS", "18000"))
FINGER_CURL = (45, 55, 35)      # degrees at the three finger joints
SCALE = 2.7                     # model metres -> skeleton units (helmet top ~7.05; the base game's soldier 7.06)

# the battle-brother's default armour
PARTS = """
soldier_torso_base soldier_torso_base.001 torso_chest1 torso_chest2 torso_chest3 torso_chest4
torso_l_gauntlet torso_r_gauntlet torso_l_greave torso_r_greave torso_l_pauldron torso_r_pauldron
soldier_cuirasse_02 soldier_cuirasse_02.001 soldier_neck_01
soldier_helmet_01 soldier_helmet_01.001 soldier_helmet_01.002
soldier_shoulder_L_01 soldier_shoulder_R_01
soldier_hand_L_01 soldier_hand_L_01.001 soldier_hand_R_01 soldier_hand_R_01.001
soldier_belt_base soldier_belt_base.001 cmn_R_side_plate_01 cmn_R_side_plate_01.001
soldier_knee_L_01 soldier_knee_R_01
soldier_shin_L_01 soldier_shin_L_01.001 soldier_shin_R_01 soldier_shin_R_01.001
soldier_boot_L_01 soldier_boot_L_01.001 soldier_boot_R_01 soldier_boot_R_01.001
soldier_backpack soldier_backpack_cap_01
""".split()

# triangles per area, relative: the helmet and hands get more, the undersuit less
BUDGET = {"soldier_helmet_01": 5.0, "soldier_helmet_01.001": 3.0, "soldier_neck_01": 2.0,
          "soldier_hand_L_01": 1.8, "soldier_hand_R_01": 1.8, "soldier_hand_L_01.001": 1.3,
          "soldier_hand_R_01.001": 1.3, "soldier_shoulder_L_01": 1.3, "soldier_shoulder_R_01": 1.3,
          "soldier_cuirasse_02": 1.3, "soldier_torso_base": 0.6, "soldier_backpack": 0.8}

# finish (specular, metalness, gloss): satin, battle-worn ceramite rather than polished paint
FINISH = {"armour": (0.28, 0.04, 0.36), "joint": (0.16, 0.03, 0.22), "leather": (0.12, 0.0, 0.2),
          "metal": (0.42, 0.65, 0.4), "lens": (0.6, 0.1, 0.7)}

# paint: by the source material's name, then by the object's
PAINT = [("glass", "lens"), ("undersuit", "joint"), ("belt_0", "leather"), ("caps", "metal")]
PAINT_OBJECT = {"cmn_R_side_plate_01": "armour", "cmn_R_side_plate_01.001": "armour",
                "soldier_shoulder_L_01": "pauldron_l", "soldier_shoulder_R_01": "pauldron_r",
                "soldier_backpack_cap_01": "metal"}


# --------------------------------------------------------------------------------------------
# the skeletons
# --------------------------------------------------------------------------------------------

J = {k: np.asarray(v, float) for k, v in geo.BONES.items()}      # the game skeleton (bind pose)


def skin_map():
    """Model bone -> (transform key, {game bone: weight}).  Bones not listed take their parent's."""
    m = {"CENTRE": ("Hip", {"Hip": 1}), "BACKdown": ("Hip", {"Hip": 0.5, "back_mid": 0.5}),
         "BACKmiddle": ("Hip", {"back_mid": 1}), "BACKup": ("Hip", {"back_mid": 1}),
         "NECK": ("Hip", {"back_mid": 0.5, "head": 0.5}), "HEAD": ("Hip", {"head": 1}),
         "Belt_jiggle": ("Hip", {"Hip": 1})}
    for s, side in (("L", "Left"), ("R", "Right")):
        m.update({
            f"clavicle{s}": ("Hip", {f"{side}Shoulder": 1}),
            f"ARM1{s}": (f"{side}Arm", {f"{side}Arm": 1}),
            f"shoulder_{s}": ("Hip", {f"{side}Arm": 0.85, f"{side}Shoulder": 0.15}),
            f"elbow_{s}": (f"{side}ForeArm", {f"{side}Arm": 0.5, f"{side}ForeArm": 0.5}),
            f"ARM2{s}": (f"{side}ForeArm", {f"{side}ForeArm": 1}),
            f"forearm_{s}": (f"{side}ForeArm", {f"{side}ForeArmRoll": 1}),
            f"HAND{s}": (f"{side}Hand", {f"{side}Hand": 1}),
            f"LEG1{s}": (f"{side}UpLeg", {f"{side}UpLeg": 1}),
            f"Hip_plate_{s}_jiggle": ("Hip", {"Hip": 0.5, f"{side}UpLeg": 0.5}),
            f"LEG2{s}": (f"{side}Leg", {f"{side}Leg": 1}),
            f"knee_{s}": (f"{side}Leg", {f"{side}Leg": 1}),
            f"FOOT1{s}": (f"{side}Foot", {f"{side}Foot": 1}),
            f"FOOT2{s}": (f"{side}ToeBase", {f"{side}ToeBase": 1}),
        })
    m["R_foreArmTw001_jnt"] = ("RightForeArm", {"RightForeArmRoll": 1})
    m["R_foreArmTw002_jnt"] = ("RightForeArm", {"RightForeArmRoll": 1})
    m["R_foreArmTw003_jnt"] = ("RightForeArm", {"RightForeArm": 0.5, "RightForeArmRoll": 0.5})
    return m


def rot_between(a, b):
    """The smallest rotation (3x3) turning direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def retarget_transforms(S):
    """Affine maps (M, t) from the model (metres) to the game skeleton's bind space, one per game
    bone that moves the model: the limbs are turned to the skeleton's directions and stretched
    between joints that sit on the skeleton's (elbows, wrists, knees, ankles in plan) or keep the
    model's place (shoulders, hips)."""
    s = SCALE
    X = {"Hip": (np.eye(3) * s, np.zeros(3))}
    for m, side in (("L", "Left"), ("R", "Right")):
        sh = s * S[f"ARM1{m}"]                                   # shoulder: the model's
        el = J[f"{side}ForeArm"]                                 # elbow and wrist: the skeleton's
        wr = J[f"{side}Hand"]
        hip = s * S[f"LEG1{m}"]
        kn = J[f"{side}Leg"]
        an = np.array([J[f"{side}Foot"][0], J[f"{side}Foot"][1], s * S[f"FOOT1{m}"][2]])   # boots stay on the ground

        def seg(a0, a1, t0, t1):
            d = s * (S[a1] - S[a0])
            R = rot_between(d, t1 - t0)
            k = np.linalg.norm(t1 - t0) / np.linalg.norm(d)
            u = d / np.linalg.norm(d)
            K = np.eye(3) + (k - 1) * np.outer(u, u)               # stretch along the limb only
            M = R @ K * s
            return M, t0 - M @ S[a0]
        X[f"{side}Arm"] = seg(f"ARM1{m}", f"ARM2{m}", sh, el)
        X[f"{side}ForeArm"] = seg(f"ARM2{m}", f"HAND{m}", el, wr)
        R = rot_between(s * (S[f"HAND{m}"] - S[f"ARM2{m}"]), wr - el)
        X[f"{side}Hand"] = (R * s, wr - R @ (s * S[f"HAND{m}"]))   # the hand keeps the forearm's turn
        X[f"{side}UpLeg"] = seg(f"LEG1{m}", f"LEG2{m}", hip, kn)
        X[f"{side}Leg"] = seg(f"LEG2{m}", f"FOOT1{m}", kn, an)
        X[f"{side}Foot"] = (np.eye(3) * s, an - s * S[f"FOOT1{m}"])  # the boot is not tilted
        X[f"{side}ToeBase"] = X[f"{side}Foot"]
        X.update(finger_curl(S, m, X[f"{side}Hand"]))
    return X


def finger_curl(S, m, hand):
    """The fingers (not the thumb) closed into a grip round the weapon: each joint turned about the
    knuckle line, the way the model's fingers already bend a little; then moved with the hand."""
    axis = S[f"{m}2_fing1"] - S[f"{m}5_fing1"]
    axis /= np.linalg.norm(axis)
    d1 = S[f"{m}3_fing2"] - S[f"{m}3_fing1"]
    d2 = S[f"{m}3_fing3"] - S[f"{m}3_fing2"]
    if np.cross(axis, d1) @ d2 < 0:
        axis = -axis
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    Mh, th = hand
    out = {}
    for f in range(2, 6):
        M, t = np.eye(3), np.zeros(3)
        for j, deg in ((1, FINGER_CURL[0]), (2, FINGER_CURL[1]), (3, FINGER_CURL[2])):
            a = math.radians(deg)
            R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
            p = S[f"{m}{f}_fing{j}"]
            M, t = M @ R, M @ (p - R @ p) + t                 # this joint's turn inside the previous ones
            out[f"{m}{f}_fing{j}"] = (Mh @ M, Mh @ t + th)
    return out


# --------------------------------------------------------------------------------------------
# reading the model
# --------------------------------------------------------------------------------------------

def find_fbx():
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".fbx"):
        return sys.argv[1]
    path = os.path.join(SRC, "cc_sm_constructor_soldier.fbx")
    if not os.path.exists(path):
        os.makedirs(SRC, exist_ok=True)
        if shutil.which("unar"):
            subprocess.run(["unar", "-f", "-D", "-o", SRC, RAR], check=True)
        else:
            subprocess.run(["bsdtar", "-xf", RAR, "-C", SRC], check=True)
    return path


def paint_of(obj_name, mat_name):
    if obj_name in PAINT_OBJECT:
        return PAINT_OBJECT[obj_name]
    for key, paint in PAINT:
        if key in mat_name:
            return paint
    return "armour"


class Piece:
    """One source mesh: vertices (game space), triangles, paint per triangle, game-bone weights."""


def read_model(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    S = {b.name: np.array(arm.matrix_world @ b.head_local) * 100 for b in arm.data.bones}
    parent = {b.name: b.parent.name if b.parent else None for b in arm.data.bones}
    smap = skin_map()

    def resolve(name):
        n = name
        while n is not None and n not in smap:
            n = parent.get(n)
        return smap[n] if n else smap["CENTRE"]
    X = retarget_transforms(S)
    keys = list(X)
    bones = [b["name"] for b in geo.SKELETON["bones"]]
    pieces = []
    for name in PARTS:
        ob = bpy.data.objects[name]
        me = ob.data
        W = np.array(ob.matrix_world) * 1.0
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        P = co.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        P = P * 100                                              # metres
        me.calc_loop_triangles()
        T = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", T)
        mi = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("material_index", mi)
        L = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("loops", L)
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        mats = [paint_of(name, s.material.name if s.material else "") for s in ob.material_slots] or ["armour"]
        XW = np.zeros((len(P), len(keys)))                       # transform weights
        BW = np.zeros((len(P), len(bones)))                      # game-bone weights
        gname = {g.index: g.name for g in ob.vertex_groups}
        for v in me.vertices:
            for g in v.groups:
                if g.weight <= 1e-4:
                    continue
                xf, skin = resolve(gname[g.group])
                if gname[g.group] in X:                          # a finger: its own turn
                    xf = gname[g.group]
                XW[v.index, keys.index(xf)] += g.weight
                for b, w in skin.items():
                    BW[v.index, bones.index(b)] += g.weight * w
        none = XW.sum(1) < 1e-6
        XW[none, keys.index("Hip")] = 1
        BW[none, bones.index("back_mid")] = 1
        XW /= XW.sum(1, keepdims=True)
        BW /= BW.sum(1, keepdims=True)
        Q = np.zeros_like(P)
        for k, key in enumerate(keys):
            M, t = X[key]
            Q += XW[:, k:k + 1] * (P @ M.T + t)
        p = Piece()
        p.name, p.v, p.f = name, Q, T.reshape(-1, 3).astype(np.int64)
        p.paint = np.array([mats[min(i, len(mats) - 1)] for i in mi])
        p.uv = uv.reshape(-1, 2)[L].reshape(-1, 3, 2)          # per triangle corner: the model's own UVs
        p.w = BW
        pieces.append(p)
    print(f"read {len(pieces)} pieces, {sum(len(p.f) for p in pieces)} triangles", flush=True)
    return pieces, bones


def weld(p, eps=2e-4):
    """Merge coincident vertices (the source splits them at UV seams and hard edges)."""
    key = np.round(p.v / eps).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    p.v, p.w = p.v[first], p.w[first]
    f = inv[p.f]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    p.f, p.paint, p.uv = f[ok], p.paint[ok], p.uv[ok]


# --------------------------------------------------------------------------------------------
# hidden faces, reduction
# --------------------------------------------------------------------------------------------

def fibonacci(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    a = math.pi * (1 + 5 ** 0.5) * k
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def visible_faces(pieces, n_dirs=160):
    """Per piece, a mask of the triangles a ray from outside can reach (from any of n_dirs
    directions) - the rest (the undersuit under the plates, the insides) is dropped."""
    V = np.vstack([p.v for p in pieces])
    offs = np.cumsum([0] + [len(p.v) for p in pieces])
    F = np.vstack([p.f + o for p, o in zip(pieces, offs[:-1])])
    tree = BVHTree.FromPolygons(V.tolist(), F.tolist(), epsilon=0.0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    cen = (a + b + c) / 3
    D = fibonacci(n_dirs)
    vis = np.zeros(len(F), bool)
    DV = [Vector(d) for d in D]
    for i in range(len(F)):
        dots = D @ n[i]
        o = Vector(cen[i] + n[i] * 1e-3)
        for j in np.argsort(-dots):
            if dots[j] <= 0.02:                 # only the front: the game draws no back faces
                break
            if tree.ray_cast(o, DV[j])[0] is None:
                vis[i] = True
                break
    out, k = [], 0
    for p in pieces:
        out.append(vis[k:k + len(p.f)])
        k += len(p.f)
    return out


def grow(f, mask, rings=1):
    """The mask grown by rings of neighbouring triangles (no cracks at the edge of what is seen)."""
    for _ in range(rings):
        vs = np.zeros(f.max() + 1, bool)
        vs[f[mask].ravel()] = True
        mask = mask | vs[f].any(1)
    return mask


def subset(p, mask):
    q = Piece()
    q.name = p.name
    used = np.unique(p.f[mask])
    remap = np.full(len(p.v), -1)
    remap[used] = np.arange(len(used))
    q.v, q.w, q.f, q.paint, q.uv = p.v[used], p.w[used], remap[p.f[mask]], p.paint[mask], p.uv[mask]
    return q


def reduce_piece(p, target):
    """Edge-collapse decimation of a piece; weights and paint carried over from the nearest point of
    the full piece."""
    if len(p.f) <= target * 1.1:
        return p
    v, f, uv = decimate_uv(p, target)
    tree = BVHTree.FromPolygons(p.v.tolist(), p.f.tolist())
    a, b, c = p.v[p.f[:, 0]], p.v[p.f[:, 1]], p.v[p.f[:, 2]]
    W = np.zeros((len(v), p.w.shape[1]))
    for i, x in enumerate(v):
        loc, _, fi, _ = tree.find_nearest(Vector(x))
        if fi is None:
            continue
        loc = np.array(loc)
        A, B, C = a[fi], b[fi], c[fi]                      # barycentric weights
        v0, v1, v2 = B - A, C - A, loc - A
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01 or 1e-12
        bb = (d11 * d20 - d01 * d21) / den
        cc = (d00 * d21 - d01 * d20) / den
        bary = np.clip([1 - bb - cc, bb, cc], 0, 1)
        W[i] = bary @ p.w[p.f[fi]]
    W /= W.sum(1, keepdims=True) + 1e-12
    cen = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3
    paint = np.array([p.paint[tree.find_nearest(Vector(x))[2]] for x in cen])
    q = Piece()
    q.name, q.v, q.f, q.w, q.paint, q.uv = p.name, v, f, W, paint, uv
    return q


def decimate_uv(p, target):
    """Blender's edge-collapse decimation, which keeps the UV islands (their seams) intact."""
    me = geo.mesh_from_arrays("decimate", p.v, p.f)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", p.uv.astype(np.float32).ravel())
    ob = bpy.data.objects.new("decimate", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("decimate", "DECIMATE")
    mod.ratio = min(1.0, target / max(len(p.f), 1))
    mod.use_collapse_triangulate = True
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m2 = ev.to_mesh()
    m2.calc_loop_triangles()
    V = np.empty(len(m2.vertices) * 3, np.float32)
    m2.vertices.foreach_get("co", V)
    T = np.empty(len(m2.loop_triangles) * 3, np.int32)
    m2.loop_triangles.foreach_get("vertices", T)
    L = np.empty(len(m2.loop_triangles) * 3, np.int32)
    m2.loop_triangles.foreach_get("loops", L)
    uv = np.empty(len(m2.loops) * 2, np.float32)
    m2.uv_layers.active.data.foreach_get("uv", uv)
    ev.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return V.reshape(-1, 3).astype(float), T.reshape(-1, 3), uv.reshape(-1, 2)[L].reshape(-1, 3, 2)


# --------------------------------------------------------------------------------------------
# Blender objects, materials, bake
# --------------------------------------------------------------------------------------------

def to_object(pieces, name, bones, low):
    """One object of the pieces; returns (object, positions, exploded positions) as
    build_marine_model.bake_all wants.  Each piece is its own bake group."""
    paints = sorted({x for p in pieces for x in p.paint})
    V, F, MI, Wt, shifts = [], [], [], [], []
    off = 0
    for k, p in enumerate(pieces):
        V.append(p.v)
        F.append(p.f + off)
        MI.append(np.array([paints.index(x) for x in p.paint], np.int32))
        Wt.append(p.w)
        shifts.append(np.tile([40.0 * (k % 12 + 1), 40.0 * (k // 12 + 1), 0.0], (len(p.v), 1)))
        off += len(p.v)
    P = np.vstack(V)
    me = geo.mesh_from_arrays(name, P, np.vstack(F))
    attr = me.attributes.new("orig", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", P.astype(np.float32).ravel())
    badge = np.vstack([getattr(p, "badge", np.full((len(p.v), 3), -1.0)) for p in pieces])
    me.attributes.new("badge", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", badge.astype(np.float32).ravel())
    me.polygons.foreach_set("material_index", np.concatenate(MI))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if low:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.vstack([p.uv.reshape(-1, 2) for p in pieces])
                                                        .astype(np.float32).ravel())
        me.set_sharp_from_angle(angle=math.radians(40))
    me.validate()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for x in paints:
        me.materials.append(bm.make_material(x))
    if low:
        W = np.vstack(Wt)
        for j, bone in enumerate(bones):
            w = np.round(W[:, j], 3)
            keep = w > 1e-3
            if not keep.any():
                continue
            g = ob.vertex_groups.new(name=bone)
            for val in np.unique(w[keep]):
                g.add(np.nonzero(keep & (w == val))[0].tolist(), float(val), "REPLACE")
    return ob, P, P + np.vstack(shifts)


def pack_atlas(ob, margin=0.0025):
    """One texture atlas from the model's own UV islands: every island scaled to the same texel
    density and packed (overlapping, mirrored islands come apart)."""
    bm.select_only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=margin, rotate=True, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.empty(len(ob.data.loops) * 2, np.float32)
    ob.data.uv_layers.active.data.foreach_get("uv", uv)
    print(f"atlas: uv {uv.min():.3f}..{uv.max():.3f}", flush=True)
    if bm.PREVIEW_DIR:                          # the layout, to check the packing
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (1024, 1024))
        d = ImageDraw.Draw(img)
        uv = uv.reshape(-1, 2)
        for poly in ob.data.polygons:
            d.polygon([(uv[k, 0] * 1023, (1 - uv[k, 1]) * 1023) for k in poly.loop_indices], outline=(150, 170, 255))
        os.makedirs(bm.PREVIEW_DIR, exist_ok=True)
        img.save(os.path.join(bm.PREVIEW_DIR, "atlas.png"))


def add_badges(pieces):
    """The pauldron badges: each pauldron gets a per-vertex "badge" attribute, its position in a frame
    on the pauldron's outward face (u, v in 0..1 over the badge) and how much its normal faces out;
    other pieces get -1.  The frame: the face's mean outward normal (the pauldrons are tilted, as the
    model's arms are raised), centred on its flattest part, upright and read from outside."""
    for p in pieces:
        p.badge = np.full((len(p.v), 3), -1.0)
        if p.name not in ("soldier_shoulder_L_01", "soldier_shoulder_R_01"):
            continue
        sgn = 1 if "_L_" in p.name else -1
        a, b, c = p.v[p.f[:, 0]], p.v[p.f[:, 1]], p.v[p.f[:, 2]]
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1) / 2
        n /= 2 * area[:, None] + 1e-12
        cen = (a + b + c) / 3
        outer = (n[:, 0] * sgn > 0.3) & (cen[:, 0] * sgn > np.percentile(cen[:, 0] * sgn, 50))
        A = (n[outer] * area[outer, None]).sum(0)
        A /= np.linalg.norm(A)
        flat = outer & (n @ A > 0.9)
        C = (cen[flat] * area[flat, None]).sum(0) / area[flat].sum()
        U = np.cross(-A, [0, 0, 1.0])
        U /= np.linalg.norm(U)
        V = np.cross(U, -A)
        r = 0.3
        d = p.v - (C + 0.06 * V)
        vn = vertex_normals(p.v, p.f)
        p.badge = np.stack([d @ U / (2 * r) + 0.5, d @ V / (2 * r) + 0.5, vn @ A], 1)
        print(f"badge {p.name}: centre {np.round(C, 2)}, facing {np.round(A, 2)}", flush=True)


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def setup_bake_materials(ob, imgs):
    """The bake outputs of every paint (as build_marine_model.setup_materials: colour, mask, wear,
    curvature) - Ultramarines blue, black undersuit, red lenses, leather, steel; the badges are
    projected onto the pauldrons."""
    M = bm.MATERIALS
    for slot in ob.material_slots:
        mat = slot.material
        if mat.node_tree.nodes.get("bake_color"):
            continue
        name = mat.name.split(".")[0]
        base = "armour" if name.startswith("pauldron") else name
        col, spec, metal, gloss, painted = M[base]
        spec, metal, gloss = FINISH.get(base, (spec, metal, gloss))
        sh = bm.Shader(mat)
        color = col
        if name.startswith("pauldron"):
            at = sh.node("ShaderNodeAttribute")
            at.attribute_name = "badge"
            sep = sh.node("ShaderNodeSeparateXYZ")
            sh.link(at.outputs["Vector"], sep.inputs[0])
            uv = sh.node("ShaderNodeCombineXYZ")
            sh.link(sep.outputs[0], uv.inputs[0])
            sh.link(sep.outputs[1], uv.inputs[1])
            tex = sh.node("ShaderNodeTexImage")
            tex.image = imgs["chapter"] if name.endswith("_l") else imgs["arrow"]
            tex.extension = "CLIP"
            tex.interpolation = "Cubic"
            sh.link(uv.outputs[0], tex.inputs[0])
            facing = sh.math("MULTIPLY", sh.math("SUBTRACT", sep.outputs[2], 0.45), 4.0, clamp=True)
            color = sh.mix(col, bm.WHITE, sh.math("MULTIPLY", tex.outputs["Alpha"], facing))
        var = sh.math("ADD", sh.math("MULTIPLY", sh.noise(3.0, 3.0), 0.16),
                      sh.math("MULTIPLY", sh.noise(40.0, 2.0), 0.08))
        var = sh.math("ADD", var, 0.88)
        if base == "armour":
            var = sh.math("MULTIPLY", var, sh.math("ADD", sh.math("MULTIPLY", sh.smooth(1.0, 7.0, sh.sep.outputs[2]),
                                                                   0.12), 0.92))
        if base == "leather":
            var = sh.math("ADD", sh.math("MULTIPLY", sh.noise(160.0, 2.0), 0.22),
                          sh.math("ADD", sh.math("MULTIPLY", sh.noise(6.0, 3.0), 0.25), 0.62))
        color = sh.mix(color, sh.rgb(var, var, var), 1.0, "MULTIPLY")
        sh.emit("bake_color", color)
        sh.emit("bake_mask", sh.rgb(spec, metal, gloss))
        curv = sh.smooth(0.47, 0.58, sh.geo.outputs["Pointiness"])
        if painted:
            chips = sh.math("MULTIPLY", sh.smooth(0.68, 0.95, curv), sh.math("GREATER_THAN", sh.noise(18.0, 6.0), 0.56))
            chips = sh.math("MAXIMUM", chips, sh.math("MULTIPLY", sh.math("GREATER_THAN", sh.noise(55.0, 3.0), 0.8),
                                                      0.7))
        else:
            chips = 0.0
        z = sh.sep.outputs[2]
        dust = sh.math("MULTIPLY", sh.smooth(1.5, 0.05, z), sh.math("ADD", sh.math("MULTIPLY", sh.noise(8.0, 4.0), 0.7),
                                                                      0.3))
        up = sh.math("MULTIPLY", sh.smooth(0.4, 0.9, sh.nsep.outputs[2]), sh.math("MULTIPLY", sh.noise(12.0, 3.0), 0.5))
        dust = 0.0 if base == "lens" else sh.math("MINIMUM", sh.math("ADD", dust, up), 1.0)
        sh.emit("bake_wear", sh.rgb(chips, 0.0, dust))
        sh.emit("bake_curv", sh.rgb(curv, 1.0 if painted else 0.0, curv))


def bolter_object():
    """The mod's boltgun (for the previews), read from its .mesh."""
    path = os.path.join(REPO, "goys40k", "gfx", "models", "units", "goys40k", "space_marine_bolter.mesh")
    root = pdx_mesh.read(open(path, "rb").read())
    mesh = next(n for n in root.walk() if n.name == "mesh" and n.prop("p") and n.prop("n"))
    P = np.array(mesh.prop("p")).reshape(-1, 3)[:, [0, 2, 1]]
    T = np.array(mesh.prop("tri")).reshape(-1, 3)[:, [0, 2, 1]]
    me = geo.mesh_from_arrays("gun", P, T)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    mat = bpy.data.materials.new("gun")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.05, 0.05, 0.06, 1)
    me.materials.append(mat)
    ob = bpy.data.objects.new("gun", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def side_views(body):
    """The pauldrons from the side (their badges), in the stance."""
    sc = bpy.context.scene
    rig = body.modifiers["rig"].object
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    bm.stance(rig)
    bpy.data.objects["gun"].hide_render = True
    sc.render.resolution_x, sc.render.resolution_y = 520, 640
    bm.lighting("studio")
    bm.render_views(os.path.join(bm.PREVIEW_DIR, "marine_side.png"), [(75, 10), (-75, 10)], Vector((0, 0, 5.4)),
                    dist=7.0)


def clay_previews(low, high):
    high.hide_render = True
    for slot in low.material_slots:
        name = slot.material.name.split(".")[0]
        col = bm.MATERIALS["armour" if name.startswith("pauldron") else name][0]
        b = slot.material.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1)
        b.inputs["Roughness"].default_value = 0.35
    os.makedirs(bm.PREVIEW_DIR, exist_ok=True)
    bm.render_previews(low, bolter_object())
    side_views(low)


# --------------------------------------------------------------------------------------------
# the build
# --------------------------------------------------------------------------------------------

def build():
    import time
    t0 = time.time()
    pieces, bones = read_model(find_fbx())
    for p in pieces:
        weld(p)
    vis = visible_faces(pieces)
    shown = []
    for p, m in zip(pieces, vis):
        m = grow(p.f, m, 1)
        if m.any():
            shown.append(subset(p, m))
    tot = sum(len(p.f) for p in pieces)
    print(f"visible: {sum(len(p.f) for p in shown)} of {tot} triangles ({round(time.time() - t0)} s)", flush=True)
    area = {p.name: geo.tri_area(p.v, p.f).sum() * BUDGET.get(p.name, 1.0) for p in shown}
    density = TARGET_TRIS / sum(area.values())
    low = [reduce_piece(p, max(40, int(area[p.name] * density))) for p in shown]
    print(f"game mesh: {sum(len(p.f) for p in low)} triangles ({round(time.time() - t0)} s)", flush=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bm.setup_render()
    alphas = bm.decal_alphas()
    imgs = {k: bm.bl_image(k, alphas[k]) for k in ("chapter", "arrow")}
    add_badges(shown)
    lowt = to_object(low, "space_marine", bones, True)
    hight = to_object(shown, "space_marine_sculpt", bones, False)
    lo_ob, hi_ob = lowt[0], hight[0]
    if "--clay" in sys.argv:                   # a quick look at the game mesh through the skeleton
        clay_previews(lo_ob, hi_ob)
        return
    pack_atlas(lo_ob)
    setup_bake_materials(lo_ob, imgs)
    setup_bake_materials(hi_ob, imgs)
    os.makedirs(OUT, exist_ok=True)
    bm.OUT_DIR = OUT
    passes, d, s = bm.bake_all(lowt, hight, bm.TEX, "space_marine")
    buf = bm.mesh_buffers(lo_ob, skinned=True)
    bm.write_mesh(os.path.join(OUT, "space_marine.mesh"),
                  [bm.mesh_shape("space_marine", buf, "space_marine", True), bm.collision_shape(buf)],
                  bm.locator_nodes(geo.SKELETON["locators"]))
    print(f"space_marine.mesh: {len(buf['p'])} vertices, {len(buf['tri'])} triangles, height "
          f"{buf['p'][:, 1].max():.2f} ({round(time.time() - t0)} s)", flush=True)
    if bm.PREVIEW_DIR:
        hi_ob.hide_render = True
        bm.preview_material(lo_ob, passes, d, s, "body")
        bm.render_previews(lo_ob, bolter_object())
        side_views(lo_ob)


if __name__ == "__main__":
    build()
