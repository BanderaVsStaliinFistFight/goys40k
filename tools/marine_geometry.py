"""Geometry of the Space Marine unit model (used by tools/build_marine_model.py).

Hard-surface modelling with signed distance fields (numpy).  Every part is a distance function
built from rounded boxes, superellipsoids, tubes and spheres, combined with booleans and smooth
blends; armour plates are shells with a real thickness and chamfered edges; panel lines, vents,
grilles and slots are cut into the surface; rims, ridges, layered plates, rivets and relief decals
are raised from it.  The sculpt (high poly) is the zero surface of each part meshed by marching
cubes on a fine grid; the game mesh (low poly) is the same surface meshed coarsely and reduced to
a triangle budget by Blender's decimation.  The build bakes the sculpt's detail into the game
mesh's textures.

Blender coordinates: Z up, the marine faces -Y, his left is +X.  The armour is fitted around the
bind pose of the base game's infantry skeleton (tools/data/infantry_skeleton.json).  The limbs
are designed on the left side and mirrored.  In the limbs' frames z runs down the bone and +y is
the front.
"""

import json
import math
import os
from functools import reduce

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
SKELETON = json.load(open(os.path.join(TOOLS, "data", "infantry_skeleton.json")))
HI_VOXEL = float(os.environ.get("GOYS40K_MARINE_VOXEL", "0.007"))        # sculpt grid (units)
LOW_VOXEL = float(os.environ.get("GOYS40K_MARINE_LOW_VOXEL", "0.016"))    # game mesh grid before reduction
LOW_DENSITY = float(os.environ.get("GOYS40K_MARINE_DENSITY", "95"))      # game mesh triangles per unit^2
F32 = np.float32


def _bones():
    out = {}
    for b in SKELETON["bones"]:
        m = np.array(b["tx"]).reshape(4, 3)       # inverse bind: v_local = v_world @ R + T (game space)
        w = -m[3] @ np.linalg.inv(m[:3])
        out[b["name"]] = np.array([w[0], w[2], w[1]])   # game (x, y, z) -> Blender (x, z, y)
    return out


BONES = _bones()
BONE_INDEX = {b["name"]: b["ix"] for b in SKELETON["bones"]}


def B(name):
    return BONES[name].copy()


def V(*a):
    return np.array(a, float)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


# --------------------------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------------------------

class Frame:
    """Local coordinates: origin o, local axes = columns of R (orthonormal)."""

    def __init__(self, o, R):
        self.o = np.asarray(o, float)
        self.R = np.asarray(R, float)
        self._o, self._R = self.o.astype(F32), self.R.astype(F32)

    def __call__(self, P):
        return (P - self._o) @ self._R

    def world(self, L):
        return self.R @ np.asarray(L, float) + self.o

    def dir(self, v):
        return self.R @ np.asarray(v, float)


def frame(o, z, x_hint):
    """z along `z`, x as close to x_hint as possible, y = z cross x."""
    z = unit(z)
    x = np.asarray(x_hint, float)
    x = unit(x - z * x.dot(z))
    return Frame(o, np.stack([x, np.cross(z, x), z], 1))


def euler(o, rx=0.0, ry=0.0, rz=0.0):
    """Frame rotated by rx, then ry, then rz degrees about the world axes."""
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Frame(o, Rz @ Ry @ Rx)


def mirror(P, s):
    """Points of the right side (s = -1) mirrored onto the left, where the limbs are designed."""
    if s > 0:
        return P
    Q = P.copy()
    Q[:, 0] = -Q[:, 0]
    return Q


def absx(P):
    """Both halves of a symmetric part designed as its left half."""
    Q = P.copy()
    Q[:, 0] = np.abs(Q[:, 0])
    return Q


# --------------------------------------------------------------------------------------------
# distance functions (p: local points (N, 3); negative inside)
# --------------------------------------------------------------------------------------------

def _len(a):
    return np.sqrt(np.einsum("ij,ij->i", a, a))


def C(*a):
    return np.array(a, F32)


def sd_sphere(p, r):
    return _len(p) - r


def sd_box(p, half, r=0.0):
    q = np.abs(p) - (np.asarray(half, F32) - r)
    return _len(np.maximum(q, 0)) + np.minimum(q.max(1), 0) - r


def sd_box2(a, b, half, r=0.0):
    """2D rounded rectangle in the coordinates a, b (an infinite prism)."""
    qa, qb = np.abs(a) - (half[0] - r), np.abs(b) - (half[1] - r)
    return np.sqrt(np.maximum(qa, 0) ** 2 + np.maximum(qb, 0) ** 2) + np.minimum(np.maximum(qa, qb), 0) - r


def sd_superq(p, r, n=2.0):
    """Superellipsoid |x/a|^n + |y/b|^n + |z/c|^n = 1 (n = 2 ellipsoid, larger n boxier); first
    order distance estimate."""
    r = np.asarray(r, F32)
    q = np.abs(p) / r + F32(1e-9)
    k = (q ** n).sum(1) ** (1.0 / n)
    g = (q ** (n - 1) / r) * (k ** (1 - n))[:, None]
    return (k - 1) / np.maximum(_len(g), 1e-6)


def sd_radial(p, r, ex=1.0, ey=1.0):
    """Infinite tube along local z with an elliptic section of radius r (r may be a function of z)."""
    rr = r(p[:, 2]) if callable(r) else r
    k = np.sqrt((p[:, 0] / ex) ** 2 + (p[:, 1] / ey) ** 2)
    return (k - rr) * min(ex, ey)


def slab(x, x0, x1):
    return np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2


def sd_tube(p, z0, z1, r, ex=1.0, ey=1.0, round_=0.0):
    d, c = sd_radial(p, r, ex, ey), slab(p[:, 2], z0, z1)
    return smax(d, c, round_) if round_ else np.maximum(d, c)


def sd_capsule(p, a, b, r):
    a, b = np.asarray(a, F32), np.asarray(b, F32)
    pa, ba = p - a, b - a
    h = np.clip(pa @ ba / ba.dot(ba), 0, 1)
    return _len(pa - h[:, None] * ba) - r


def sd_torus(p, R, r):
    """Torus around local z."""
    q = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) - R
    return np.sqrt(q * q + p[:, 2] ** 2) - r


def plane(p, n, point, depth=0.0):
    """Half-space below the plane with normal n through `point` moved `depth` inward."""
    n = unit(n)
    return p @ n.astype(F32) - F32(n.dot(point) - depth)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k) if k else np.maximum(a, b)


def union(*ds):
    return reduce(np.minimum, ds)


def inter(*ds):
    return reduce(np.maximum, ds)


def cut(d, region, depth):
    """Carve the region (a distance field, negative inside) into the surface, `depth` deep."""
    return np.maximum(d, np.minimum(-region, d + depth))


def raise_(d, region, h):
    """Raise the surface by h inside the region."""
    return np.minimum(d, np.maximum(region, d - h))


def rep(x, period):
    return x - period * np.round(x / period)


def nearest(L, points):
    """Distance to the nearest of a few points (for studs and rivets)."""
    d = np.full(len(L), 9.0, F32)
    for c in points:
        d = np.minimum(d, _len(L - c))
    return d


# --------------------------------------------------------------------------------------------
# decals and claw marks
# --------------------------------------------------------------------------------------------

class Decal:
    """Alpha of a decal image projected on a plane: u along axis_u in [u0, u1], v along axis_v
    (the build paints with the same projections)."""

    def __init__(self, alpha, axis_u, u0, u1, axis_v, v0, v1, facing, sign):
        self.a = alpha.astype(np.float32)   # rows top-down
        self.au, self.u0, self.u1 = axis_u, u0, u1
        self.av, self.v0, self.v1 = axis_v, v0, v1
        self.facing, self.sign = facing, sign

    def __call__(self, P):
        u = (P[:, self.au] - self.u0) / (self.u1 - self.u0)
        v = (P[:, self.av] - self.v0) / (self.v1 - self.v0)
        h, w = self.a.shape
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        x = np.clip(u * (w - 1), 0, w - 1)
        y = np.clip((1 - v) * (h - 1), 0, h - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        fx, fy = x - x0, y - y0
        s = (self.a[y0, x0] * (1 - fx) * (1 - fy) + self.a[y0, x1] * fx * (1 - fy) +
             self.a[y1, x0] * (1 - fx) * fy + self.a[y1, x1] * fx * fy)
        return (s * inside).astype(F32)


def claws(c, along, normal, n=3, spacing=0.045, length=0.22, width=0.009):
    """Claw marks: n parallel straight scrapes through the surface point c (normal `normal`).
    Returns mask(P) -> 0..1."""
    normal = unit(normal)
    along = unit(np.asarray(along, float) - normal * normal.dot(along))
    across = np.cross(normal, along)
    c = np.asarray(c, float)

    def mask(P):
        out = np.zeros(len(P), F32)
        for k in range(n):
            ck = c + across * (k - (n - 1) / 2) * spacing + along * (k % 2) * 0.03
            Q = P - ck.astype(F32)
            t, a, h = Q @ along.astype(F32), Q @ across.astype(F32), Q @ normal.astype(F32)
            half = length * (0.5 - 0.12 * abs(k - (n - 1) / 2))
            taper = np.clip(1 - np.abs(t) / half, 0, 1) ** 0.6
            out = np.maximum(out, bump(a, 0, width * (0.6 + 0.6 * taper)) * taper * (np.abs(h) < 0.15))
        return out.astype(F32)
    return mask


def no_paint(P):
    return np.zeros(len(P), F32)


# --------------------------------------------------------------------------------------------
# meshing
# --------------------------------------------------------------------------------------------

def evaluate(sdf, P, chunk=1_500_000):
    out = np.empty(len(P), F32)
    for i in range(0, len(P), chunk):
        out[i:i + chunk] = sdf(np.ascontiguousarray(P[i:i + chunk], F32))
    return out


def march(sdf, lo, hi, h, block=8):
    """Marching cubes of the zero surface of sdf inside the box [lo, hi] with grid step h.  Only the
    blocks the surface can pass through (found by a coarse pass) are evaluated finely.  Returns
    (vertices (M, 3), triangles (T, 3)) wound outward."""
    from skimage.measure import marching_cubes
    c = h * block
    lo, hi = np.asarray(lo, float) - c, np.asarray(hi, float) + c
    nc = np.ceil((hi - lo) / c).astype(int) + 1
    axes = [lo[i] + c * np.arange(nc[i]) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    dc = evaluate(sdf, G).reshape(nc)
    corners = [dc[i:nc[0] - 1 + i, j:nc[1] - 1 + j, k:nc[2] - 1 + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    amin = np.min([np.abs(x) for x in corners], 0)
    active = amin < c * math.sqrt(3) * 1.6
    if not active.any():
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    idx = np.argwhere(active)
    c0, c1 = idx.min(0), idx.max(0) + 1
    if min(dc[0].min(), dc[-1].min(), dc[:, 0].min(), dc[:, -1].min(), dc[:, :, 0].min(), dc[:, :, -1].min()) < 0:
        print("  warning: a part is cut by the edge of its box", flush=True)
    sign = np.sign(sum(corners))[c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]]
    sign[sign == 0] = 1
    vol = np.repeat(np.repeat(np.repeat(sign.astype(F32) * c, block, 0), block, 1), block, 2)
    vol = np.pad(vol, ((0, 1), (0, 1), (0, 1)), mode="edge")
    origin = lo + c0 * c
    r = np.arange(block + 1)
    offs = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    rel = idx - c0
    for i in range(0, len(rel), 2000):
        nodes = (rel[i:i + 2000, None, :] * block + offs[None]).reshape(-1, 3)
        vol[nodes[:, 0], nodes[:, 1], nodes[:, 2]] = evaluate(sdf, origin + nodes * h)
    verts, faces, _, _ = marching_cubes(vol, 0.0, spacing=(h, h, h), allow_degenerate=False)
    verts = verts.astype(float) + origin
    # outward winding: the face normal must point towards increasing distance
    sample = faces[:: max(1, len(faces) // 4000)]
    a, b, cc = verts[sample[:, 0]], verts[sample[:, 1]], verts[sample[:, 2]]
    n = np.cross(b - a, cc - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    m = (a + b + cc) / 3
    if (evaluate(sdf, m + n * h) - evaluate(sdf, m - n * h)).mean() < 0:
        faces = faces[:, ::-1]
    return verts, np.ascontiguousarray(faces)


def tri_area(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def mesh_from_arrays(name, P, F):
    """A Blender mesh from vertices (M, 3) and triangles (T, 3)."""
    import bpy
    F = np.asarray(F, np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    return me


def decimate(v, f, target, sym=False):
    """Blender's edge-collapse decimation to about `target` triangles."""
    import bpy
    me = mesh_from_arrays("decimate", v, f)
    ob = bpy.data.objects.new("decimate", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("decimate", "DECIMATE")
    mod.ratio = min(1.0, target / max(len(f), 1))
    mod.use_collapse_triangulate = True
    if sym:
        mod.use_symmetry = True
        mod.symmetry_axis = "X"
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m2 = ev.to_mesh()
    m2.calc_loop_triangles()
    V2 = np.empty(len(m2.vertices) * 3, np.float32)
    m2.vertices.foreach_get("co", V2)
    T = np.empty(len(m2.loop_triangles) * 3, np.int32)
    m2.loop_triangles.foreach_get("vertices", T)
    ev.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return V2.reshape(-1, 3).astype(float), T.reshape(-1, 3)


class Part:
    """One piece of the model: a distance function in world coordinates, a box around it, its
    material and skin weights.  mesh(high) gives the sculpt or the game mesh."""

    def __init__(self, name, material, sdf, box, weight, voxel=None, budget=1.0, paint=None, group=None,
                 sym=False, low_voxel=None):
        self.name, self.material, self.sdf, self.weight = name, material, sdf, weight
        self.low_voxel = low_voxel
        self.lo, self.hi = np.asarray(box[0], float), np.asarray(box[1], float)
        self.voxel, self.budget, self.paint, self.sym = voxel, budget, paint, sym
        self.group = group or name
        self.lod = "both"
        self.paint_mask = None

    def mesh(self, high, voxel=None):
        if high:
            v, f = march(self.sdf, self.lo, self.hi, voxel or self.voxel or HI_VOXEL)
            self.paint_mask = self.paint(v.astype(F32)) if self.paint else np.zeros(len(v))
            return v, f
        v, f = march(self.sdf, self.lo, self.hi, self.low_voxel or min(LOW_VOXEL, (self.voxel or HI_VOXEL) * 3))
        target = int(max(60, tri_area(v, f).sum() * LOW_DENSITY * self.budget))
        out = decimate(v, f, target, self.sym)
        if self.sym and len(out[1]) > 1.3 * target:      # symmetric collapse got stuck
            out = decimate(v, f, target)
        return out


def around(*pts, pad=0.6):
    P = np.array(pts, float)
    return P.min(0) - pad, P.max(0) + pad


def mirror_box(box, s):
    lo, hi = np.array(box[0], float), np.array(box[1], float)
    if s > 0:
        return lo, hi
    return np.array([-hi[0], lo[1], lo[2]]), np.array([-lo[0], hi[1], hi[2]])


# --------------------------------------------------------------------------------------------
# skin weights (game mesh)
# --------------------------------------------------------------------------------------------

def rigid(bone):
    return ("rigid", bone)


def mix(**w):
    return ("mix", w)


def blend(b0, b1, p0, p1, soft=0.5):
    return ("blend", b0, b1, np.asarray(p0, float), np.asarray(p1, float), soft)


def weights_for(spec, P):
    """{bone: weight array} for the points P."""
    if spec[0] == "rigid":
        return {spec[1]: np.ones(len(P))}
    if spec[0] == "mix":
        return {b: np.full(len(P), w) for b, w in spec[1].items()}
    _, b0, b1, p0, p1, soft = spec
    axis = p1 - p0
    t = (P - p0) @ axis / axis.dot(axis)
    s = np.clip((t - 0.5 + soft / 2) / soft, 0, 1)
    return {b0: 1 - s, b1: s}


# --------------------------------------------------------------------------------------------
# decal placements (shared with the build's paint)
# --------------------------------------------------------------------------------------------

AQUILA = (0, -0.92, 0.92, 2, 5.3, 6.12, 1, -1)                 # breastplate, seen from the front
CHAPTER_PAULDRON = (1, 0.44, -0.44, 2, 5.78, 6.62, 0, 1)       # left pauldron, from the left
ARROW_PAULDRON = (1, -0.28, 0.28, 2, 5.9, 6.46, 0, -1)         # right pauldron, from the right
_K, _A = B("LeftLeg"), B("LeftFoot")
KNEE_FRAME = frame(_K, _A - _K, (1, 0, 0))
KNEE_C = V(0.0, 0.36, 0.02)                                    # kneepad centre in the shin frame
_kw = KNEE_FRAME.world(KNEE_C)
CHAPTER_KNEE = (0, _kw[0] - 0.28, _kw[0] + 0.28, 2, _kw[2] - 0.24, _kw[2] + 0.32, 1, -1)


# --------------------------------------------------------------------------------------------
# the Space Marine: Mk X Tacticus power armour, Ultramarines (after Space Marine 2)
# --------------------------------------------------------------------------------------------

def side_name(s):
    return "Left" if s > 0 else "Right"


def marine(decals):
    """All parts of the marine.  decals: alpha arrays 'aquila', 'skull', 'chapter', 'arrow'."""
    parts = []

    def add(name, mat, sdf, box, weight, **kw):
        parts.append(Part(name, mat, sdf, box, weight, **kw))

    aquila = Decal(decals["aquila"], *AQUILA)
    skull_chest = Decal(decals["skull"], 0, -0.13, 0.13, 2, 5.6, 5.86, 1, -1)
    skull_buckle = Decal(decals["skull"], 0, -0.15, 0.15, 2, 4.07, 4.33, 1, -1)
    head, spine, hip = rigid("head"), rigid("back_mid"), rigid("Hip")

    # ---- helmet: Mk X, a rounded dome over an angular face with a prow-shaped rebreather ------------
    lens_c = V(0.125, -0.395, 6.668)
    eye = euler(lens_c, ry=-17)
    snout_f = euler(V(0, -0.35, 6.455), rx=18)
    cheek_f = euler(V(0.2, -0.25, 6.5), rz=24)
    brow_f = euler(V(0.135, -0.355, 6.742), rx=-8, ry=-16)

    def helmet(P):
        Q = absx(P)
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        dome = sd_superq(Q - C(0, 0.07, 6.73), (0.3, 0.36, 0.335), 2.25)
        face = sd_box(Q - C(0, -0.16, 6.6), (0.245, 0.2, 0.2), 0.1)
        d = smin(dome, face, 0.06)
        sn = snout_f(Q)
        snout = sd_box(sn, (0.14, 0.1, 0.12), 0.045)
        snout = smax(snout, sn[:, 0] * math.sin(0.4) - sn[:, 1] * math.cos(0.4) - 0.085, 0.02)   # prow
        d = smin(d, snout, 0.045)
        d = smin(d, sd_box(cheek_f(Q), (0.075, 0.12, 0.13), 0.035), 0.03)
        d = smin(d, sd_box(brow_f(Q), (0.15, 0.055, 0.03), 0.012), 0.012)
        d = smax(d, -sd_superq(eye(Q), (0.098, 0.09, 0.052), 2.4), 0.012)                    # eye sockets
        vx = Q - C(0.305, 0.06, 6.62)                                                         # vox discs
        ring = np.sqrt(vx[:, 1] ** 2 + vx[:, 2] ** 2)
        d = smin(d, smax(ring - 0.125, np.abs(vx[:, 0]) - 0.045, 0.02), 0.02)
        d = cut(d, inter(np.abs(rep(ring, 0.035)) - 0.008, ring - 0.1, 0.02 - vx[:, 0]), 0.009)
        d = cut(d, inter(np.abs(rep(sn[:, 0], 0.036)) - 0.01, sn[:, 0] - 0.105, np.abs(sn[:, 2] + 0.01) - 0.07,
                         sn[:, 1] + 0.04), 0.024)                                             # rebreather grille
        ch = cheek_f(Q)
        d = cut(d, inter(np.abs(rep(ch[:, 2], 0.04)) - 0.01, np.abs(ch[:, 2]) - 0.075, np.abs(ch[:, 1] + 0.01) - 0.07,
                         0.04 - ch[:, 0]), 0.012)                                              # cheek vents
        d = raise_(d, inter(x - 0.04, 6.8 - z, y - 0.36, -0.2 - y), 0.012)                    # crest ridge
        d = cut(d, inter(np.abs(x - 0.125) - 0.006, 6.86 - z, y - 0.38), 0.007)              # stripe seams
        d = cut(d, inter(np.abs(z - 6.47 + 0.55 * y) - 0.006, 0.18 - x, y + 0.05), 0.006)   # face seam
        return d
    add("helmet", "armour", helmet, ((-0.45, -0.6, 6.2), (0.45, 0.55, 7.15)), head, voxel=0.0045, budget=3.5,
        sym=True)

    def lenses(P):
        return sd_superq(eye(absx(P)) - C(0, 0.015, 0), (0.086, 0.03, 0.043), 2.2)
    add("lenses", "lens", lenses, ((-0.3, -0.5, 6.55), (0.3, -0.3, 6.78)), head, voxel=0.004, budget=1.5, sym=True)

    def neck(P):
        d = sd_tube(P - C(0, 0.05, 0), 5.9, 6.5, 0.3, 1.0, 1.05, 0.04)
        return cut(d, np.abs(rep(P[:, 2], 0.06)) - 0.012, 0.012)
    add("neck", "joint", neck, ((-0.4, -0.4, 5.8), (0.4, 0.45, 6.6)),
        blend("back_mid", "head", V(0, 0, 6.0), V(0, 0, 6.45)), sym=True, budget=0.15, voxel=0.009, low_voxel=0.03)

    collar_f = euler(V(0, 0.42, 6.36), rx=-18)

    def collar(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.14, 6.24), (0.62, 0.5, 0.3), 2.6)
        d = smax(d, -sd_radial(Q - C(0, 0.03, 0), 0.38, 1.0, 1.05), 0.03)
        d = smin(d, sd_box(collar_f(Q), (0.4, 0.11, 0.2), 0.08), 0.06)                     # rear neck guard
        return cut(d, np.abs(Q[:, 2] - 6.4) - 0.006, 0.008)
    add("collar", "armour", collar, ((-0.75, -0.5, 5.85), (0.75, 0.75, 6.65)), spine, sym=True)

    # ---- torso: a sculpted chest (rib cage, pectorals, upper back, tapering waist) under a curved
    # breastplate that wraps round it, overlapping abdominal lames, power cables from the backpack ----
    def chest_form(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.06, 5.58), (0.88, 0.6, 0.58), 2.5)                       # rib cage
        d = smin(d, sd_superq(Q - C(0.37, -0.36, 5.68), (0.42, 0.26, 0.3), 2.2), 0.16)   # pectorals
        d = smin(d, sd_superq(Q - C(0, 0.3, 5.82), (0.8, 0.45, 0.4), 2.2), 0.12)        # upper back
        d = smin(d, sd_superq(Q - C(0.62, 0.12, 5.35), (0.3, 0.42, 0.42), 2.2), 0.14)    # flanks (serratus)
        return smin(d, sd_superq(Q - C(0, 0.06, 5.0), (0.64, 0.46, 0.34), 2.4), 0.14)    # waist
    add("chest", "armour", chest_form, ((-1.05, -0.8, 4.55), (1.05, 0.95, 6.35)), spine, sym=True, budget=0.45,
        voxel=0.008)

    def plate_region(Q):
        """Where the breastplate covers the chest (negative inside): its edge arches up over the
        abdomen and dips at the shoulders."""
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        u = x / 0.86
        return inter(x - 0.86, 5.1 + 0.3 * u * u - z, z - 6.14 + 0.16 * u * u, y + 0.02)

    g1 = claws(V(0.45, -0.7, 5.78), (1, 0, -0.6), (0.25, -1, 0.1))
    g2 = claws(V(-0.55, -0.62, 5.38), (0.4, 0, 1), (-0.35, -1, 0), n=2, length=0.16)

    def breast_paint(P):
        return np.maximum(g1(P), g2(P))

    def breastplate(P):
        Q = absx(P)
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        form = chest_form(P)
        reg = plate_region(Q)
        d = smax(np.abs(form - 0.042) - 0.042, reg, 0.025)                                  # plate on the form
        d = cut(d, np.abs(reg + 0.075) - 0.007, 0.011)                                      # inset panel line
        d = raise_(d, inter(x - 0.018, slab(z, 5.16, 5.5), y + 0.3), 0.012)                  # keel below the eagle
        d = cut(d, inter(np.abs(z - 5.36 - 0.22 * (x / 0.86) ** 2) - 0.006, 0.3 - x, x - 0.78), 0.009)   # under the pecs
        d = d - 0.036 * aquila(P) * (y < -0.3)
        return d + 0.016 * breast_paint(P)
    add("breastplate", "armour", breastplate, ((-1.0, -0.95, 4.95), (1.0, 0.25, 6.3)), spine, voxel=0.0045,
        budget=1.7, paint=breast_paint, sym=True)

    skull_y = -0.75
    for yy in np.linspace(-1.1, -0.3, 400):          # the front of the breastplate behind the skull
        if breastplate(np.array([[0.0, yy, 5.73]], F32))[0] < 0:
            skull_y = yy - 0.035
            break

    def chest_skull(P):
        d = sd_superq(P - C(0, skull_y, 5.73), (0.12, 0.07, 0.14), 2.3)
        return d - 0.026 * skull_chest(P) * (P[:, 1] < skull_y)
    add("chest_skull", "trim", chest_skull, ((-0.2, skull_y - 0.15, 5.5), (0.2, skull_y + 0.15, 5.95)), spine,
        voxel=0.004, budget=2.5, sym=True)

    abd_w = blend("Hip", "back_mid", V(0, 0, 4.3), V(0, 0, 4.95), 0.9)

    def abdomen(P):
        L = P - C(0, 0.05, 0)
        d = sd_tube(L, 4.2, 4.98, 0.58, 1.0, 0.76, 0.04)
        d = cut(d, np.abs(rep(P[:, 2] - 4.2, 0.06)) - 0.013, 0.013)
        return cut(d, np.abs(rep(np.arctan2(L[:, 1], L[:, 0]) * 0.6, 0.055)) - 0.007, 0.01)
    add("abdomen", "joint", abdomen, ((-0.75, -0.6, 4.1), (0.75, 0.65, 5.1)), abd_w, sym=True, budget=0.5,
        voxel=0.008, low_voxel=0.03)

    def lames(P):
        Q = absx(P)
        L = Q - C(0, 0.05, 0)
        ang = np.arctan2(L[:, 0], -L[:, 1])
        rad = sd_radial(L, 0.58, 1.0, 0.78)
        d = None
        for z0, z1, off in ((4.88, 5.13, 0.09), (4.68, 4.93, 0.08), (4.48, 4.73, 0.07)):
            b = smax(np.abs(rad - off) - 0.026, slab(Q[:, 2], z0, z1), 0.014)
            b = smax(b, (np.abs(ang) - 1.1) * 0.55, 0.02)
            b = raise_(b, inter(np.abs(Q[:, 2] - z0 - 0.025) - 0.012, off - rad), 0.008)    # rolled lower edge
            d = b if d is None else np.minimum(d, b)
        return raise_(d, inter(Q[:, 0] - 0.018, slab(Q[:, 2], 4.5, 5.1)), 0.008)
    add("lames", "armour", lames, ((-0.85, -0.7, 4.35), (0.85, 0.4, 5.25)), abd_w, sym=True, budget=1.2)

    def flanks(P):
        L = P - C(0, 0.05, 0)
        rad = sd_radial(L, 0.64, 1.0, 0.8)
        d = smax(np.abs(rad - 0.02) - 0.035, slab(P[:, 2], 4.3, 4.9), 0.015)
        d = smax(d, np.abs(L[:, 1]) - 0.3, 0.02)
        return cut(d, np.abs(P[:, 2] - 4.6) - 0.006, 0.008)
    add("flanks", "armour", flanks, ((-0.85, -0.5, 4.2), (0.85, 0.55, 5.0)), abd_w, sym=True)

    cable_segs = []
    for dz in (0.0, 0.13):
        a, b, c = V(0.52, 0.8, 4.98 - dz), V(0.76, 0.5, 4.8 - dz), V(0.68, 0.2, 4.6 - dz * 0.6)
        pts = [(1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c for t in np.linspace(0, 1, 9)]
        cable_segs += list(zip(pts[:-1], pts[1:]))

    def cables(P):
        Q = absx(P)
        d = union(*(sd_capsule(Q, p0, p1, 0.048) for p0, p1 in cable_segs))
        return cut(d, np.abs(rep(Q[:, 2] * 0.8 + Q[:, 1] * 0.6, 0.045)) - 0.009, 0.01)
    add("cables", "joint", cables, ((-0.95, 0.0, 4.3), (0.95, 1.0, 5.15)), spine, sym=True, budget=0.8)

    def belt(P):
        d = smax(sd_radial(P - C(0, 0.05, 0), 0.78, 1.0, 0.8), slab(P[:, 2], 4.07, 4.33), 0.02)
        return cut(d, np.abs(np.abs(P[:, 2] - 4.2) - 0.095) - 0.006, 0.006)                # stitching lines
    add("belt", "leather", belt, ((-0.9, -0.7, 3.95), (0.9, 0.8, 4.45)), hip, sym=True, budget=0.6)

    def buckle(P):
        L = P - C(0, -0.6, 4.2)
        d = sd_box(L, (0.18, 0.05, 0.15), 0.03)
        d = cut(d, inter(np.abs(sd_box2(L[:, 0], L[:, 2], (0.18, 0.15), 0.03) + 0.025) - 0.006, L[:, 1] + 0.02), 0.008)
        return d - 0.028 * skull_buckle(P) * (L[:, 1] < -0.03)
    add("buckle", "trim", buckle, ((-0.3, -0.8, 3.95), (0.3, -0.45, 4.45)), hip, voxel=0.004, budget=1.4, sym=True)

    for s in (1, -1):
        def pouch(P, s=s):
            Q = mirror(P, s)
            d = sd_box(Q - C(0.45, 0.72, 4.08), (0.17, 0.09, 0.15), 0.035)
            d = smin(d, sd_box(Q - C(0.45, 0.735, 4.2), (0.185, 0.1, 0.05), 0.025), 0.005)   # flap
            return cut(d, inter(np.abs(Q[:, 0] - 0.45) - 0.02, np.abs(Q[:, 2] - 4.14) - 0.02, 0.78 - Q[:, 1]), 0.01)
        add(f"pouch{s}", "leather", pouch, mirror_box(((0.2, 0.55, 3.85), (0.7, 0.9, 4.35)), s), hip)

        def grenades(P, s=s):
            Q = mirror(P, s)
            d = None
            for yy in (-0.18, 0.02):
                g = sd_tube(Q - C(0.84, yy, 0), 3.98, 4.3, 0.072, round_=0.03)
                g = cut(g, inter(np.abs(rep(Q[:, 2] - 4.14, 0.05)) - 0.009, np.abs(Q[:, 2] - 4.14) - 0.1), 0.008)
                d = g if d is None else np.minimum(d, g)
            return d
        add(f"grenades{s}", "metal", grenades, mirror_box(((0.7, -0.35, 3.9), (1.0, 0.2, 4.4)), s), hip)

    hip_skull = Decal(decals["skull"], 0, 0.47, 0.71, 2, 4.08, 4.32, 1, -1)

    def hipskull(P):
        d = sd_superq(P - C(0.59, -0.44, 4.2), (0.11, 0.06, 0.12), 2.3)
        return d - 0.02 * hip_skull(P) * (P[:, 1] < -0.45)
    add("hipskull", "trim", hipskull, ((0.4, -0.6, 4.0), (0.8, -0.3, 4.4)), hip, voxel=0.004)

    gf = euler(V(0, -0.46, 3.82))

    def pelvis(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.07, 3.9), (0.64, 0.48, 0.34), 2.3)
        L = gf(Q)
        g = sd_box(L, (0.22, 0.07, 0.22), 0.03)
        g = smax(g, plane(L, (0.45, 0, -0.9), V(0, 0, -0.22)), 0.02)                       # pointed lower edge
        g = smax(g, plane(L, (0.25, -0.97, 0), V(0, -0.07, 0)), 0.02)                      # ridge
        g = cut(g, inter(np.abs(sd_box2(L[:, 0], L[:, 2], (0.22, 0.22), 0.03) + 0.04) - 0.006, L[:, 1] + 0.03), 0.008)
        d = smin(d, g, 0.03)
        return smin(d, sd_box(Q - C(0, 0.5, 3.9), (0.5, 0.09, 0.25), 0.04), 0.03)          # rear plate
    add("pelvis", "armour", pelvis, ((-0.8, -0.7, 3.4), (0.8, 0.75, 4.35)), hip, sym=True)

    t_top, t_bot = 4.12, 2.82

    def tabard(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        t = np.clip((t_top - z) / (t_top - t_bot), 0, 1)
        yc = (-0.65 - 0.06 * t + 0.03 * t * t + 0.022 * np.sin(x * 26 + z * 2.5) * t ** 0.7 +
              0.008 * np.sin(x * 61 + 1.3) * t + 0.004 * np.sin(z * 19 + x * 9))
        half_w = 0.17 + 0.03 * t + 0.008 * np.sin(z * 9)
        d = np.maximum(slab(z, t_bot, t_top), np.abs(x) - half_w)
        d = smax(d, np.abs(y - yc) - 0.013, 0.004)
        d = cut(d, np.abs(np.abs(x) - half_w + 0.045) - 0.004, 0.004)                     # hem lines
        return np.maximum(d, -inter(np.abs(rep(x, 0.028)) - 0.007, z - t_bot - 0.07))      # fringe
    add("tabard", "cloth", tabard, ((-0.35, -0.85, 2.7), (0.35, -0.5, 4.2)), hip, voxel=0.004, sym=True, budget=2.0)

    for s in (1, -1):
        def tasset(P, s=s):
            Q = mirror(P, s)
            L = Q - C(0, 0.05, 0)
            rad = sd_radial(L, lambda zz: 0.86 + 0.12 * np.clip((4.1 - zz) / 0.75, 0, 1), 1.0, 0.72)
            outline = sd_box2(L[:, 1] - 0.01, Q[:, 2] - 3.76, (0.36, 0.38), 0.09)
            d = smax(np.abs(rad - 0.02) - 0.03, outline, 0.015)
            d = smax(d, 0.3 - L[:, 0], 0.01)
            d = raise_(d, inter(np.abs(Q[:, 2] - 4.02) - 0.03, rad - 0.08), 0.012)
            return cut(d, inter(np.abs(outline + 0.05) - 0.006, -rad), 0.007)
        add(f"tasset{s}", "armour", tasset, mirror_box(((0.4, -0.5, 3.25), (1.1, 0.55, 4.25)), s),
            mix(**{"Hip": 0.5, side_name(s) + "UpLeg": 0.5}), budget=1.5)

    # ---- backpack -----------------------------------------------------------------------------------
    def backpack(P):
        L = absx(P) - C(0, 0.92, 5.58)
        x, y, z = L[:, 0], L[:, 1], L[:, 2]
        d = sd_box(L, (0.7, 0.3, 0.72), 0.1)
        d = smax(d, plane(L, (0.7, 0.7, 0), V(0.7, 0.3, 0), 0.15), 0.02)
        d = smax(d, plane(L, (0, 0.6, 0.8), V(0, 0.3, 0.72), 0.12), 0.02)
        d = smax(d, plane(L, (0, 0.6, -0.8), V(0, 0.3, -0.72), 0.12), 0.02)
        d = cut(d, inter(np.abs(rep(z + 0.3, 0.075)) - 0.022, x - 0.36, np.abs(z + 0.3) - 0.19, 0.2 - y), 0.045)
        d = raise_(d, inter(x - 0.05, np.abs(z - 0.28) - 0.3, 0.2 - y), 0.02)
        d = cut(d, inter(np.abs(sd_box2(x, z, (0.5, 0.6), 0.06)) - 0.007, 0.22 - y), 0.01)
        return np.minimum(d, nearest(L, [C(0.52, 0.27, zz) for zz in (0.55, -0.6)]) - 0.03)
    add("backpack", "armour", backpack, ((-0.85, 0.5, 4.75), (0.85, 1.35, 6.4)), spine, sym=True)

    def pack_top(P):
        Q = absx(P)
        d = sd_box(Q - C(0, 0.84, 6.36), (0.56, 0.25, 0.12), 0.06)
        d = smin(d, sd_superq(Q - C(0.46, 0.95, 6.2), (0.27, 0.26, 0.28), 2.4), 0.05)
        L = Q - C(0.46, 0.95, 6.2)
        return cut(d, inter(np.abs(rep(L[:, 2], 0.05)) - 0.012, np.abs(L[:, 0]) - 0.17, np.abs(L[:, 2]) - 0.14,
                            0.15 - L[:, 1]), 0.02)
    add("pack_top", "armour", pack_top, ((-0.85, 0.45, 5.95), (0.85, 1.35, 6.6)), spine, sym=True)

    ex_f = frame(V(0.44, 1.0, 6.28), (0, 0.42, 1), (1, 0, 0))

    def exhausts(P):
        L = ex_f(absx(P))
        d = sd_tube(L, -0.05, 0.52, lambda zz: 0.15 + 0.015 * np.clip(zz / 0.5, 0, 1), round_=0.02)
        d = smax(d, -sd_tube(L, 0.36, 0.7, 0.115), 0.01)
        return cut(d, inter(np.abs(rep(L[:, 2] - 0.05, 0.07)) - 0.014, L[:, 2] - 0.3, 0.02 - L[:, 2]), 0.014)
    add("exhausts", "metal", exhausts, ((-0.75, 0.7, 6.0), (0.75, 1.4, 6.9)), spine, sym=True)

    # ---- pauldrons, arms, legs (designed on the left, mirrored) ---------------------------------------
    A, F, H, N = (B("Left" + k) for k in ("Arm", "ForeArm", "Hand", "_Hand_node"))
    Uj, K, Af, T = (B("Left" + k) for k in ("UpLeg", "Leg", "Foot", "ToeBase"))
    pcen = A + V(0.34, 0.03, -0.06)
    pfr = frame(pcen, (0.42, 0, 1), (1, 0, 0))          # local +y: back
    PR, PN = (0.74, 0.64, 0.8), 2.6
    fa = frame(A, F - A, (0, 0, 1))
    la = float(np.linalg.norm(F - A))
    ff = frame(F, H - F, (0, 0, 1))
    lf = float(np.linalg.norm(H - F))
    fh = frame(H, N - H, (1, 0, 0.3))
    ft = frame(Uj, K - Uj, (1, 0, 0))
    lt = float(np.linalg.norm(K - Uj))
    fs = KNEE_FRAME
    ls = float(np.linalg.norm(Af - K))
    fwd = unit((T - Af) * [1, 1, 0])
    fb = frame(V(Af[0], Af[1], 0), (0, 0, 1), fwd)
    vr = lambda zz: 0.32 + 0.04 * np.sin(np.pi * 0.85 * np.clip(zz / lf, 0, 1))                    # noqa: E731

    def thigh_form(L):
        """The thigh under its plates: tapering to the knee, quadriceps in front, hamstrings behind."""
        d = sd_tube(L, -0.04, lt - 0.06, lambda zz: 0.45 - 0.09 * np.clip(zz / lt, 0, 1), 1.0, 0.94, 0.12)
        d = smin(d, sd_superq(L - C(0.05, 0.13, 0.62), (0.36, 0.3, 0.62), 2.0), 0.16)
        return smin(d, sd_superq(L - C(0.0, -0.13, 0.5), (0.34, 0.28, 0.55), 2.0), 0.16)

    def shin_form(L):
        """The shin: a calf muscle behind, narrowing over the ankle, flaring over the boot."""
        r = lambda z: (0.39 + 0.05 * np.sin(np.pi * np.clip(z / 1.25, 0, 1)) - 0.05 * smooth(0.95, 1.4, z) +  # noqa
                       0.12 * smooth(1.38, 1.62, z))
        d = sd_tube(L, 0.06, ls - 0.02, r, 1.0, 1.06, 0.08)
        return smin(d, sd_superq(L - C(0.0, -0.2, 0.5), (0.33, 0.28, 0.48), 2.0), 0.2)

    studs = []
    for k in range(16):
        a = 2 * math.pi * (k + 0.5) / 16
        zs = 0.17
        rho = ((1 - (zs / PR[2]) ** PN) / (abs(math.cos(a) / PR[0]) ** PN + abs(math.sin(a) / PR[1]) ** PN)) ** (1 / PN)
        studs.append(C(rho * math.cos(a), rho * math.sin(a), zs))
    kc = KNEE_C
    knee_rivets = [C(*(kc + V(0.3 * math.cos(a), 0.15, 0.36 * math.sin(a)))) for a in (0.6, 2.55, 3.75, 5.7)]

    for s in (1, -1):
        sn = side_name(s)
        M = np.array([s, 1, 1], float)        # left design -> this side (points and directions)

        # pauldron: a tall shell over the shoulder, open below, a braided gold rim with studs
        icon = Decal(decals["chapter"], *CHAPTER_PAULDRON) if s > 0 else Decal(decals["arrow"], *ARROW_PAULDRON)
        gp = pfr.world((0.5, -0.38, 0.5)) if s > 0 else pfr.world((0.42, -0.45, 0.45))
        pg = claws(gp * M, (V(0, -1, 0.6) if s > 0 else V(0.3, -1, -0.3)) * M, (gp - pcen) * M,
                   length=0.2 if s > 0 else 0.18)

        def pauldron(P, icon=icon, pg=pg, s=s):
            L = pfr(mirror(P, s))
            d = np.abs(sd_superq(L, PR, PN) + 0.03) - 0.03
            d = smax(d, -(L[:, 2] + 0.1), 0.01)
            d = cut(d, np.abs(L[:, 2] - 0.6) - 0.007, 0.01)
            d = cut(d, inter(np.abs(L[:, 2] - 0.2) - 0.006, -L[:, 0] - 0.2), 0.008)
            d = d - 0.013 * icon(P) * (P[:, 0] * s > 1.3)
            return d + 0.016 * pg(P)
        add(sn + "pauldron", "armour", pauldron, mirror_box(around(pcen, pad=1.05), s),
            mix(**{sn + "Arm": 0.8, sn + "Shoulder": 0.2}), paint=pg, budget=1.1)

        def rim(P, s=s):
            L = pfr(mirror(P, s))
            d = smax(np.abs(sd_superq(L, PR, PN) - 0.025) - 0.042, np.abs(L[:, 2]) - 0.1, 0.012)
            ang = np.arctan2(L[:, 1], L[:, 0])
            d = cut(d, np.abs(rep(ang * 0.72 + L[:, 2] * 1.3, 0.045)) - 0.011, 0.012)          # braid
            return np.minimum(d, nearest(L, studs) - 0.03)
        add(sn + "pauldron_rim", "trim", rim, mirror_box(around(pcen, pad=1.0), s),
            mix(**{sn + "Arm": 0.8, sn + "Shoulder": 0.2}), voxel=0.0045, budget=1.2)

        # upper arm: ribbed undersuit, two overlapping armour bands, elbow joint and cop
        def upperarm(P, s=s):
            L = fa(mirror(P, s))
            d = sd_tube(L, -0.15, la, lambda zz: 0.25 - 0.03 * zz / la, round_=0.05)
            return cut(d, np.abs(rep(L[:, 2], 0.07)) - 0.013, 0.013)
        add(sn + "upperarm", "joint", upperarm, mirror_box(around(A, F, pad=0.45), s), rigid(sn + "Arm"), budget=0.6, low_voxel=0.03)

        def rerebrace(P, s=s):
            L = fa(mirror(P, s))
            d = None
            for z0, z1, r0 in ((0.3, 0.64, 0.315), (0.58, 0.93, 0.33)):
                rad = sd_radial(L, lambda zz, z0=z0, z1=z1, r0=r0: r0 + 0.02 * np.clip((zz - z0) / (z1 - z0), 0, 1))
                b = smax(np.abs(rad + 0.02) - 0.035, slab(L[:, 2], z0, z1), 0.012)
                b = raise_(b, inter(np.abs(L[:, 2] - (z1 - 0.035)) - 0.022, -rad - 0.06), 0.014)
                d = b if d is None else np.minimum(d, b)
            return d
        add(sn + "rerebrace", "armour", rerebrace, mirror_box(around(A, F, pad=0.5), s), rigid(sn + "Arm"))

        def elbow(P, s=s):
            L = fa(mirror(P, s)) - C(0, 0, la)
            return cut(sd_sphere(L, 0.27), np.abs(rep(L[:, 2], 0.06)) - 0.012, 0.012)
        add(sn + "elbow", "joint", elbow, mirror_box(around(F, pad=0.4), s),
            mix(**{sn + "Arm": 0.5, sn + "ForeArm": 0.5}), budget=0.6, voxel=0.009, low_voxel=0.03)

        cop_f = frame(fa.world((0.03, -0.17, la)), F - A, (0, 0, 1))

        def elbowcop(P, s=s, cop_f=cop_f):
            L = cop_f(mirror(P, s))
            d = sd_superq(L, (0.21, 0.15, 0.21), 2.3)
            d = smax(d, plane(L, (0.0, -0.98, 0.2), V(0, -0.15, 0)), 0.02)
            return raise_(d, inter(np.abs(L[:, 0]) - 0.03, -L[:, 1] - 0.05), 0.01)
        add(sn + "elbowcop", "armour", elbowcop, mirror_box(around(cop_f.o, pad=0.35), s), rigid(sn + "ForeArm"), budget=2.0)

        # forearm: a massive vambrace with a raised outer plate
        if s < 0:
            gp = ff.world((0.0, 0.34, 0.45))
            vg = claws(gp * M, ff.dir((0.3, 0, 0.6)) * M, ff.dir((0, 1, 0)) * M, length=0.2)
        else:
            gp = ff.world((0.2, 0.28, 0.6))
            vg = claws(gp * M, ff.dir((0.5, 0.2, 0.5)) * M, ff.dir((0.4, 1, 0)) * M, n=2, length=0.16)

        def vambrace(P, s=s, vg=vg):
            L = ff(mirror(P, s))
            d = sd_tube(L, 0.08, lf - 0.02, vr, 1.1, 0.92, 0.06)
            d = smax(d, -sd_tube(L, lf - 0.06, lf + 0.2, lambda zz: vr(zz) - 0.06, 1.1, 0.92), 0.01)    # wrist lip
            rad = sd_radial(L, vr, 1.1, 0.92)
            ang = np.arctan2(L[:, 1], L[:, 0])
            plate = smax(np.abs(rad - 0.03) - 0.032, slab(L[:, 2], 0.2, lf - 0.12), 0.015)
            plate = smax(plate, (np.abs(ang) - 0.85) * 0.34, 0.015)
            plate = raise_(plate, inter(np.abs(ang) * 0.34 - 0.025, slab(L[:, 2], 0.25, lf - 0.18)), 0.01)
            d = np.minimum(d, plate)
            for zc in (0.2, lf - 0.13):
                d = cut(d, np.abs(L[:, 2] - zc) - 0.007, 0.01)
            return d + 0.016 * vg(P)
        add(sn + "vambrace", "armour", vambrace, mirror_box(around(F, H, pad=0.55), s),
            blend(sn + "ForeArm", sn + "ForeArmRoll", F * M, H * M, 0.8), paint=vg, budget=1.4)

        def cuff(P, s=s):
            L = ff(mirror(P, s)) - C(0, 0, lf - 0.02)
            return cut(sd_torus(L, 0.24, 0.06), np.abs(rep(np.arctan2(L[:, 1], L[:, 0]) * 0.25, 0.04)) - 0.008, 0.01)
        add(sn + "cuff", "joint", cuff, mirror_box(around(H, pad=0.45), s), rigid(sn + "Hand"), budget=0.6, low_voxel=0.025)

        if s > 0:   # wrist device with a red light
            dev_f = frame(ff.world((0.1, 0.33, 0.62)), H - F, (0, 0, 1))
            add("wristbox", "joint", lambda P: sd_box(dev_f(P), (0.06, 0.05, 0.12), 0.02),
                around(dev_f.o, pad=0.25), rigid("LeftForeArm"), voxel=0.004)
            add("wristlight", "lens", lambda P: sd_superq(dev_f(P) - C(0, 0.05, 0.03), (0.035, 0.015, 0.035), 2.0),
                around(dev_f.o, pad=0.2), rigid("LeftForeArm"), voxel=0.004)

        # gauntlet: a clenched fist (around the weapon grip at the hand node)
        def gauntlet(P, s=s):
            L = fh(mirror(P, s)) / F32(1.2)               # designed at 1/1.2 scale
            x, y, z = L[:, 0], L[:, 1], L[:, 2]
            d = sd_box(L - C(0, 0, 0.24), (0.14, 0.17, 0.17), 0.06)
            for k in range(4):
                yk = (k - 1.5) * 0.085
                d = smin(d, sd_box(L - C(-0.03, yk, 0.41), (0.09, 0.036, 0.06), 0.028), 0.008)    # proximal
                d = np.minimum(d, sd_box(L - C(-0.13, yk, 0.37), (0.05, 0.034, 0.055), 0.025))    # curled tip
                d = np.minimum(d, sd_box(L - C(0.115, yk, 0.37), (0.04, 0.034, 0.05), 0.018))     # knuckle
            d = np.minimum(d, sd_box(L - C(0.13, 0, 0.22), (0.035, 0.15, 0.09), 0.02))            # back plate
            d = smin(d, sd_capsule(L, (-0.06, -0.17, 0.12), (-0.12, -0.13, 0.32), 0.055), 0.02)    # thumb
            d = cut(d, inter(np.abs(rep(y + 0.0425, 0.085)) - 0.006, np.abs(y) - 0.17, 0.3 - z, x), 0.012)
            return d * F32(1.2)
        add(sn + "gauntlet", "armour", gauntlet, mirror_box(around(H, N, pad=0.45), s), rigid(sn + "Hand"),
            voxel=0.0045, budget=5.0)

        # legs
        def hipjoint(P, s=s):
            Q = mirror(P, s)
            return cut(sd_sphere(Q - C(*Uj), 0.38), np.abs(rep(Q[:, 2] - Uj[2], 0.06)) - 0.012, 0.012)
        add(sn + "hipjoint", "joint", hipjoint, mirror_box(around(Uj, pad=0.5), s),
            mix(**{"Hip": 0.5, sn + "UpLeg": 0.5}), budget=0.3, voxel=0.009, low_voxel=0.03)

        if s < 0:
            gp = ft.world((0.05, 0.5, 0.6))
            tg = claws(gp * M, ft.dir((0.3, 0, 0.5)) * M, ft.dir((0, 1, 0)) * M, length=0.26)
        else:
            tg = no_paint

        def thigh(P, s=s, tg=tg):
            L = ft(mirror(P, s))
            Lm = absx(L)
            form = thigh_form(L)
            ang = np.arctan2(L[:, 0], L[:, 1])                       # 0 at the front, + outwards
            shellp = np.abs(form - 0.035) - 0.035                    # plates lying on the form
            front = smax(shellp, slab(L[:, 2], 0.08, lt - 0.16), 0.02)
            front = smax(front, (np.abs(ang - 0.15) - 1.0) * 0.45, 0.02)
            front = smax(front, plane(Lm, (0.35, 0, 0.94), V(0, 0, lt - 0.16)), 0.02)      # pointed lower edge
            front = smax(front, plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.08)), 0.02)           # pointed upper edge
            front = raise_(front, inter(np.abs(ang - 0.15) * 0.45 - 0.02, slab(L[:, 2], 0.14, lt - 0.26)), 0.012)
            front = cut(front, inter(np.abs(np.abs(ang - 0.15) * 0.45 - 0.36) - 0.006, slab(L[:, 2], 0.14, lt - 0.26)),
                        0.008)
            side = smax(shellp, slab(L[:, 2], 0.0, 0.92), 0.02)
            side = smax(side, (np.abs(ang - 1.8) - 0.55) * 0.45, 0.02)
            side = smax(side, plane(L, (0, 0.35, 0.94), V(0, 0, 0.92)), 0.02)              # slanted lower edge
            d = cut(union(form, front, side), inter(np.abs(L[:, 2] - 0.1) - 0.007, np.abs(ang) - 2.4), 0.01)
            return d + 0.016 * tg(P)
        add(sn + "thigh", "armour", thigh, mirror_box(around(Uj, K, pad=0.7), s), rigid(sn + "UpLeg"), paint=tg,
            budget=1.1)

        def knee(P, s=s):
            Q = mirror(P, s)
            return cut(sd_sphere(Q - C(*K), 0.32), np.abs(rep(Q[:, 2] - K[2], 0.06)) - 0.012, 0.012)
        add(sn + "knee", "joint", knee, mirror_box(around(K, pad=0.45), s), mix(**{sn + "UpLeg": 0.4, sn + "Leg": 0.6}),
            budget=0.5, voxel=0.009, low_voxel=0.03)

        kicon = Decal(decals["chapter"], *CHAPTER_KNEE) if s > 0 else None

        def kneepad(P, s=s, kicon=kicon):
            L = fs(mirror(P, s))
            Lk = L - C(*kc)
            d = sd_superq(Lk, (0.4, 0.22, 0.48), 2.6)
            d = smax(d, np.abs(Lk[:, 0]) * 0.2 + Lk[:, 1] * 0.98 - 0.205, 0.03)              # ridge
            k2 = ((np.abs(Lk[:, 0]) / 0.4) ** 2.6 + (np.abs(Lk[:, 2]) / 0.48) ** 2.6) ** (1 / 2.6)
            d = raise_(d, inter(np.abs(k2 - 0.86) * 0.42 - 0.02, 0.05 - Lk[:, 1]), 0.013)      # rim
            if kicon is not None:
                d = d - 0.011 * kicon(P) * (Lk[:, 1] > 0.1)
            return np.minimum(d, nearest(L, knee_rivets) - 0.026)
        add(sn + "kneepad", "armour", kneepad, mirror_box(around(fs.world(kc), pad=0.6), s), rigid(sn + "Leg"),
            budget=1.6)

        def greave(P, s=s):
            L = fs(mirror(P, s))
            Lm = absx(L)
            form = shin_form(L)
            ang = np.arctan2(L[:, 0], L[:, 1])
            shellp = np.abs(form - 0.035) - 0.035
            front = smax(shellp, slab(L[:, 2], 0.34, ls - 0.2), 0.02)
            front = smax(front, (np.abs(ang) - 0.85) * 0.45, 0.02)
            front = smax(front, plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.34)), 0.02)            # pointed upper edge
            front = smax(front, plane(Lm, (0.3, 0, 0.95), V(0, 0, ls - 0.2)), 0.02)         # pointed lower edge
            front = raise_(front, inter(np.abs(ang) * 0.45 - 0.02, slab(L[:, 2], 0.42, ls - 0.3)), 0.012)   # keel
            side = smax(shellp, slab(L[:, 2], 0.45, 1.2), 0.02)
            side = smax(side, (np.abs(ang - 1.55) - 0.35) * 0.45, 0.02)
            d = union(form, front, side)
            back = np.pi - np.abs(ang)
            d = cut(d, inter(np.abs(rep(L[:, 2] - 0.55, 0.075)) - 0.022, slab(L[:, 2], 0.3, 0.85), back * 0.45 - 0.18),
                    0.028)                                                                    # calf vents
            return cut(d, np.abs(L[:, 2] - 0.2) - 0.007, 0.01)
        add(sn + "greave", "armour", greave, mirror_box(around(K, Af, pad=0.75), s), rigid(sn + "Leg"), budget=1.1)

        def ankle(P, s=s):
            return sd_superq(mirror(P, s) - C(*Af), (0.4, 0.42, 0.22), 2.4)
        add(sn + "ankle", "armour", ankle, mirror_box(around(Af, pad=0.6), s), rigid(sn + "Foot"))

        heel, tip = fb.world((-0.45, 0, 0.2)), fb.world((1.05, 0, 0.15))
        bw = blend(sn + "Foot", sn + "ToeBase", heel * M, tip * M, 0.5)

        def boot(P, s=s):
            """An armoured sabaton: a wedge sloping down to a toe rounded in plan, layered toe plates
            with a ridge, a heel plate and hinge discs at the ankle."""
            L = fb(mirror(P, s))
            x, y, z = L[:, 0], L[:, 1], L[:, 2]
            d = sd_box(L - C(0.25, 0, 0.27), (0.68, 0.38, 0.17), 0.06)
            d = smax(d, plane(L, (0.3, 0, 1), V(0.3, 0, 0.42)), 0.03)
            xp = np.maximum(x - 0.2, 0)
            plan = ((xp / 0.74) ** 3.5 + (np.abs(y) / 0.39) ** 3.5) ** (1 / 3.5)
            d = smax(d, (plan - 1) * 0.39, 0.03)
            for x0, x1 in ((0.3, 0.62), (0.58, 0.96)):                                         # layered toe plates
                d = raise_(d, inter(slab(x, x0, x1), np.abs(y) - 0.34, 0.16 - z), 0.024)
            d = raise_(d, inter(np.abs(y) - 0.022, 0.32 - x, 0.16 - z), 0.012)                 # ridge
            d = raise_(d, inter(-0.24 - x, slab(z, 0.14, 0.4), np.abs(y) - 0.3), 0.022)        # heel plate
            d = cut(d, inter(np.abs(z - 0.2) - 0.006, x - 0.25, 0.3 - np.abs(y) * 0 - 1.0), 0.008)
            hinge = smax(np.sqrt(x ** 2 + (z - 0.44) ** 2) - 0.13, np.abs(y) - 0.43, 0.02)
            hinge = cut(hinge, inter(np.sqrt(x ** 2 + (z - 0.44) ** 2) - 0.05, 0.4 - np.abs(y)), 0.012)
            return np.minimum(d, hinge)
        add(sn + "boot", "armour", boot, mirror_box(around(heel, tip, pad=0.6), s), bw, budget=1.1)

        def sole(P, s=s):
            L = fb(mirror(P, s))
            d = sd_box(L - C(0.29, 0, 0.058), (0.76, 0.4, 0.058), 0.03)
            return cut(d, inter(np.abs(rep(L[:, 0], 0.12)) - 0.03, 0.03 - L[:, 2]), 0.02)
        add(sn + "sole", "joint", sole, mirror_box(around(heel, tip, pad=0.6), s), bw, budget=0.6)

    # ---- purity seal on the right pauldron
    seal_c = V(-1.0, -0.6, 6.07)
    for yy in np.linspace(-1.2, 0.0, 600):          # the right pauldron's front surface
        if sd_superq(pfr(np.array([[1.0, yy, 6.03]], F32)), PR, PN)[0] < 0:
            seal_c = V(-1.0, yy - 0.025, 6.03)
            break
    sw = mix(RightArm=0.8, RightShoulder=0.2)
    seal_decal = Decal(decals["aquila"], 0, seal_c[0] - 0.1, seal_c[0] + 0.1, 2, seal_c[2] - 0.05, seal_c[2] + 0.05,
                       1, -1)

    def seal(P):
        L = P - C(*seal_c)
        rr = np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2)
        ang = np.arctan2(L[:, 2], L[:, 0])
        d = smax(rr - (0.12 + 0.012 * np.sin(ang * 9)), np.abs(L[:, 1]) - 0.03, 0.012)
        d = cut(d, inter(np.abs(rr - 0.09) - 0.006, L[:, 1] + 0.01), 0.006)
        return d - 0.01 * seal_decal(P) * (L[:, 1] < 0)
    add("seal", "wax", seal, around(seal_c, pad=0.25), sw, voxel=0.004)

    def strips(P):
        d = None
        for k, dx in enumerate((-0.05, 0.055)):
            top = seal_c + V(dx, 0.005, -0.08)
            t = np.clip((top[2] - P[:, 2]) / 0.48, 0, 1)
            yc = top[1] - 0.05 * t - 0.04 * t * t + 0.006 * np.sin(P[:, 2] * 40 + k)
            xc = top[0] + dx * 0.6 * t
            b = inter(np.abs(P[:, 0] - xc) - 0.026, np.abs(P[:, 1] - yc) - 0.006, slab(P[:, 2], top[2] - 0.48, top[2]))
            d = b if d is None else np.minimum(d, b)
        return d
    add("strips", "parchment", strips, around(seal_c, seal_c - V(0, 0, 0.6), pad=0.2), sw, voxel=0.004)
    return parts


# --------------------------------------------------------------------------------------------
# the bolt rifle (weapon frame: barrel along -Y, up +Z, the grip at the origin)
# --------------------------------------------------------------------------------------------

def bolter(decals):
    parts = []
    root = rigid("Root")

    def add(name, mat, sdf, box, budget=1.0):
        parts.append(Part(name, mat, sdf, box, root, voxel=0.0045, budget=budget))

    def receiver(P):
        L = P - C(0, -0.3, 0.27)
        Q = absx(L)
        d = sd_box(L, (0.19, 0.98, 0.3), 0.035)
        d = smax(d, plane(Q, (0.7, 0, 0.7), V(0.19, 0, 0.3), 0.07), 0.01)
        d = smax(d, plane(L, (0, -0.6, -0.8), V(0, -0.98, -0.3), 0.16), 0.01)
        d = cut(d, inter(sd_box2(L[:, 1] + 0.12, L[:, 2] + 0.03, (0.5, 0.15), 0.03), 0.16 - Q[:, 0]), 0.018)
        d = cut(d, inter(sd_box2(L[:, 1] + 0.45, L[:, 2] - 0.1, (0.2, 0.07), 0.02), L[:, 0] + 0.12), 0.05)  # ejection
        return cut(d, inter(np.abs(rep(L[:, 1] - 0.5, 0.1)) - 0.02, np.abs(L[:, 1] - 0.55) - 0.25,
                            np.abs(L[:, 2] - 0.05) - 0.12, 0.17 - Q[:, 0]), 0.015)
    add("receiver", "gun_casing", receiver, ((-0.35, -1.4, -0.15), (0.35, 0.8, 0.7)), budget=1.2)
    add("bolt", "metal", lambda P: sd_box(P - C(-0.15, -0.75, 0.37), (0.04, 0.17, 0.05), 0.015),
        ((-0.3, -1.0, 0.2), (0.0, -0.5, 0.5)))

    def rail(P):
        L = P - C(0, -0.45, 0.6)
        return cut(sd_box(L, (0.075, 0.8, 0.04), 0.01), np.abs(rep(L[:, 1], 0.07)) - 0.018, 0.02)
    add("rail", "gun_casing", rail, ((-0.2, -1.35, 0.45), (0.2, 0.45, 0.75)))
    sc = frame(V(0, 0.05, 0.84), (0, -1, 0), (1, 0, 0))

    def scope(P):
        L = sc(P)
        d = sd_tube(L, 0.0, 0.8, lambda zz: 0.1 + 0.03 * smooth(0.55, 0.65, zz), round_=0.015)
        d = smax(d, -sd_tube(L, 0.76, 0.9, 0.095), 0.005)
        return cut(d, inter(np.abs(rep(L[:, 2] - 0.1, 0.09)) - 0.01, slab(L[:, 2], 0.05, 0.45)), 0.01)
    add("scope", "metal", scope, ((-0.25, -0.9, 0.6), (0.25, 0.2, 1.05)), budget=2.5)
    add("scope_lens", "lens", lambda P: sd_tube(sc(P), 0.73, 0.76, 0.1), ((-0.2, -0.85, 0.65), (0.2, -0.6, 1.0)))
    add("mounts", "gun_casing",
        lambda P: union(*(sd_box(P - C(0, yy, 0.71), (0.05, 0.05, 0.08), 0.012) for yy in (-0.12, -0.6))),
        ((-0.15, -0.75, 0.55), (0.15, 0.0, 0.85)))

    def shroud(P):
        L = P - C(0, -1.85, 0.3)
        Q = absx(L)
        d = sd_box(L, (0.15, 0.58, 0.17), 0.04)
        d = smax(d, plane(Q, (0.7, 0, 0.7), V(0.15, 0, 0.17), 0.05), 0.01)
        return cut(d, inter(np.abs(rep(L[:, 1], 0.13)) - 0.035, np.abs(L[:, 2]) - 0.09, np.abs(L[:, 1]) - 0.45,
                            0.1 - Q[:, 0]), 0.03)
    add("shroud", "gun_casing", shroud, ((-0.3, -2.55, 0.05), (0.3, -1.15, 0.55)))
    brl = frame(V(0, -2.3, 0.3), (0, -1, 0), (1, 0, 0))
    add("barrel", "metal", lambda P: sd_tube(brl(P), 0.0, 0.48, 0.085), ((-0.2, -2.9, 0.1), (0.2, -2.2, 0.5)), budget=2.0)

    def muzzle(P):
        L = P - C(0, -2.8, 0.3)
        Q = absx(L)
        d = sd_box(L, (0.13, 0.11, 0.13), 0.03)
        d = cut(d, inter(np.abs(rep(L[:, 1], 0.07)) - 0.02, np.abs(L[:, 2]) - 0.07, np.abs(L[:, 1]) - 0.08,
                         0.08 - Q[:, 0]), 0.05)
        return np.maximum(d, -inter(np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2) - 0.055, L[:, 1]))      # bore
    add("muzzle", "metal", muzzle, ((-0.25, -3.05, 0.1), (0.25, -2.6, 0.5)))

    def stock(P):
        L = P - C(0, 0.95, 0.27)
        d = sd_box(L, (0.11, 0.48, 0.23), 0.04)
        d = np.maximum(d, -sd_box2(L[:, 1], L[:, 2] + 0.02, (0.3, 0.1), 0.05))
        d = smin(d, sd_box(P - C(0, 1.44, 0.22), (0.12, 0.06, 0.3), 0.03), 0.03)
        return cut(d, inter(np.abs(rep(P[:, 2] - 0.22, 0.05)) - 0.01, P[:, 1] - 1.48), 0.008)
    add("stock", "gun_casing", stock, ((-0.25, 0.35, -0.2), (0.25, 1.65, 0.65)))
    gfr = frame(V(0, 0.08, 0.05), V(0, 0.18, -0.67), (1, 0, 0))

    def grip(P):
        L = gfr(P)
        return cut(sd_box(L - C(0, 0, 0.34), (0.1, 0.12, 0.36), 0.05), np.abs(rep(L[:, 2] - 0.1, 0.09)) - 0.012, 0.008)
    add("grip", "gun_casing", grip, ((-0.25, -0.2, -0.8), (0.25, 0.5, 0.2)))
    add("guard", "metal", lambda P: union(sd_capsule(P, (0, -0.26, 0.0), (0, -0.13, -0.24), 0.035),
                                          sd_capsule(P, (0, -0.13, -0.24), (0, 0.04, -0.24), 0.035)),
        ((-0.15, -0.4, -0.4), (0.15, 0.15, 0.15)))
    mf = frame(V(0, -0.72, 0.05), V(0, -0.3, -0.95), (1, 0, 0))

    def magazine(P):
        L = mf(P)
        d = sd_box(L - C(0, 0, 0.48), (0.16, 0.13, 0.5), 0.03)
        return cut(d, inter(np.abs(rep(L[:, 2], 0.09)) - 0.012, slab(L[:, 2], 0.15, 0.9)), 0.01)
    add("magazine", "gun_casing", magazine, ((-0.3, -1.3, -1.1), (0.3, -0.5, 0.2)))
    lgt = frame(V(0.17, -1.5, 0.22), (0, -1, 0), (1, 0, 0))
    add("light", "metal", lambda P: sd_tube(lgt(P), 0.0, 0.35, 0.06, round_=0.015), ((0.0, -2.0, 0.05), (0.35, -1.35, 0.4)))
    return parts
