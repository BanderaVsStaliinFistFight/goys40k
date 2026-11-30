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
# hard-surface helpers: chamfered booleans (45 degree bevels of width k), plates lying on forms
# --------------------------------------------------------------------------------------------

SQ12 = F32(math.sqrt(0.5))


def cmax(a, b, k):
    """Intersection with a 45 degree chamfer of size k along the edge."""
    return np.maximum(np.maximum(a, b), (a + b + k) * SQ12)


def cmin(a, b, k):
    """Union with a 45 degree fillet-chamfer of size k in the corner."""
    return np.minimum(np.minimum(a, b), (a + b - k) * SQ12)


def plate(form, region, t=0.06, gap=0.0, k=0.022):
    """An armour plate lying on a form: a shell from `gap` to `gap + t` above the form's surface,
    inside the region (negative inside), its edges chamfered."""
    return cmax(np.abs(form - gap - t / 2) - t / 2, region, k)


def superellipse(a, b, ra, rb, n):
    """2D superellipse |a/ra|^n + |b/rb|^n = 1 in the coordinates a, b (an infinite prism)."""
    k = ((np.abs(a) / ra) ** n + (np.abs(b) / rb) ** n) ** (1 / n)
    return (k - 1) * np.minimum(ra, rb)


# --------------------------------------------------------------------------------------------
# proportions and decal placements (shared with the build's paint)
# --------------------------------------------------------------------------------------------

HELMET_SCALE, HELMET_PIVOT = 1.16, V(0, 0.02, 6.62)
AQUILA = (0, -0.84, 0.84, 2, 5.32, 6.08, 1, -1)                # breastplate, seen from the front
_A = B("LeftArm")
PAULDRON_C = _A + V(0.22, 0.03, -0.03)                          # left pauldron centre
PAULDRON_F = frame(PAULDRON_C, (0.42, 0, 1), (1, 0, 0))         # its frame (local +y: back)
PAULDRON_R, PAULDRON_N = (0.6, 0.55, 0.64), 2.5
_pc = PAULDRON_F.world((0.56, 0, 0.22))                         # centre of its outer face
CHAPTER_PAULDRON = (1, _pc[1] + 0.3, _pc[1] - 0.3, 2, _pc[2] - 0.27, _pc[2] + 0.33, 0, 1)
ARROW_PAULDRON = (1, _pc[1] - 0.2, _pc[1] + 0.2, 2, _pc[2] - 0.16, _pc[2] + 0.24, 0, -1)
_K, _Af = B("LeftLeg"), B("LeftFoot")
KNEE_FRAME = frame(_K, _Af - _K, (1, 0, 0))
KNEE_C = V(0.0, 0.3, 0.02)                                     # kneepad centre in the shin frame
_kw = KNEE_FRAME.world(KNEE_C)
CHAPTER_KNEE = (0, _kw[0] - 0.23, _kw[0] + 0.23, 2, _kw[2] - 0.2, _kw[2] + 0.27, 1, -1)
STRIPE_HALF_WIDTH = 0.125 * HELMET_SCALE                        # the helmet's crest stripe


# --------------------------------------------------------------------------------------------
# the Space Marine: Mk X Tacticus power armour, Ultramarines
# --------------------------------------------------------------------------------------------

def side_name(s):
    return "Left" if s > 0 else "Right"


def marine(decals):
    """All parts of the marine.  decals: alpha arrays 'aquila', 'skull', 'chapter', 'arrow'.

    Realistic proportions on the base game's (human proportioned) skeleton: a helmet a little
    larger than a man's head, pauldrons over the shoulder joints, a broad chest over a narrower
    waist, armoured limbs.  Anatomical forms (rib cage, pectorals, thigh and calf muscles) carry
    plates with a real thickness and 45 degree chamfered edges, layered with visible seams."""
    parts = []

    def add(name, mat, sdf, box, weight, **kw):
        parts.append(Part(name, mat, sdf, box, weight, **kw))

    aquila = Decal(decals["aquila"], *AQUILA)
    head, spine, hip = rigid("head"), rigid("back_mid"), rigid("Hip")
    Hs, Hp = F32(HELMET_SCALE), HELMET_PIVOT.astype(F32)

    def helmet_space(P):
        """Helmet parts are designed at 1/HELMET_SCALE around the pivot."""
        return (P - Hp) / Hs + Hp

    # ---- helmet: Mk X - a rounded dome, an angular faceplate with chamfered cheeks, a prow-shaped
    # rebreather with a vertical grille, recessed angular eye sockets under a heavy brow ---------------
    lens_c = V(0.125, -0.392, 6.668)
    eye = euler(lens_c, ry=-17)
    snout_f = euler(V(0, -0.35, 6.452), rx=16)
    brow_f = euler(V(0.13, -0.352, 6.745), rx=-8, ry=-16)
    cheek_f = euler(V(0.205, -0.25, 6.5), rz=26)

    def helmet(P):
        Q = absx(helmet_space(P))
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        dome = sd_superq(Q - C(0, 0.07, 6.73), (0.3, 0.36, 0.335), 2.3)
        face = sd_box(Q - C(0, -0.15, 6.6), (0.25, 0.21, 0.2), 0.03)
        face = cmax(face, plane(Q, (0.72, -0.69, 0), V(0.25, -0.2, 0)), 0.02)                # chamfered cheeks
        face = cmax(face, plane(Q, (0, -0.55, -0.83), V(0, -0.36, 6.42)), 0.02)               # chin chamfer
        face = cmax(face, plane(Q, (0.5, -0.3, -0.81), V(0.22, -0.25, 6.42)), 0.02)
        d = smin(dome, face, 0.035)
        sn = snout_f(Q)
        snout = sd_box(sn, (0.135, 0.1, 0.115), 0.02)
        snout = cmax(snout, sn[:, 0] * math.sin(0.42) - sn[:, 1] * math.cos(0.42) - 0.088, 0.015)   # prow
        snout = cmax(snout, plane(sn, (0, -0.6, -0.8), V(0, -0.1, -0.115), 0.03), 0.012)
        d = cmin(d, snout, 0.02)
        d = cmin(d, cmax(sd_box(cheek_f(Q), (0.07, 0.115, 0.125), 0.015),
                         plane(cheek_f(Q), (0.7, -0.7, 0), V(0.07, -0.115, 0), 0.03), 0.01), 0.015)
        d = cmin(d, sd_box(brow_f(Q), (0.15, 0.055, 0.028), 0.01), 0.012)
        sock = cmax(sd_box(eye(Q), (0.1, 0.09, 0.05), 0.012), plane(eye(Q), (0.5, 0, -0.86), V(0.1, 0, -0.05)), 0.01)
        d = np.maximum(d, -sock)                                                             # eye sockets
        vx = Q - C(0.305, 0.06, 6.62)                                                         # vox units
        ring = np.sqrt(vx[:, 1] ** 2 + vx[:, 2] ** 2)
        d = cmin(d, cmax(ring - 0.125, np.abs(vx[:, 0]) - 0.045, 0.02), 0.015)
        d = cut(d, inter(np.abs(rep(ring, 0.035)) - 0.008, ring - 0.1, 0.02 - vx[:, 0]), 0.009)
        d = cut(d, inter(np.abs(rep(sn[:, 0], 0.034)) - 0.0095, sn[:, 0] - 0.1, np.abs(sn[:, 2] + 0.005) - 0.072,
                         sn[:, 1] + 0.04), 0.026)                                            # rebreather grille
        ch = cheek_f(Q)
        d = cut(d, inter(np.abs(rep(ch[:, 2], 0.038)) - 0.009, np.abs(ch[:, 2]) - 0.072, np.abs(ch[:, 1] + 0.01) - 0.065,
                         0.035 - ch[:, 0]), 0.012)                                            # cheek vents
        d = raise_(d, inter(x - 0.04, 6.8 - z, y - 0.36, -0.2 - y), 0.012)                    # crest ridge
        d = cut(d, inter(np.abs(x - 0.125) - 0.0055, 6.86 - z, y - 0.38), 0.007)              # stripe seams
        d = cut(d, inter(np.abs(z - 6.47 + 0.55 * y) - 0.0055, 0.18 - x, y + 0.05), 0.006)   # face seam
        d = cmin(d, cmax(sd_superq(Q - C(0, 0.2, 6.5), (0.3, 0.24, 0.12), 2.4),                # rear neck guard
                         plane(Q, (0, -0.8, 0.6), V(0, 0.15, 6.5)), 0.015), 0.03)
        return d * Hs
    add("helmet", "armour", helmet, ((-0.5, -0.65, 6.15), (0.5, 0.6, 7.25)), head, voxel=0.0045, budget=3.5,
        sym=True)

    def lenses(P):
        L = eye(absx(helmet_space(P))) - C(0, 0.02, 0)
        d = cmax(sd_box(L, (0.088, 0.02, 0.042), 0.012), plane(L, (0.5, 0, -0.86), V(0.088, 0, -0.042), 0.012), 0.008)
        return d * Hs
    add("lenses", "lens", lenses, ((-0.35, -0.55, 6.5), (0.35, -0.3, 6.85)), head, voxel=0.004, budget=1.5, sym=True)

    def neck(P):
        d = sd_tube(P - C(0, 0.05, 0), 5.9, 6.45, 0.28, 1.0, 1.05, 0.04)
        return cut(d, np.abs(rep(P[:, 2], 0.055)) - 0.011, 0.012)
    add("neck", "joint", neck, ((-0.4, -0.4, 5.8), (0.4, 0.45, 6.55)),
        blend("back_mid", "head", V(0, 0, 6.0), V(0, 0, 6.45)), sym=True, budget=0.15, voxel=0.009, low_voxel=0.03)

    def gorget(P):
        """A high armoured collar: a chamfered ring, highest at the back, cut low at the front."""
        Q = absx(P)
        L = Q - C(0, 0.1, 0)
        rad = sd_radial(L, lambda zz: 0.47 - 0.12 * np.clip((zz - 6.05) / 0.42, 0, 1), 1.0, 0.92)
        d = plate(rad, inter(slab(Q[:, 2], 6.02, 6.5), Q[:, 2] - 6.24 - 0.26 * np.clip(Q[:, 1] + 0.1, 0, 1) / 0.5),
                  t=0.06, gap=-0.02, k=0.02)
        return cut(d, np.abs(Q[:, 2] - 6.12) - 0.006, 0.008)
    add("gorget", "armour", gorget, ((-0.65, -0.55, 5.9), (0.65, 0.75, 6.65)), spine, sym=True, budget=1.2)

    # ---- torso: anatomical forms under a keeled breastplate, overlapping abdominal lames ----------------
    def chest_form(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.07, 5.58), (0.78, 0.55, 0.56), 2.5)                       # rib cage
        d = smin(d, sd_superq(Q - C(0.32, -0.33, 5.7), (0.36, 0.22, 0.27), 2.2), 0.08)    # pectorals
        d = smin(d, sd_superq(Q - C(0, -0.36, 5.64), (0.16, 0.2, 0.34), 2.2), 0.08)       # sternum
        d = smin(d, sd_superq(Q - C(0, 0.3, 5.82), (0.7, 0.4, 0.38), 2.2), 0.1)          # upper back
        d = smin(d, sd_superq(Q - C(0.52, 0.12, 5.38), (0.26, 0.38, 0.4), 2.2), 0.12)    # lats
        return smin(d, sd_superq(Q - C(0, 0.07, 5.0), (0.56, 0.42, 0.34), 2.4), 0.12)    # waist
    add("chest", "armour", chest_form, ((-1.0, -0.75, 4.55), (1.0, 0.9, 6.3)), spine, sym=True, budget=0.45,
        voxel=0.008)

    def breast_region(Q):
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        u = x / 0.76
        return inter(x - 0.76, 5.12 + 0.3 * u * u - z, z - 6.12 + 0.16 * u * u, y + 0.02)

    g1 = claws(V(0.4, -0.64, 5.78), (1, 0, -0.6), (0.25, -1, 0.1))
    g2 = claws(V(-0.5, -0.58, 5.4), (0.4, 0, 1), (-0.35, -1, 0), n=2, length=0.16)

    def breast_paint(P):
        return np.maximum(g1(P), g2(P))

    def breastplate(P):
        Q = absx(P)
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        reg = breast_region(Q)
        d = plate(chest_form(P), reg, t=0.075, k=0.03)
        d = raise_(d, inter(x - 0.028, slab(z, 5.14, 5.42), y + 0.3), 0.014)                 # keel below the eagle
        d = cut(d, np.abs(reg + 0.075) - 0.0065, 0.011)                                     # inset panel line
        d = cut(d, inter(np.abs(z - 5.38 - 0.2 * (x / 0.76) ** 2) - 0.0055, 0.28 - x, x - 0.7), 0.009)
        d = d - 0.034 * aquila(P) * (y < -0.3)
        return d + 0.016 * breast_paint(P)
    add("breastplate", "armour", breastplate, ((-0.95, -0.9, 4.95), (0.95, 0.25, 6.3)), spine, voxel=0.0045,
        budget=1.7, paint=breast_paint, sym=True)

    skull_y = -0.72
    for yy in np.linspace(-1.1, -0.3, 400):          # the front of the breastplate behind the skull
        if breastplate(np.array([[0.0, yy, 5.72]], F32))[0] < 0:
            skull_y = yy - 0.03
            break
    skull_chest = Decal(decals["skull"], 0, -0.12, 0.12, 2, 5.6, 5.84, 1, -1)

    def chest_skull(P):
        d = sd_superq(P - C(0, skull_y, 5.72), (0.11, 0.065, 0.13), 2.3)
        return d - 0.024 * skull_chest(P) * (P[:, 1] < skull_y)
    add("chest_skull", "trim", chest_skull, ((-0.2, skull_y - 0.15, 5.5), (0.2, skull_y + 0.15, 5.95)), spine,
        voxel=0.004, budget=2.5, sym=True)

    abd_w = blend("Hip", "back_mid", V(0, 0, 4.3), V(0, 0, 4.95), 0.9)

    def abdomen(P):
        L = P - C(0, 0.06, 0)
        d = sd_tube(L, 4.2, 4.98, 0.53, 1.0, 0.78, 0.04)
        d = cut(d, np.abs(rep(P[:, 2] - 4.2, 0.055)) - 0.012, 0.012)
        return cut(d, np.abs(rep(np.arctan2(L[:, 1], L[:, 0]) * 0.55, 0.05)) - 0.0065, 0.01)
    add("abdomen", "joint", abdomen, ((-0.7, -0.55, 4.1), (0.7, 0.6, 5.1)), abd_w, sym=True, budget=0.5,
        voxel=0.008, low_voxel=0.03)

    def lames(P):
        Q = absx(P)
        L = Q - C(0, 0.06, 0)
        ang = np.arctan2(L[:, 0], -L[:, 1])
        rad = sd_radial(L, 0.53, 1.0, 0.78)
        d = None
        for z0, z1, off in ((4.9, 5.14, 0.08), (4.7, 4.94, 0.07), (4.5, 4.74, 0.06)):
            b = plate(rad, inter(slab(Q[:, 2], z0, z1), (np.abs(ang) - 1.1) * 0.5), t=0.045, gap=off - 0.045, k=0.02)
            d = b if d is None else np.minimum(d, b)
        return raise_(d, inter(Q[:, 0] - 0.016, slab(Q[:, 2], 4.52, 5.12), 0.5 - np.abs(Q[:, 1])), 0.008)
    add("lames", "armour", lames, ((-0.8, -0.65, 4.35), (0.8, 0.4, 5.25)), abd_w, sym=True, budget=1.2)

    def flanks(P):
        L = P - C(0, 0.06, 0)
        rad = sd_radial(L, 0.58, 1.0, 0.8)
        d = plate(rad, inter(slab(P[:, 2], 4.32, 4.9), np.abs(L[:, 1]) - 0.28), t=0.05, gap=-0.01, k=0.02)
        return cut(d, np.abs(P[:, 2] - 4.6) - 0.006, 0.008)
    add("flanks", "armour", flanks, ((-0.8, -0.45, 4.2), (0.8, 0.5, 5.0)), abd_w, sym=True)

    cable_segs = []
    for dz in (0.0, 0.12):
        a, b, c = V(0.46, 0.75, 4.97 - dz), V(0.68, 0.46, 4.8 - dz), V(0.6, 0.18, 4.6 - dz * 0.6)
        pts = [(1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c for t in np.linspace(0, 1, 9)]
        cable_segs += list(zip(pts[:-1], pts[1:]))

    def cables(P):
        Q = absx(P)
        d = union(*(sd_capsule(Q, p0, p1, 0.044) for p0, p1 in cable_segs))
        return cut(d, np.abs(rep(Q[:, 2] * 0.8 + Q[:, 1] * 0.6, 0.042)) - 0.008, 0.01)
    add("cables", "joint", cables, ((-0.9, 0.0, 4.3), (0.9, 0.95, 5.15)), spine, sym=True, budget=0.8)

    # ---- belt, buckle, pouches, grenades, codpiece, tassets, tabard --------------------------------------
    def belt(P):
        d = cmax(sd_radial(P - C(0, 0.06, 0), 0.7, 1.0, 0.8), slab(P[:, 2], 4.07, 4.33), 0.02)
        return cut(d, np.abs(np.abs(P[:, 2] - 4.2) - 0.095) - 0.0055, 0.006)              # stitching lines
    add("belt", "leather", belt, ((-0.85, -0.65, 3.95), (0.85, 0.75, 4.45)), hip, sym=True, budget=0.6)

    skull_buckle = Decal(decals["skull"], 0, -0.14, 0.14, 2, 4.07, 4.33, 1, -1)

    def buckle(P):
        L = P - C(0, -0.53, 4.2)
        d = cmax(sd_box(L, (0.17, 0.05, 0.14), 0.01), plane(absx(L), (0.6, -0.8, 0), V(0.17, -0.05, 0), 0.02), 0.01)
        d = cut(d, inter(np.abs(sd_box2(L[:, 0], L[:, 2], (0.17, 0.14), 0.02) + 0.025) - 0.0055, L[:, 1] + 0.02), 0.008)
        return d - 0.026 * skull_buckle(P) * (L[:, 1] < -0.03)
    add("buckle", "trim", buckle, ((-0.3, -0.75, 3.95), (0.3, -0.4, 4.45)), hip, voxel=0.004, budget=1.4, sym=True)

    for s in (1, -1):
        def pouch(P, s=s):
            Q = mirror(P, s)
            d = sd_box(Q - C(0.4, 0.69, 4.08), (0.16, 0.08, 0.14), 0.025)
            d = cmin(d, sd_box(Q - C(0.4, 0.705, 4.19), (0.175, 0.095, 0.045), 0.015), 0.005)   # flap
            return cut(d, inter(np.abs(Q[:, 0] - 0.4) - 0.02, np.abs(Q[:, 2] - 4.13) - 0.02, 0.75 - Q[:, 1]), 0.01)
        add(f"pouch{s}", "leather", pouch, mirror_box(((0.15, 0.5, 3.85), (0.65, 0.9, 4.35)), s), hip)

        def grenades(P, s=s):
            Q = mirror(P, s)
            d = None
            for yy in (-0.16, 0.03):
                g = sd_tube(Q - C(0.76, yy, 0), 3.99, 4.29, 0.066, round_=0.025)
                g = cut(g, inter(np.abs(rep(Q[:, 2] - 4.14, 0.045)) - 0.008, np.abs(Q[:, 2] - 4.14) - 0.09), 0.008)
                d = g if d is None else np.minimum(d, g)
            return d
        add(f"grenades{s}", "metal", grenades, mirror_box(((0.6, -0.3, 3.9), (0.95, 0.2, 4.4)), s), hip)

    hip_skull = Decal(decals["skull"], 0, 0.39, 0.61, 2, 4.09, 4.31, 1, -1)

    def hipskull(P):
        d = sd_superq(P - C(0.5, -0.37, 4.2), (0.1, 0.055, 0.11), 2.3)
        return d - 0.018 * hip_skull(P) * (P[:, 1] < -0.38)
    add("hipskull", "trim", hipskull, ((0.3, -0.55, 4.0), (0.7, -0.2, 4.4)), hip, voxel=0.004)

    gf = euler(V(0, -0.42, 3.82))

    def pelvis(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.07, 3.9), (0.56, 0.44, 0.32), 2.3)
        L = gf(Q)
        g = sd_box(L, (0.2, 0.06, 0.21), 0.01)
        g = cmax(g, plane(L, (0.45, 0, -0.9), V(0, 0, -0.21)), 0.015)                      # pointed lower edge
        g = cmax(g, plane(L, (0.25, -0.97, 0), V(0, -0.06, 0)), 0.012)                     # ridge
        g = cut(g, inter(np.abs(sd_box2(L[:, 0], L[:, 2], (0.2, 0.21), 0.01) + 0.04) - 0.0055, L[:, 1] + 0.03), 0.008)
        d = np.minimum(d, g)
        rear = cmax(sd_box(Q - C(0, 0.46, 3.9), (0.42, 0.07, 0.24), 0.01),
                    plane(Q, (0.6, 0.8, 0), V(0.42, 0.53, 3.9), 0.03), 0.015)
        return np.minimum(d, rear)
    add("pelvis", "armour", pelvis, ((-0.75, -0.6, 3.45), (0.75, 0.65, 4.3)), hip, sym=True)

    t_top, t_bot = 4.12, 2.86

    def tabard(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        t = np.clip((t_top - z) / (t_top - t_bot), 0, 1)
        yc = (-0.58 - 0.06 * t + 0.03 * t * t + 0.022 * np.sin(x * 26 + z * 2.5) * t ** 0.7 +
              0.008 * np.sin(x * 61 + 1.3) * t + 0.004 * np.sin(z * 19 + x * 9))
        half_w = 0.16 + 0.03 * t + 0.008 * np.sin(z * 9)
        d = np.maximum(slab(z, t_bot, t_top), np.abs(x) - half_w)
        d = smax(d, np.abs(y - yc) - 0.012, 0.004)
        d = cut(d, np.abs(np.abs(x) - half_w + 0.04) - 0.004, 0.004)                      # hem lines
        return np.maximum(d, -inter(np.abs(rep(x, 0.026)) - 0.0065, z - t_bot - 0.06))    # fringe
    add("tabard", "cloth", tabard, ((-0.32, -0.8, 2.75), (0.32, -0.45, 4.2)), hip, voxel=0.004, sym=True)

    for s in (1, -1):
        def tasset(P, s=s):
            Q = mirror(P, s)
            L = Q - C(0, 0.06, 0)
            rad = sd_radial(L, lambda zz: 0.78 + 0.1 * np.clip((4.1 - zz) / 0.7, 0, 1), 1.0, 0.72)
            outline = sd_box2(L[:, 1] - 0.01, Q[:, 2] - 3.76, (0.32, 0.36), 0.08)
            d = plate(rad, inter(outline, 0.28 - L[:, 0]), t=0.05, gap=-0.01, k=0.02)
            d = raise_(d, inter(np.abs(Q[:, 2] - 4.0) - 0.028, rad - 0.08), 0.01)
            return cut(d, inter(np.abs(outline + 0.05) - 0.0055, -rad), 0.007)
        add(f"tasset{s}", "armour", tasset, mirror_box(((0.35, -0.45, 3.3), (1.0, 0.5, 4.2)), s),
            mix(**{"Hip": 0.5, side_name(s) + "UpLeg": 0.5}), budget=1.5)

    # ---- backpack ---------------------------------------------------------------------------------------
    def backpack(P):
        L = absx(P) - C(0, 0.86, 5.6)
        x, y, z = L[:, 0], L[:, 1], L[:, 2]
        d = sd_box(L, (0.58, 0.27, 0.64), 0.015)
        d = cmax(d, plane(L, (0.7, 0.7, 0), V(0.58, 0.27, 0), 0.13), 0.015)
        d = cmax(d, plane(L, (0, 0.6, 0.8), V(0, 0.27, 0.64), 0.11), 0.015)
        d = cmax(d, plane(L, (0, 0.6, -0.8), V(0, 0.27, -0.64), 0.11), 0.015)
        d = cmax(d, plane(L, (0.7, 0, 0.7), V(0.58, 0, 0.64), 0.08), 0.015)
        d = cut(d, inter(np.abs(rep(z + 0.28, 0.068)) - 0.02, x - 0.3, np.abs(z + 0.28) - 0.17, 0.18 - y), 0.04)
        d = raise_(d, inter(x - 0.045, np.abs(z - 0.26) - 0.27, 0.18 - y), 0.018)
        d = cut(d, inter(np.abs(sd_box2(x, z, (0.42, 0.53), 0.04)) - 0.0065, 0.2 - y), 0.01)
        return np.minimum(d, nearest(L, [C(0.44, 0.245, zz) for zz in (0.49, -0.53)]) - 0.026)
    add("backpack", "armour", backpack, ((-0.75, 0.5, 4.8), (0.75, 1.25, 6.4)), spine, sym=True)

    def pack_top(P):
        Q = absx(P)
        d = cmax(sd_box(Q - C(0, 0.8, 6.28), (0.46, 0.22, 0.1), 0.012),
                 plane(Q, (0, 0.6, 0.8), V(0, 1.02, 6.38), 0.06), 0.012)
        L = Q - C(0.38, 0.9, 6.14)
        th = cmax(sd_superq(L, (0.22, 0.21, 0.23), 2.6), plane(L, (0, 0, -1), V(0, 0, -0.2)), 0.015)
        d = np.minimum(d, th)
        return cut(d, inter(np.abs(rep(L[:, 2], 0.045)) - 0.011, np.abs(L[:, 0]) - 0.14, np.abs(L[:, 2]) - 0.12,
                            0.13 - L[:, 1]), 0.018)
    add("pack_top", "armour", pack_top, ((-0.75, 0.45, 5.85), (0.75, 1.25, 6.55)), spine, sym=True)

    ex_f = frame(V(0.36, 0.94, 6.2), (0, 0.42, 1), (1, 0, 0))

    def exhausts(P):
        L = ex_f(absx(P))
        d = sd_tube(L, -0.05, 0.46, lambda zz: 0.125 + 0.012 * np.clip(zz / 0.45, 0, 1), round_=0.012)
        d = np.maximum(d, -sd_tube(L, 0.32, 0.7, 0.095))
        return cut(d, inter(np.abs(rep(L[:, 2] - 0.05, 0.06)) - 0.012, L[:, 2] - 0.27, 0.02 - L[:, 2]), 0.012)
    add("exhausts", "metal", exhausts, ((-0.65, 0.7, 5.95), (0.65, 1.3, 6.8)), spine, sym=True)

    # ---- pauldrons, arms, legs (designed on the left, mirrored) ---------------------------------------
    A, F, H, N = (B("Left" + k) for k in ("Arm", "ForeArm", "Hand", "_Hand_node"))
    Uj, K, Af, T = (B("Left" + k) for k in ("UpLeg", "Leg", "Foot", "ToeBase"))
    pcen, pfr, PR, PN = PAULDRON_C, PAULDRON_F, PAULDRON_R, PAULDRON_N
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

    def thigh_form(L):
        d = sd_tube(L, -0.04, lt - 0.06, lambda zz: 0.38 - 0.08 * np.clip(zz / lt, 0, 1), 1.0, 0.94, 0.1)
        d = smin(d, sd_superq(L - C(0.04, 0.1, 0.62), (0.3, 0.25, 0.58), 2.0), 0.12)     # quadriceps
        return smin(d, sd_superq(L - C(0.0, -0.1, 0.5), (0.28, 0.23, 0.52), 2.0), 0.12)  # hamstrings

    def shin_form(L):
        r = lambda z: (0.32 + 0.045 * np.sin(np.pi * np.clip(z / 1.25, 0, 1)) - 0.045 * smooth(0.95, 1.4, z) +  # noqa
                       0.09 * smooth(1.38, 1.62, z))
        d = sd_tube(L, 0.06, ls - 0.02, r, 1.0, 1.06, 0.07)
        return smin(d, sd_superq(L - C(0.0, -0.16, 0.5), (0.27, 0.23, 0.45), 2.0), 0.16)  # calf

    def vambrace_form(L):
        t = np.clip(L[:, 2] / lf, 0, 1)
        rr = 0.255 + 0.03 * np.sin(np.pi * 0.85 * t)
        return cmax(superellipse(L[:, 0], L[:, 1], rr * 1.08, rr * 0.92, 3.2), slab(L[:, 2], 0.08, lf - 0.03), 0.04)

    studs = []
    for k in range(16):
        a = 2 * math.pi * (k + 0.5) / 16
        zs = 0.13
        rho = ((1 - (zs / PR[2]) ** PN) / (abs(math.cos(a) / PR[0]) ** PN + abs(math.sin(a) / PR[1]) ** PN)) ** (1 / PN)
        studs.append(C(rho * math.cos(a), rho * math.sin(a), zs))
    kc = KNEE_C
    knee_rivets = [C(*(kc + V(0.25 * math.cos(a), 0.12, 0.3 * math.sin(a)))) for a in (0.6, 2.55, 3.75, 5.7)]

    for s in (1, -1):
        sn = side_name(s)
        M = np.array([s, 1, 1], float)        # left design -> this side (points and directions)

        # pauldron: a shell over the shoulder joint, open below, a chamfered lower edge, a groove ring,
        # the Chapter symbol or the squad marking, a braided gold rim with studs
        icon = Decal(decals["chapter"], *CHAPTER_PAULDRON) if s > 0 else Decal(decals["arrow"], *ARROW_PAULDRON)
        gp = pfr.world((0.42, -0.32, 0.4)) if s > 0 else pfr.world((0.36, -0.38, 0.36))
        pg = claws(gp * M, (V(0, -1, 0.6) if s > 0 else V(0.3, -1, -0.3)) * M, (gp - pcen) * M,
                   length=0.18 if s > 0 else 0.16)

        def pauldron(P, icon=icon, pg=pg, s=s):
            L = pfr(mirror(P, s))
            d = plate(sd_superq(L, PR, PN), -(L[:, 2] + 0.08), t=0.05, gap=-0.05, k=0.02)
            d = cut(d, np.abs(L[:, 2] - 0.46) - 0.0065, 0.009)
            d = cut(d, inter(np.abs(L[:, 2] - 0.18) - 0.0055, -L[:, 0] - 0.16), 0.008)
            d = d - 0.012 * icon(P) * (P[:, 0] * s > 1.2)
            return d + 0.015 * pg(P)
        add(sn + "pauldron", "armour", pauldron, mirror_box(around(pcen, pad=0.85), s),
            mix(**{sn + "Arm": 0.8, sn + "Shoulder": 0.2}), paint=pg, budget=1.1)

        def rim(P, s=s):
            L = pfr(mirror(P, s))
            d = plate(sd_superq(L, PR, PN), np.abs(L[:, 2]) - 0.08, t=0.035, gap=-0.012, k=0.012)
            ang = np.arctan2(L[:, 1], L[:, 0])
            d = cut(d, np.abs(rep(ang * 0.6 + L[:, 2] * 1.3, 0.04)) - 0.0095, 0.01)          # braid
            return np.minimum(d, nearest(L, studs) - 0.024)
        add(sn + "pauldron_rim", "trim", rim, mirror_box(around(pcen, pad=0.8), s),
            mix(**{sn + "Arm": 0.8, sn + "Shoulder": 0.2}), voxel=0.0045, budget=1.2)

        # upper arm: ribbed undersuit, two overlapping chamfered bands, elbow joint and cop
        def upperarm(P, s=s):
            L = fa(mirror(P, s))
            d = sd_tube(L, -0.15, la, lambda zz: 0.215 - 0.025 * zz / la, round_=0.04)
            return cut(d, np.abs(rep(L[:, 2], 0.06)) - 0.011, 0.011)
        add(sn + "upperarm", "joint", upperarm, mirror_box(around(A, F, pad=0.4), s), rigid(sn + "Arm"), budget=0.6,
            low_voxel=0.03)

        def rerebrace(P, s=s):
            L = fa(mirror(P, s))
            d = None
            for z0, z1, r0 in ((0.32, 0.64, 0.255), (0.58, 0.93, 0.27)):
                form = sd_radial(L, lambda zz, z0=z0, z1=z1, r0=r0: r0 + 0.018 * np.clip((zz - z0) / (z1 - z0), 0, 1))
                b = plate(form, slab(L[:, 2], z0, z1), t=0.035, gap=-0.035, k=0.014)
                d = b if d is None else np.minimum(d, b)
            return d
        add(sn + "rerebrace", "armour", rerebrace, mirror_box(around(A, F, pad=0.45), s), rigid(sn + "Arm"))

        def elbow(P, s=s):
            L = fa(mirror(P, s)) - C(0, 0, la)
            return cut(sd_sphere(L, 0.23), np.abs(rep(L[:, 2], 0.05)) - 0.01, 0.01)
        add(sn + "elbow", "joint", elbow, mirror_box(around(F, pad=0.35), s),
            mix(**{sn + "Arm": 0.5, sn + "ForeArm": 0.5}), budget=0.6, voxel=0.009, low_voxel=0.03)

        cop_f = frame(fa.world((0.03, -0.15, la)), F - A, (0, 0, 1))

        def elbowcop(P, s=s, cop_f=cop_f):
            L = cop_f(mirror(P, s))
            d = sd_superq(L, (0.17, 0.12, 0.17), 2.4)
            d = cmax(d, plane(L, (0.0, -0.98, 0.2), V(0, -0.12, 0)), 0.015)
            return cmax(d, plane(absx(L), (0.5, -0.86, 0), V(0, -0.12, 0)), 0.012)          # ridge
        add(sn + "elbowcop", "armour", elbowcop, mirror_box(around(cop_f.o, pad=0.3), s), rigid(sn + "ForeArm"),
            budget=2.0)

        # forearm: a massive vambrace, faceted in section, a raised outer plate and a wrist lip
        if s < 0:
            gp = ff.world((0.0, 0.27, 0.45))
            vg = claws(gp * M, ff.dir((0.3, 0, 0.6)) * M, ff.dir((0, 1, 0)) * M, length=0.18)
        else:
            gp = ff.world((0.18, 0.22, 0.6))
            vg = claws(gp * M, ff.dir((0.5, 0.2, 0.5)) * M, ff.dir((0.4, 1, 0)) * M, n=2, length=0.15)

        def vambrace(P, s=s, vg=vg):
            L = ff(mirror(P, s))
            form = vambrace_form(L)
            d = np.maximum(form, -inter(superellipse(L[:, 0], L[:, 1], 0.2, 0.18, 3.0), L[:, 2] - lf + 0.06))
            top = plate(form, inter(slab(L[:, 2], 0.2, lf - 0.13), np.abs(L[:, 1]) - 0.17, -L[:, 0]), t=0.03,
                        gap=-0.005, k=0.012)
            d = np.minimum(d, top)
            for zc in (0.17, lf - 0.1):
                d = cut(d, np.abs(L[:, 2] - zc) - 0.0065, 0.009)
            return d + 0.015 * vg(P)
        add(sn + "vambrace", "armour", vambrace, mirror_box(around(F, H, pad=0.45), s),
            blend(sn + "ForeArm", sn + "ForeArmRoll", F * M, H * M, 0.8), paint=vg, budget=1.4)

        def cuff(P, s=s):
            L = ff(mirror(P, s)) - C(0, 0, lf - 0.02)
            return cut(sd_torus(L, 0.2, 0.05), np.abs(rep(np.arctan2(L[:, 1], L[:, 0]) * 0.2, 0.034)) - 0.007, 0.009)
        add(sn + "cuff", "joint", cuff, mirror_box(around(H, pad=0.4), s), rigid(sn + "Hand"), budget=0.6,
            low_voxel=0.025)

        if s > 0:   # wrist auspex with a red light
            dev_f = frame(ff.world((0.08, 0.26, 0.62)), H - F, (0, 0, 1))
            add("wristbox", "joint", lambda P: sd_box(dev_f(P), (0.05, 0.045, 0.11), 0.012),
                around(dev_f.o, pad=0.22), rigid("LeftForeArm"), voxel=0.004)
            add("wristlight", "lens", lambda P: sd_superq(dev_f(P) - C(0, 0.045, 0.03), (0.03, 0.013, 0.03), 2.0),
                around(dev_f.o, pad=0.18), rigid("LeftForeArm"), voxel=0.004)

        # gauntlet: a clenched, articulated fist round the weapon grip at the hand node
        def gauntlet(P, s=s):
            L = fh(mirror(P, s)) / F32(1.05)
            x, y, z = L[:, 0], L[:, 1], L[:, 2]
            d = sd_box(L - C(0, 0, 0.24), (0.14, 0.17, 0.17), 0.04)
            for k in range(4):
                yk = (k - 1.5) * 0.085
                d = cmin(d, sd_box(L - C(-0.03, yk, 0.41), (0.09, 0.036, 0.06), 0.02), 0.008)
                d = np.minimum(d, sd_box(L - C(-0.13, yk, 0.37), (0.05, 0.034, 0.055), 0.018))
                d = np.minimum(d, sd_box(L - C(0.115, yk, 0.37), (0.04, 0.034, 0.05), 0.012))
            d = np.minimum(d, cmax(sd_box(L - C(0.13, 0, 0.22), (0.035, 0.15, 0.09), 0.01),
                                   plane(L, (0.7, 0, 0.7), V(0.165, 0, 0.31)), 0.01))
            d = smin(d, sd_capsule(L, (-0.06, -0.17, 0.12), (-0.12, -0.13, 0.32), 0.055), 0.02)
            d = cut(d, inter(np.abs(rep(y + 0.0425, 0.085)) - 0.0055, np.abs(y) - 0.17, 0.3 - z, x), 0.012)
            return d * F32(1.05)
        add(sn + "gauntlet", "armour", gauntlet, mirror_box(around(H, N, pad=0.45), s), rigid(sn + "Hand"),
            voxel=0.0045, budget=5.0)

        # legs: hip joint, thigh with layered plates, knee, kneepad, greave, ankle, sabaton, sole
        def hipjoint(P, s=s):
            Q = mirror(P, s)
            return cut(sd_sphere(Q - C(*Uj), 0.32), np.abs(rep(Q[:, 2] - Uj[2], 0.055)) - 0.011, 0.011)
        add(sn + "hipjoint", "joint", hipjoint, mirror_box(around(Uj, pad=0.45), s),
            mix(**{"Hip": 0.5, sn + "UpLeg": 0.5}), budget=0.3, voxel=0.009, low_voxel=0.03)

        if s < 0:
            gp = ft.world((0.05, 0.42, 0.6))
            tg = claws(gp * M, ft.dir((0.3, 0, 0.5)) * M, ft.dir((0, 1, 0)) * M, length=0.24)
        else:
            tg = no_paint

        def thigh(P, s=s, tg=tg):
            L = ft(mirror(P, s))
            Lm = absx(L)
            form = thigh_form(L)
            ang = np.arctan2(L[:, 0], L[:, 1])                       # 0 at the front, + outwards
            reg = inter(slab(L[:, 2], 0.08, lt - 0.14), (np.abs(ang - 0.15) - 1.0) * 0.4,
                        plane(Lm, (0.35, 0, 0.94), V(0, 0, lt - 0.14)), plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.08)))
            front = plate(form, reg, t=0.06, k=0.022)
            front = raise_(front, inter(np.abs(ang - 0.15) * 0.4 - 0.016, slab(L[:, 2], 0.14, lt - 0.24)), 0.01)
            front = cut(front, np.abs(reg + 0.06) - 0.0055, 0.008)
            sreg = inter(slab(L[:, 2], 0.0, 0.9), (np.abs(ang - 1.8) - 0.55) * 0.4,
                         plane(L, (0, 0.35, 0.94), V(0, 0, 0.9)))
            side = plate(form, sreg, t=0.055, k=0.02)
            d = union(form, front, side)
            d = cut(d, inter(np.abs(L[:, 2] - 0.1) - 0.0065, np.abs(ang) - 2.4), 0.009)
            return d + 0.015 * tg(P)
        add(sn + "thigh", "armour", thigh, mirror_box(around(Uj, K, pad=0.6), s), rigid(sn + "UpLeg"), paint=tg,
            budget=1.1)

        def knee(P, s=s):
            Q = mirror(P, s)
            return cut(sd_sphere(Q - C(*K), 0.27), np.abs(rep(Q[:, 2] - K[2], 0.05)) - 0.01, 0.01)
        add(sn + "knee", "joint", knee, mirror_box(around(K, pad=0.4), s), mix(**{sn + "UpLeg": 0.4, sn + "Leg": 0.6}),
            budget=0.5, voxel=0.009, low_voxel=0.03)

        kicon = Decal(decals["chapter"], *CHAPTER_KNEE) if s > 0 else None

        def kneepad(P, s=s, kicon=kicon):
            L = fs(mirror(P, s))
            Lk = L - C(*kc)
            d = sd_superq(Lk, (0.32, 0.18, 0.4), 2.7)
            d = cmax(d, np.abs(Lk[:, 0]) * 0.22 + Lk[:, 1] * 0.975 - 0.17, 0.015)            # faceted ridge
            d = cmax(d, plane(Lk, (0, 0.5, 0.87), V(0, 0.1, 0.36)), 0.015)                    # chamfered bottom
            k2 = ((np.abs(Lk[:, 0]) / 0.32) ** 2.7 + (np.abs(Lk[:, 2]) / 0.4) ** 2.7) ** (1 / 2.7)
            d = raise_(d, inter(np.abs(k2 - 0.86) * 0.35 - 0.016, 0.05 - Lk[:, 1]), 0.011)      # rim
            if kicon is not None:
                d = d - 0.01 * kicon(P) * (Lk[:, 1] > 0.08)
            return np.minimum(d, nearest(L, knee_rivets) - 0.022)
        add(sn + "kneepad", "armour", kneepad, mirror_box(around(fs.world(kc), pad=0.5), s), rigid(sn + "Leg"),
            budget=1.6)

        def greave(P, s=s):
            L = fs(mirror(P, s))
            Lm = absx(L)
            form = shin_form(L)
            ang = np.arctan2(L[:, 0], L[:, 1])
            reg = inter(slab(L[:, 2], 0.32, ls - 0.18), (np.abs(ang) - 0.85) * 0.4,
                        plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.32)), plane(Lm, (0.3, 0, 0.95), V(0, 0, ls - 0.18)))
            front = plate(form, reg, t=0.06, k=0.022)
            front = raise_(front, inter(np.abs(ang) * 0.4 - 0.016, slab(L[:, 2], 0.4, ls - 0.28)), 0.011)   # keel
            front = cut(front, np.abs(reg + 0.06) - 0.0055, 0.008)
            side = plate(form, inter(slab(L[:, 2], 0.45, 1.18), (np.abs(ang - 1.55) - 0.33) * 0.4), t=0.05, k=0.018)
            d = union(form, front, side)
            back = np.pi - np.abs(ang)
            d = cut(d, inter(np.abs(rep(L[:, 2] - 0.55, 0.07)) - 0.02, slab(L[:, 2], 0.32, 0.84), back * 0.4 - 0.15),
                    0.026)                                                                    # calf vents
            return cut(d, np.abs(L[:, 2] - 0.2) - 0.0065, 0.009)
        add(sn + "greave", "armour", greave, mirror_box(around(K, Af, pad=0.6), s), rigid(sn + "Leg"), budget=1.1)

        def ankle(P, s=s):
            return sd_superq(mirror(P, s) - C(*Af), (0.33, 0.35, 0.19), 2.4)
        add(sn + "ankle", "armour", ankle, mirror_box(around(Af, pad=0.5), s), rigid(sn + "Foot"))

        heel, tip = fb.world((-0.38, 0, 0.18)), fb.world((0.86, 0, 0.13))
        bw = blend(sn + "Foot", sn + "ToeBase", heel * M, tip * M, 0.5)

        def boot(P, s=s):
            """An armoured sabaton: a wedge sloping down to a toe rounded in plan, layered toe plates
            with a ridge, a heel plate and hinge discs at the ankle."""
            L = fb(mirror(P, s))
            x, y, z = L[:, 0], L[:, 1], L[:, 2]
            d = sd_box(L - C(0.22, 0, 0.245), (0.58, 0.32, 0.15), 0.02)
            d = cmax(d, plane(L, (0.3, 0, 1), V(0.26, 0, 0.38)), 0.025)
            d = cmax(d, superellipse(np.maximum(x - 0.18, 0), y, 0.62, 0.33, 3.5), 0.02)
            d = cmax(d, plane(absx(L), (0, 0.7, 0.7), V(0, 0.32, 0.38), 0.04), 0.012)          # chamfered top sides
            for x0, x1 in ((0.26, 0.53), (0.49, 0.8)):                                         # layered toe plates
                d = raise_(d, inter(slab(x, x0, x1), np.abs(y) - 0.29, 0.14 - z), 0.02)
            d = raise_(d, inter(np.abs(y) - 0.02, 0.28 - x, 0.14 - z), 0.01)                   # ridge
            d = raise_(d, inter(-0.2 - x, slab(z, 0.12, 0.34), np.abs(y) - 0.26), 0.018)       # heel plate
            hinge = cmax(np.sqrt(x ** 2 + (z - 0.4) ** 2) - 0.11, np.abs(y) - 0.36, 0.015)
            hinge = cut(hinge, inter(np.sqrt(x ** 2 + (z - 0.4) ** 2) - 0.045, 0.34 - np.abs(y)), 0.01)
            return np.minimum(d, hinge)
        add(sn + "boot", "armour", boot, mirror_box(around(heel, tip, pad=0.5), s), bw, budget=1.2)

        def sole(P, s=s):
            L = fb(mirror(P, s))
            d = cmax(sd_box(L - C(0.25, 0, 0.05), (0.64, 0.34, 0.05), 0.01),
                     superellipse(np.maximum(L[:, 0] - 0.2, 0), L[:, 1], 0.66, 0.34, 3.5), 0.015)
            return cut(d, inter(np.abs(rep(L[:, 0], 0.1)) - 0.025, 0.025 - L[:, 2]), 0.018)
        add(sn + "sole", "joint", sole, mirror_box(around(heel, tip, pad=0.5), s), bw, budget=0.6)

    # ---- purity seal on the right pauldron
    seal_c = V(-0.9, -0.55, 5.98)
    for yy in np.linspace(-1.2, 0.0, 600):          # the right pauldron's front surface
        if sd_superq(pfr(np.array([[0.9, yy, 5.98]], F32)), PR, PN)[0] < 0:
            seal_c = V(-0.9, yy - 0.02, 5.98)
            break
    sw = mix(RightArm=0.8, RightShoulder=0.2)
    seal_decal = Decal(decals["aquila"], 0, seal_c[0] - 0.09, seal_c[0] + 0.09, 2, seal_c[2] - 0.045,
                       seal_c[2] + 0.045, 1, -1)

    def seal(P):
        L = P - C(*seal_c)
        rr = np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2)
        ang = np.arctan2(L[:, 2], L[:, 0])
        d = smax(rr - (0.105 + 0.011 * np.sin(ang * 9)), np.abs(L[:, 1]) - 0.026, 0.01)
        d = cut(d, inter(np.abs(rr - 0.08) - 0.0055, L[:, 1] + 0.01), 0.006)
        return d - 0.009 * seal_decal(P) * (L[:, 1] < 0)
    add("seal", "wax", seal, around(seal_c, pad=0.22), sw, voxel=0.004)

    def strips(P):
        d = None
        for k, dx in enumerate((-0.045, 0.05)):
            top = seal_c + V(dx, 0.005, -0.07)
            t = np.clip((top[2] - P[:, 2]) / 0.42, 0, 1)
            yc = top[1] - 0.045 * t - 0.035 * t * t + 0.005 * np.sin(P[:, 2] * 40 + k)
            xc = top[0] + dx * 0.6 * t
            b = inter(np.abs(P[:, 0] - xc) - 0.023, np.abs(P[:, 1] - yc) - 0.0055, slab(P[:, 2], top[2] - 0.42, top[2]))
            d = b if d is None else np.minimum(d, b)
        return d
    add("strips", "parchment", strips, around(seal_c, seal_c - V(0, 0, 0.55), pad=0.2), sw, voxel=0.004)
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
