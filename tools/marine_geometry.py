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
HI_VOXEL = float(os.environ.get("GOYS40K_MARINE_VOXEL", "0.0078"))        # sculpt grid (units)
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
                 sym=False, low_voxel=None, stance_side=None):
        self.name, self.material, self.sdf, self.weight = name, material, sdf, weight
        self.low_voxel, self.stance_side = low_voxel, stance_side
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

HELMET_SCALE, HELMET_PIVOT = 1.25, V(0, 0.02, 6.6)
STRIPE_RED, STRIPE_WHITE = 0.1 * HELMET_SCALE, 0.145 * HELMET_SCALE   # the helmet's crest stripe (half widths)
AQUILA = (0, -0.86, 0.86, 2, 5.37, 6.15, 1, -1)                 # the winged skull on the breastplate

# The arms hang well below the bind pose's in the base game's stances (holding the rifle), so
# the pauldrons are designed with the upper arm lowered by STANCE degrees about the shoulder
# joint (the "stance" space) and turned back into the bind pose; they follow the arm.
STANCE = 40.0
_A = B("LeftArm")


def _ry(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


STANCE_R = _ry(STANCE)                     # bind -> stance (left side) about the shoulder joint


def to_stance(P, s=1):
    """Points of the bind pose in the stance space of the left (s = 1) or right (s = -1) arm,
    mirrored onto the left."""
    Q = mirror(P, s)
    return ((Q - _A.astype(F32)) @ STANCE_R.T.astype(F32) + _A.astype(F32)).astype(F32)


PAULDRON_C = V(0.97, 0.12, 5.76)                               # pauldron centre (stance space, left)
PAULDRON_F = frame(PAULDRON_C, (0.15, 0, 1), (1, 0, 0))        # its frame (local +y: back)
PAULDRON_R, PAULDRON_N = (0.6, 0.7, 0.76), 2.3
PAULDRON_FRONT = (unit((-0.92, -0.26, 0.3)), 0.37)             # its inner front edge: normal and offset
PAULDRON_BOTTOM = (unit((0, 0.35, -1)), 0.5)                   # its lower edge, rising towards the back
_pc = PAULDRON_F.world((0.64, 0.02, -0.1))                      # centre of its outer face (stance space)
CHAPTER_PAULDRON = (1, _pc[1] + 0.32, _pc[1] - 0.32, 2, _pc[2] - 0.32, _pc[2] + 0.32, 0, 1)
ARROW_PAULDRON = (1, _pc[1] - 0.21, _pc[1] + 0.21, 2, _pc[2] - 0.19, _pc[2] + 0.23, 0, -1)


def pauldron_dome(L):
    """The pauldron's outer surface (local coordinates): a dome over the shoulder whose sides drop
    straight down and flare a little."""
    f = 1 + 0.1 * np.clip(-L[:, 2] / 0.8, 0, 1)
    q = np.stack([L[:, 0] / f, L[:, 1] / f, np.maximum(L[:, 2], 0)], 1)
    return sd_superq(q, PAULDRON_R, PAULDRON_N) * f


def pauldron_edges(L):
    """Distances inside the front edge and the lower edge."""
    (nf, of), (nb, ob) = PAULDRON_FRONT, PAULDRON_BOTTOM
    return of - L @ nf.astype(F32), ob - L @ nb.astype(F32)


_K, _Af = B("LeftLeg"), B("LeftFoot")
KNEE_FRAME = frame(_K, _Af - _K, (1, 0, 0))
KNEE_C = V(0.0, 0.38, 0.02)                                    # kneepad centre in the shin frame
_kw = KNEE_FRAME.world(KNEE_C)
CHAPTER_KNEE = (0, _kw[0] - 0.28, _kw[0] + 0.28, 2, _kw[2] - 0.25, _kw[2] + 0.33, 1, -1)


# --------------------------------------------------------------------------------------------
# the Space Marine: Mk X Tacticus power armour, Ultramarines (after Space Marine 2)
# --------------------------------------------------------------------------------------------

def side_name(s):
    return "Left" if s > 0 else "Right"


def _pauldron_rivets():
    """Rivets down the pauldron's front band (local coordinates of PAULDRON_F)."""
    th, ph = np.meshgrid(np.linspace(-np.pi, np.pi, 720), np.linspace(-1.5, 1.5, 360))
    dirs = np.stack([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)], -1).reshape(-1, 3)
    lo, hi = np.zeros(len(dirs)), np.full(len(dirs), 2.0)
    for _ in range(30):                                    # bisection to the dome's surface
        mid = (lo + hi) / 2
        inside = pauldron_dome((dirs * mid[:, None]).astype(F32)) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    P = dirs * lo[:, None]
    ef, eb = pauldron_edges(P.astype(F32))
    cand = P[((np.abs(ef - 0.06) < 0.006) & (eb > 0.15)) | ((np.abs(eb - 0.1) < 0.006) & (ef > 0.3))]
    picked = []
    for p in cand[np.argsort(-cand[:, 2])]:
        if all(np.linalg.norm(p - q) > 0.13 for q in picked):
            picked.append(p)
    return [C(*(p + unit(p) * 0.032)) for p in picked]


def marine(decals):
    """All parts of the marine.  decals: alpha arrays 'aquila', 'skull', 'chapter', 'arrow'.

    After Space Marine 2: a massive figure - huge shield-like pauldrons with a braided gold trim
    down their front and along their lower edge, a helmet sunk in a high collar, a barrel chest
    with a gold winged skull, massive vambraces and fists, a thick stitched belt with a long cloth
    tabard and a reliquary on a chain.  Anatomical forms carry plates with a real thickness and
    chamfered edges."""
    parts = []

    def add(name, mat, sdf, box, weight, **kw):
        parts.append(Part(name, mat, sdf, box, weight, **kw))

    aquila = Decal(decals["aquila"], *AQUILA)
    head, spine, hip = rigid("head"), rigid("back_mid"), rigid("Hip")
    Hs, Hp = F32(HELMET_SCALE), HELMET_PIVOT.astype(F32)

    def helmet_space(P):
        return (P - Hp) / Hs + Hp

    # ---- helmet: Mk X Tacticus - a round dome with the crest stripe and a small skull, a separate
    # shield-shaped faceplate (a V brow over two angled eye slits, a ridge down to a pointed chin,
    # three slanted vents a side), ribbed rebreather cylinders at the jaw, vox discs at the temples ------
    face_f = euler(V(0, -0.29, 6.56), rx=-8)            # faceplate frame: +y into the helmet, z up
    forehead_skull = Decal(decals["skull"], 0, -0.05, 0.05, 2, 6.77, 6.87, 1, -1)
    tan22 = math.tan(math.radians(22))

    def face_outline(L):
        """The faceplate's outline in its plane (negative inside); |x| folds the V notch of the brow."""
        p = np.stack([np.abs(L[:, 0]), L[:, 2]], 1)
        d = None
        for (x0, z0), (x1, z1) in (((0, 0.115), (0.25, 0.205)), ((0.25, 0.205), (0.235, -0.03)),
                                   ((0.235, -0.03), (0, -0.175))):
            n = unit((-(z1 - z0), x1 - x0))                   # outward normal (clockwise polygon)
            e = (p - np.array([x0, z0], F32)) @ n.astype(F32)
            d = e if d is None else np.maximum(d, e)
        return d

    def face_front(L):
        ax = np.abs(L[:, 0])
        return -0.11 + tan22 * ax + 1.1 * ax * ax + 0.25 * np.maximum(-L[:, 2] - 0.05, 0) ** 2   # ridge, wrapping round

    vents = []
    for k in range(3):
        vents.append((np.array([0.115, -0.035 - 0.048 * k], F32), unit((0.8, 0.6)).astype(F32)))

    def helmet(P):
        Q = absx(helmet_space(P))
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        d = sd_superq(Q - C(0, 0.07, 6.72), (0.29, 0.34, 0.33), 2.2)                        # dome
        d = smin(d, sd_box(Q - C(0, -0.08, 6.49), (0.23, 0.2, 0.12), 0.08), 0.06)            # jaw
        d = cmin(d, cmax(sd_superq(Q - C(0, 0.2, 6.5), (0.29, 0.22, 0.12), 2.4),
                         plane(Q, (0, -0.8, 0.6), V(0, 0.15, 6.5)), 0.015), 0.03)            # rear neck guard
        vx = Q - C(0.285, 0.06, 6.63)                                                         # vox discs
        ring = np.sqrt(vx[:, 1] ** 2 + vx[:, 2] ** 2)
        d = cmin(d, cmax(ring - 0.1, np.abs(vx[:, 0]) - 0.04, 0.015), 0.012)
        d = cut(d, inter(np.abs(ring - 0.07) - 0.007, 0.02 - vx[:, 0]), 0.008)
        d = np.minimum(d, cmax(ring - 0.03, np.abs(vx[:, 0] - 0.03) - 0.03, 0.01))           # bolt
        L = face_f(Q)
        outline = face_outline(L)
        plate_ = cmax(outline, inter(L[:, 1] - 0.02, face_front(L) - L[:, 1]), 0.014)
        plate_ = cut(plate_, np.abs(outline + 0.022) - 0.0045, 0.006)                        # edge line
        plate_ = raise_(plate_, inter(np.abs(L[:, 0]) - 0.014, slab(L[:, 2], -0.16, 0.1), -0.06 - L[:, 1]), 0.008)
        top = 0.115 + 0.36 * np.abs(L[:, 0])
        eye = inter(slab(L[:, 2] - top, -0.07, -0.026), slab(np.abs(L[:, 0]), 0.034, 0.205))
        plate_ = raise_(plate_, inter(np.abs(eye + 0.006) - 0.007, -0.06 - L[:, 1]), 0.007)  # lens frames
        plate_ = cut(plate_, eye, 0.04)                                                        # eye slits
        for c, u in vents:
            q = np.stack([np.abs(L[:, 0]), L[:, 2]], 1) - c
            nrm = np.array([-u[1], u[0]], F32)
            plate_ = cut(plate_, inter(np.abs(q @ nrm) - 0.011, np.abs(q @ u) - 0.062), 0.03)   # vents
        d = np.minimum(d, plate_)
        d = raise_(d, inter(x - 0.148, 6.79 - z, y - 0.42), 0.008)                         # crest band
        d = cut(d, inter(np.abs(x - 0.155) - 0.004, 6.79 - z, y - 0.42), 0.006)
        ear = sd_box2(Q[:, 1] - 0.06, Q[:, 2] - 6.61, (0.14, 0.15), 0.06)
        d = raise_(d, inter(ear, 0.2 - x), 0.012)                                            # ear plates
        d = cut(d, inter(np.abs(ear + 0.025) - 0.004, 0.2 - x), 0.006)
        d = cut(d, inter(np.abs(rep(z - 6.55, 0.034)) - 0.0075, x - 0.12, 0.3 - y, slab(z, 6.49, 6.63)), 0.012)
        return d * Hs
    add("helmet", "armour", helmet, ((-0.5, -0.7, 6.1), (0.5, 0.6, 7.25)), head, voxel=0.004, budget=3.8,
        sym=True)

    def lenses(P):
        L = face_f(absx(helmet_space(P)))
        top = 0.115 + 0.36 * np.abs(L[:, 0])
        d = inter(slab(L[:, 2] - top, -0.074, -0.022), slab(np.abs(L[:, 0]), 0.03, 0.21),
                  slab(L[:, 1] - face_front(L), 0.03, 0.05))
        return d * Hs
    add("lenses", "lens", lenses, ((-0.35, -0.6, 6.5), (0.35, -0.2, 6.9)), head, voxel=0.004, budget=1.5, sym=True)

    def helmet_skull(P):
        Q = helmet_space(P)
        d = sd_superq(Q - C(0, -0.262, 6.82), (0.045, 0.03, 0.05), 2.2)
        return (d - 0.012 * forehead_skull(Q) * (Q[:, 1] < -0.27)) * Hs
    add("helmet_skull", "metal", helmet_skull, ((-0.15, -0.45, 6.65), (0.15, -0.1, 7.05)), head, voxel=0.003,
        budget=2.0)
    reb_f = frame(V(0.25, -0.1, 6.45), (1, -0.55, -0.35), (0, 0, 1))
    reb_hose = []
    for t0, t1 in zip(np.linspace(0, 1, 7)[:-1], np.linspace(0, 1, 7)[1:]):
        a, b, c = V(0.2, -0.04, 6.47), V(0.26, 0.08, 6.4), V(0.2, 0.18, 6.32)
        reb_hose.append(tuple((1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c for t in (t0, t1)))

    def rebreathers(P):
        L = reb_f(absx(helmet_space(P)))
        d = sd_tube(L, -0.08, 0.07, 0.085, round_=0.015)
        d = cut(d, inter(np.abs(rep(L[:, 2], 0.022)) - 0.0055, L[:, 2] - 0.05), 0.012)       # coil ribs
        d = cut(d, inter(np.sqrt(L[:, 0] ** 2 + L[:, 1] ** 2) - 0.045, -L[:, 2] + 0.05), 0.015)   # open end
        Q = absx(helmet_space(P))
        hose = union(*(sd_capsule(Q, p0, p1, 0.032) for p0, p1 in reb_hose))
        hose = cut(hose, np.abs(rep(Q[:, 1] * 0.9 + Q[:, 2] * 0.3, 0.022)) - 0.005, 0.007)
        return np.minimum(d, hose) * Hs
    add("rebreathers", "metal", rebreathers, ((-0.55, -0.45, 6.15), (0.55, 0.2, 6.65)), head, voxel=0.0035,
        budget=2.0, sym=True)

    def neck(P):
        d = sd_tube(P - C(0, 0.05, 0), 5.9, 6.45, 0.3, 1.0, 1.05, 0.04)
        return cut(d, np.abs(rep(P[:, 2], 0.055)) - 0.011, 0.012)
    add("neck", "joint", neck, ((-0.42, -0.4, 5.8), (0.42, 0.45, 6.55)),
        blend("back_mid", "head", V(0, 0, 6.0), V(0, 0, 6.45)), sym=True, budget=0.15, voxel=0.009, low_voxel=0.03)

    collar_rivets = []
    for k in range(22):
        a = math.pi * (0.06 + 0.88 * k / 21)              # round the back and the sides, not the front
        collar_rivets.append(C(0.575 * math.cos(a - math.pi / 2), 0.08 - 0.525 * math.sin(a - math.pi / 2), 0))

    def collar(P):
        """A massive two-stepped collar ring with rivets: the helmet sits sunk in it; low at the front,
        rising at the sides and the back."""
        Q = absx(P)
        y, z = Q[:, 1], Q[:, 2]
        rise = smooth(-0.45, 0.35, y) - 0.07 * bump(Q[:, 0], 0, 0.16) * (y < 0)
        L = Q - C(0, 0.08, 0)
        outer = superellipse(L[:, 0], L[:, 1], 0.64, 0.57, 2.4)
        inner = superellipse(L[:, 0], L[:, 1], 0.4, 0.4, 2.2)
        mid = superellipse(L[:, 0], L[:, 1], 0.51, 0.48, 2.3)
        top_low, top_high = 6.27 + 0.18 * rise, 6.37 + 0.24 * rise
        low = cmax(np.maximum(outer, -mid), inter(z - top_low, 5.95 - z), 0.035)
        high = cmax(np.maximum(mid + 0.012, -inner), inter(z - top_high, 5.95 - z), 0.03)
        d = np.minimum(low, high)
        d = cut(d, inter(np.abs(mid + 0.06) - 0.006, z - 6.1), 0.008)
        rz = top_low - 0.004
        riv = nearest(np.stack([Q[:, 0], Q[:, 1], (Q[:, 2] - rz) * 1.0], 1),
                      [c + C(0, 0, 0) for c in collar_rivets])
        return np.minimum(d, riv - 0.02)
    add("collar", "armour", collar, ((-0.8, -0.65, 5.85), (0.8, 0.8, 6.75)), spine, sym=True, budget=1.3)

    # ---- torso: a barrel chest under a breastplate with the winged skull --------------------------------
    def chest_form(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.06, 5.55), (0.83, 0.6, 0.6), 2.6)                        # rib cage
        d = smin(d, sd_superq(Q - C(0.34, -0.36, 5.7), (0.4, 0.25, 0.3), 2.3), 0.08)      # pectorals
        d = smin(d, sd_superq(Q - C(0, -0.42, 5.64), (0.2, 0.22, 0.36), 2.2), 0.08)       # sternum
        d = smin(d, sd_superq(Q - C(0, 0.32, 5.82), (0.78, 0.46, 0.4), 2.2), 0.1)        # upper back
        d = smin(d, sd_superq(Q - C(0.56, 0.12, 5.35), (0.27, 0.4, 0.42), 2.2), 0.12)    # lats
        return smin(d, sd_superq(Q - C(0, 0.06, 4.98), (0.62, 0.45, 0.34), 2.4), 0.12)   # waist
    add("chest", "armour", chest_form, ((-1.1, -0.85, 4.55), (1.1, 0.95, 6.35)), spine, sym=True, budget=0.45,
        voxel=0.008)

    def breast_region(Q):
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        u = x / 0.8
        return inter(x - 0.8, 5.06 + 0.32 * u * u - z, z - 6.16 + 0.12 * u * u, y + 0.04)

    g1 = claws(V(0.46, -0.7, 5.78), (1, 0, -0.6), (0.25, -1, 0.1))
    g2 = claws(V(-0.56, -0.62, 5.36), (0.4, 0, 1), (-0.35, -1, 0), n=2, length=0.16)

    def breast_paint(P):
        return np.maximum(g1(P), g2(P))

    def breastplate(P):
        Q = absx(P)
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        reg = breast_region(Q)
        d = plate(chest_form(P), reg, t=0.08, k=0.03)
        d = cut(d, np.abs(reg + 0.08) - 0.0065, 0.011)                                       # inset panel line
        d = raise_(d, inter(x - 0.028, slab(z, 5.1, 5.36), y + 0.3), 0.014)                  # keel
        d = raise_(d, cmax(inter(slab(x, 0.36, 0.7), slab(z, 5.1, 5.38)), y + 0.3, 0.0), 0.014)   # vent plates
        d = cut(d, inter(np.abs(rep(x - 0.5, 0.07)) - 0.016, slab(x, 0.41, 0.64), slab(z, 5.15, 5.33), y + 0.3),
                0.03)                                                                         # chest vents
        d = d - 0.036 * aquila(P) * (y < -0.3)
        return d + 0.016 * breast_paint(P)
    add("breastplate", "armour", breastplate, ((-1.0, -0.95, 4.9), (1.0, 0.3, 6.35)), spine, voxel=0.0045,
        budget=1.8, paint=breast_paint, sym=True)

    skull_y = -0.75
    for yy in np.linspace(-1.1, -0.3, 400):
        if breastplate(np.array([[0.0, yy, 5.58]], F32))[0] < 0:
            skull_y = yy - 0.04
            break
    skull_chest = Decal(decals["skull"], 0, -0.13, 0.13, 2, 5.45, 5.73, 1, -1)

    def chest_skull(P):
        d = sd_superq(P - C(0, skull_y, 5.59), (0.12, 0.075, 0.14), 2.3)
        return d - 0.026 * skull_chest(P) * (P[:, 1] < skull_y)
    add("chest_skull", "trim", chest_skull, ((-0.2, skull_y - 0.15, 5.35), (0.2, skull_y + 0.15, 5.85)), spine,
        voxel=0.004, budget=2.5, sym=True)

    abd_w = blend("Hip", "back_mid", V(0, 0, 4.3), V(0, 0, 4.95), 0.9)

    def abdomen(P):
        L = P - C(0, 0.06, 0)
        d = sd_tube(L, 4.2, 4.98, 0.58, 1.0, 0.78, 0.04)
        d = cut(d, np.abs(rep(P[:, 2] - 4.2, 0.055)) - 0.012, 0.012)
        return cut(d, np.abs(rep(np.arctan2(L[:, 1], L[:, 0]) * 0.6, 0.05)) - 0.0065, 0.01)
    add("abdomen", "joint", abdomen, ((-0.75, -0.6, 4.1), (0.75, 0.65, 5.1)), abd_w, sym=True, budget=0.5,
        voxel=0.008, low_voxel=0.03)

    def lames(P):
        Q = absx(P)
        L = Q - C(0, 0.06, 0)
        ang = np.arctan2(L[:, 0], -L[:, 1])
        rad = sd_radial(L, 0.58, 1.0, 0.78)
        d = None
        for z0, z1, off in ((4.84, 5.1, 0.085), (4.62, 4.88, 0.075), (4.42, 4.66, 0.065)):
            b = plate(rad, inter(slab(Q[:, 2], z0, z1), (np.abs(ang) - 1.15) * 0.5), t=0.05, gap=off - 0.05, k=0.02)
            d = b if d is None else np.minimum(d, b)
        return raise_(d, inter(Q[:, 0] - 0.018, slab(Q[:, 2], 4.44, 5.08), 0.5 - np.abs(Q[:, 1])), 0.009)
    add("lames", "armour", lames, ((-0.85, -0.7, 4.3), (0.85, 0.45, 5.2)), abd_w, sym=True, budget=1.2)

    def flanks(P):
        L = P - C(0, 0.06, 0)
        rad = sd_radial(L, 0.63, 1.0, 0.8)
        d = plate(rad, inter(slab(P[:, 2], 4.32, 4.9), np.abs(L[:, 1]) - 0.3), t=0.05, gap=-0.01, k=0.02)
        d = cut(d, np.abs(P[:, 2] - 4.6) - 0.006, 0.008)
        ports = nearest(absx(P), [C(0.66, -0.12, 4.75), C(0.66, 0.16, 4.75)])                # round side ports
        return cut(raise_(d, ports - 0.06, 0.012), ports - 0.035, 0.012)
    add("flanks", "armour", flanks, ((-0.85, -0.5, 4.2), (0.85, 0.55, 5.0)), abd_w, sym=True)

    cable_segs = []
    for dz in (0.0, 0.13):
        a, b, c = V(0.5, 0.8, 4.98 - dz), V(0.74, 0.5, 4.8 - dz), V(0.66, 0.2, 4.6 - dz * 0.6)
        pts = [(1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c for t in np.linspace(0, 1, 9)]
        cable_segs += list(zip(pts[:-1], pts[1:]))

    def cables(P):
        Q = absx(P)
        d = union(*(sd_capsule(Q, p0, p1, 0.048) for p0, p1 in cable_segs))
        return cut(d, np.abs(rep(Q[:, 2] * 0.8 + Q[:, 1] * 0.6, 0.045)) - 0.009, 0.01)
    add("cables", "joint", cables, ((-0.95, 0.0, 4.3), (0.95, 1.0, 5.15)), spine, sym=True, budget=0.8)

    # ---- belt with a buckle plate, pouches, grenades, a reliquary on a chain, codpiece, tassets, tabard ------
    def belt(P):
        d = cmax(sd_radial(P - C(0, 0.06, 0), 0.76, 1.0, 0.8), slab(P[:, 2], 4.02, 4.36), 0.02)
        d = cut(d, np.abs(np.abs(P[:, 2] - 4.19) - 0.13) - 0.0045, 0.005)                  # stitching
        return cut(d, inter(np.abs(rep(np.arctan2(P[:, 1] - 0.06, P[:, 0]) * 0.76, 0.03)) - 0.007,
                            np.abs(np.abs(P[:, 2] - 4.19) - 0.13) - 0.006), 0.008)
    add("belt", "leather", belt, ((-0.9, -0.7, 3.9), (0.9, 0.8, 4.5)), hip, sym=True, budget=0.7)

    def buckle(P):
        L = P - C(0, -0.6, 4.2)
        d = cmax(sd_box(L, (0.19, 0.055, 0.17), 0.01), plane(absx(L), (0.6, -0.8, 0), V(0.19, -0.055, 0), 0.025), 0.01)
        return cut(d, inter(np.abs(sd_box2(L[:, 0], L[:, 2], (0.19, 0.17), 0.02) + 0.03) - 0.0055, L[:, 1] + 0.02),
                   0.008)
    add("buckle", "armour", buckle, ((-0.3, -0.8, 3.95), (0.3, -0.45, 4.45)), hip, voxel=0.004, budget=1.2, sym=True)
    emblem_skull = Decal(decals["skull"], 0, -0.05, 0.05, 2, 4.15, 4.25, 1, -1)

    def emblem(P):
        """A gold sunburst with a skull on the buckle plate."""
        L = P - C(0, -0.66, 4.2)
        r = np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2)
        ang = np.arctan2(L[:, 2], L[:, 0])
        star = r - (0.06 + 0.055 * np.clip(np.cos(ang * 8), 0, 1) ** 6)
        d = cmax(star, np.abs(L[:, 1]) - 0.014, 0.006)
        d = np.minimum(d, sd_superq(L - C(0, -0.012, 0), (0.05, 0.025, 0.055), 2.2) - 0.012 * emblem_skull(P))
        return d
    add("emblem", "trim", emblem, ((-0.18, -0.75, 4.02), (0.18, -0.55, 4.38)), hip, voxel=0.003, budget=2.0)

    for s in (1, -1):
        def pouch(P, s=s):
            Q = mirror(P, s)
            d = sd_box(Q - C(0.42, 0.72, 4.12), (0.17, 0.085, 0.15), 0.025)
            d = cmin(d, sd_box(Q - C(0.42, 0.735, 4.24), (0.185, 0.1, 0.045), 0.015), 0.005)
            return cut(d, inter(np.abs(Q[:, 0] - 0.42) - 0.02, np.abs(Q[:, 2] - 4.18) - 0.02, 0.78 - Q[:, 1]), 0.01)
        add(f"pouch{s}", "leather", pouch, mirror_box(((0.15, 0.55, 3.85), (0.7, 0.95, 4.4)), s), hip)

        def grenades(P, s=s):
            Q = mirror(P, s)
            d = None
            for yy in (-0.16, 0.04):
                g = sd_tube(Q - C(0.83, yy, 0), 3.98, 4.32, 0.07, round_=0.025)
                g = cut(g, inter(np.abs(rep(Q[:, 2] - 4.15, 0.046)) - 0.008, np.abs(Q[:, 2] - 4.15) - 0.1), 0.008)
                d = g if d is None else np.minimum(d, g)
            return d
        add(f"grenades{s}", "metal", grenades, mirror_box(((0.65, -0.35, 3.9), (1.0, 0.25, 4.4)), s), hip)

    chain_pts = [V(0.3 + 0.03 * k, -0.62 - 0.004 * k, 4.04 - 0.075 * k) for k in range(4)]

    def chain(P):
        d = None
        for k, c in enumerate(chain_pts):
            L = P - C(*c)
            if k % 2:
                L = L[:, [1, 0, 2]]
            q = np.sqrt(np.maximum(np.abs(L[:, 2]) - 0.02, 0) ** 2 + L[:, 0] ** 2)
            link = np.sqrt((q - 0.026) ** 2 + L[:, 1] ** 2) - 0.011
            d = link if d is None else np.minimum(d, link)
        return d
    add("chain", "metal", chain, ((0.15, -0.8, 3.65), (0.5, -0.45, 4.15)), hip, voxel=0.003, budget=2.0)
    rel_c = V(0.42, -0.63, 3.66)

    def reliquary(P):
        L = P - C(*rel_c)
        d = cmax(sd_box(L, (0.085, 0.05, 0.15), 0.008), plane(absx(L), (0.7, -0.7, 0), V(0.085, -0.05, 0), 0.015), 0.006)
        d = np.maximum(d, -inter(sd_box2(L[:, 0], L[:, 2], (0.055, 0.11), 0.01), L[:, 1] + 0.035))   # window
        return np.minimum(d, sd_capsule(L, (0, -0.02, -0.09), (0, -0.02, 0.09), 0.018))             # the relic
    add("reliquary", "trim", reliquary, ((0.25, -0.8, 3.4), (0.6, -0.45, 3.92)), hip, voxel=0.0035, budget=2.0)

    hip_skull = Decal(decals["skull"], 0, -0.66, -0.44, 2, 4.09, 4.31, 1, -1)

    def hipskull(P):
        d = sd_superq(P - C(-0.55, -0.4, 4.2), (0.1, 0.055, 0.11), 2.3)
        return d - 0.018 * hip_skull(P) * (P[:, 1] < -0.41)
    add("hipskull", "trim", hipskull, ((-0.75, -0.6, 4.0), (-0.35, -0.2, 4.4)), hip, voxel=0.004)

    gf = euler(V(0, -0.45, 3.8))

    def pelvis(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.07, 3.9), (0.62, 0.48, 0.34), 2.3)
        L = gf(Q)
        g = sd_box(L, (0.22, 0.065, 0.22), 0.01)
        g = cmax(g, plane(L, (0.45, 0, -0.9), V(0, 0, -0.22)), 0.015)
        g = cmax(g, plane(L, (0.25, -0.97, 0), V(0, -0.065, 0)), 0.012)
        d = np.minimum(d, g)
        rear = cmax(sd_box(Q - C(0, 0.5, 3.9), (0.46, 0.075, 0.26), 0.01),
                    plane(Q, (0.6, 0.8, 0), V(0.46, 0.575, 3.9), 0.03), 0.015)
        return np.minimum(d, rear)
    add("pelvis", "armour", pelvis, ((-0.8, -0.65, 3.4), (0.8, 0.7, 4.3)), hip, sym=True)

    t_top, t_bot = 4.0, 2.45

    def tabard(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        t = np.clip((t_top - z) / (t_top - t_bot), 0, 1)
        xc = 0.05 + 0.06 * t * t
        yc = (-0.6 - 0.07 * t + 0.04 * t * t + 0.03 * np.sin((x - xc) * 22 + z * 2.2) * t ** 0.7 +
              0.01 * np.sin(x * 57 + 1.3) * t + 0.005 * np.sin(z * 17 + x * 9))
        half_w = 0.2 + 0.06 * t + 0.01 * np.sin(z * 8)
        d = np.maximum(slab(z, t_bot, t_top), np.abs(x - xc) - half_w)
        d = smax(d, np.abs(y - yc) - 0.012, 0.004)
        ragged = t_bot + 0.05 + 0.04 * np.sin(x * 31) + 0.02 * np.sin(x * 77)
        return np.maximum(d, -inter(np.abs(rep(x, 0.022)) - 0.006, z - ragged))               # frayed hem
    add("tabard", "cloth", tabard, ((-0.35, -0.95, 2.3), (0.5, -0.45, 4.2)), hip, voxel=0.004, budget=1.2)

    for s in (1, -1):
        def tasset(P, s=s):
            Q = mirror(P, s)
            L = Q - C(0, 0.06, 0)
            rad = sd_radial(L, lambda zz: 0.84 + 0.1 * np.clip((4.08 - zz) / 0.7, 0, 1), 1.0, 0.72)
            outline = sd_box2(L[:, 1] - 0.01, Q[:, 2] - 3.74, (0.36, 0.38), 0.08)
            d = plate(rad, inter(outline, 0.3 - L[:, 0]), t=0.055, gap=-0.01, k=0.02)
            d = raise_(d, inter(np.abs(Q[:, 2] - 3.98) - 0.03, rad - 0.08), 0.011)
            return cut(d, inter(np.abs(outline + 0.055) - 0.0055, -rad), 0.007)
        add(f"tasset{s}", "armour", tasset, mirror_box(((0.35, -0.5, 3.25), (1.1, 0.55, 4.2)), s),
            mix(**{"Hip": 0.5, side_name(s) + "UpLeg": 0.5}), budget=1.5)

    # ---- backpack: a big rounded box rising behind the helmet, a vent grille, two exhaust stacks ---------
    def backpack(P):
        L = absx(P) - C(0, 0.98, 5.74)
        x, y, z = L[:, 0], L[:, 1], L[:, 2]
        d = sd_box(L, (0.72, 0.34, 0.8), 0.02)
        d = cmax(d, plane(L, (0.7, 0.7, 0), V(0.72, 0.34, 0), 0.14), 0.015)
        d = cmax(d, superellipse(x, z - 0.0, 0.72, 0.8, 3.2) - 0.0, 0.03)                   # rounded outline
        d = cmax(d, plane(L, (0, 0.6, -0.8), V(0, 0.34, -0.8), 0.12), 0.015)
        d = cut(d, inter(np.abs(rep(z - 0.42, 0.06)) - 0.018, x - 0.34, np.abs(z - 0.42) - 0.2, 0.2 - y), 0.045)
        d = cut(d, inter(np.abs(rep(z + 0.36, 0.07)) - 0.02, slab(x, 0.36, 0.6), np.abs(z + 0.36) - 0.16, 0.2 - y),
                0.035)
        d = raise_(d, inter(x - 0.05, np.abs(z + 0.05) - 0.18, 0.2 - y), 0.02)
        d = cut(d, inter(np.abs(superellipse(x, z, 0.6, 0.68, 3.2)) - 0.0065, 0.2 - y), 0.01)
        return np.minimum(d, nearest(L, [C(0.5, 0.325, zz) for zz in (0.5, -0.55)]) - 0.026)
    add("backpack", "armour", backpack, ((-0.9, 0.5, 4.8), (0.9, 1.45, 6.65)), spine, sym=True, budget=1.1)

    ex_f = frame(V(0.38, 1.05, 6.38), (0, 0.3, 1), (1, 0, 0))

    def exhausts(P):
        L = ex_f(absx(P))
        d = sd_tube(L, -0.08, 0.42, lambda zz: 0.13 + 0.012 * np.clip(zz / 0.4, 0, 1), round_=0.012)
        d = np.maximum(d, -sd_tube(L, 0.28, 0.7, 0.1))
        return cut(d, inter(np.abs(rep(L[:, 2] - 0.04, 0.06)) - 0.012, L[:, 2] - 0.24, 0.0 - L[:, 2]), 0.012)
    add("exhausts", "metal", exhausts, ((-0.65, 0.75, 6.1), (0.65, 1.35, 6.95)), spine, sym=True)

    # ---- pauldrons, arms, legs (designed on the left, mirrored) ---------------------------------------
    A, F, H, N = (B("Left" + k) for k in ("Arm", "ForeArm", "Hand", "_Hand_node"))
    Uj, K, Af, T = (B("Left" + k) for k in ("UpLeg", "Leg", "Foot", "ToeBase"))
    pfr, PR, PN = PAULDRON_F, PAULDRON_R, PAULDRON_N
    rivets = _pauldron_rivets()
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
        d = sd_tube(L, -0.04, lt - 0.06, lambda zz: 0.46 - 0.09 * np.clip(zz / lt, 0, 1), 1.0, 0.94, 0.12)
        d = smin(d, sd_superq(L - C(0.05, 0.13, 0.62), (0.36, 0.3, 0.62), 2.0), 0.15)
        return smin(d, sd_superq(L - C(0.0, -0.13, 0.5), (0.34, 0.28, 0.55), 2.0), 0.15)

    def shin_form(L):
        r = lambda z: (0.39 + 0.05 * np.sin(np.pi * np.clip(z / 1.25, 0, 1)) - 0.05 * smooth(0.95, 1.4, z) +  # noqa
                       0.12 * smooth(1.38, 1.62, z))
        d = sd_tube(L, 0.06, ls - 0.02, r, 1.0, 1.06, 0.08)
        return smin(d, sd_superq(L - C(0.0, -0.2, 0.5), (0.33, 0.28, 0.48), 2.0), 0.2)

    def vambrace_form(L):
        t = np.clip(L[:, 2] / lf, 0, 1)
        rr = 0.32 + 0.035 * np.sin(np.pi * 0.85 * t) + 0.02 * t
        return cmax(superellipse(L[:, 0], L[:, 1], rr * 1.08, rr * 0.94, 3.2), slab(L[:, 2], 0.08, lf - 0.02), 0.045)

    kc = KNEE_C
    knee_rivets = [C(*(kc + V(0.3 * math.cos(a), 0.15, 0.36 * math.sin(a)))) for a in (0.6, 2.55, 3.75, 5.7)]

    for s in (1, -1):
        sn = side_name(s)
        M = np.array([s, 1, 1], float)        # left design -> this side (points and directions)
        pw = mix(**{sn + "Arm": 0.85, sn + "Shoulder": 0.15})

        # pauldron: a tall shield-like shell over the shoulder and the upper arm, open below and at the
        # front, a broad braided gold trim down its front edge and along its lower edge, rivets
        icon = Decal(decals["chapter"], *CHAPTER_PAULDRON) if s > 0 else Decal(decals["arrow"], *ARROW_PAULDRON)
        gl = pfr.world((0.45, -0.3, 0.3))
        pg_s = claws(gl, V(0, -1, 0.6) if s > 0 else V(0.3, -1, -0.3), gl - PAULDRON_C, length=0.2)

        def pg(P, s=s, pg_s=pg_s):
            return pg_s(to_stance(P, s))

        def pauldron(P, icon=icon, pg=pg, s=s):
            Ps = to_stance(P, s)
            L = pfr(Ps)
            ef, eb = pauldron_edges(L)
            d = plate(pauldron_dome(L), -np.minimum(ef, eb), t=0.06, gap=-0.06, k=0.02)
            m = np.minimum(ef, eb)
            d = raise_(d, inter(slab(m, 0.115, 0.165), -m), 0.009)                            # stepped border
            d = raise_(d, inter(np.abs(L[:, 1] + 0.02) - 0.012, 0.3 - L[:, 0], -m + 0.2), 0.006)    # crease
            d = cut(d, inter(np.abs(L[:, 2] - 0.44) - 0.0065, ef - 0.25), 0.009)
            d = d - 0.012 * icon(Ps) * (Ps[:, 0] > 1.4)
            return d + 0.015 * pg(P)
        add(sn + "pauldron", "armour", pauldron, mirror_box(around(A, PAULDRON_C, pad=1.4), s), pw, paint=pg,
            budget=1.2, stance_side=s)

        def trim(P, s=s):
            Ps = to_stance(P, s)
            L = pfr(Ps)
            ef, eb = pauldron_edges(L)
            band = inter(-ef, -eb, np.minimum(ef, eb) - 0.12)
            d = plate(pauldron_dome(L), band, t=0.055, gap=-0.02, k=0.012)
            along = np.arctan2(L[:, 1], L[:, 0]) * 0.8
            chevron = np.abs(rep(along + np.abs(eb - 0.06) * 1.3, 0.045)) - 0.01              # braided lower band
            d = cut(d, inter(chevron, eb - ef, eb - 0.08), 0.011)
            d = cut(d, np.abs(np.minimum(ef, eb) - 0.106) - 0.0045, 0.006)                   # inner border
            return np.minimum(d, nearest(L, rivets) - 0.022)
        add(sn + "pauldron_trim", "trim", trim, mirror_box(around(A, PAULDRON_C, pad=1.4), s), pw, voxel=0.0045,
            budget=1.4, stance_side=s)

        # upper arm: ribbed undersuit, two overlapping chamfered bands, elbow joint and cop
        def upperarm(P, s=s):
            L = fa(mirror(P, s))
            d = sd_tube(L, -0.15, la, lambda zz: 0.26 - 0.03 * zz / la, round_=0.05)
            return cut(d, np.abs(rep(L[:, 2], 0.065)) - 0.012, 0.012)
        add(sn + "upperarm", "joint", upperarm, mirror_box(around(A, F, pad=0.45), s), rigid(sn + "Arm"), budget=0.6,
            low_voxel=0.03)

        def rerebrace(P, s=s):
            L = fa(mirror(P, s))
            d = None
            for z0, z1, r0 in ((0.32, 0.64, 0.31), (0.58, 0.93, 0.325)):
                form = sd_radial(L, lambda zz, z0=z0, z1=z1, r0=r0: r0 + 0.02 * np.clip((zz - z0) / (z1 - z0), 0, 1))
                b = plate(form, slab(L[:, 2], z0, z1), t=0.04, gap=-0.04, k=0.015)
                d = b if d is None else np.minimum(d, b)
            return d
        add(sn + "rerebrace", "armour", rerebrace, mirror_box(around(A, F, pad=0.5), s), rigid(sn + "Arm"))

        def elbow(P, s=s):
            L = fa(mirror(P, s)) - C(0, 0, la)
            return cut(sd_sphere(L, 0.28), np.abs(rep(L[:, 2], 0.055)) - 0.011, 0.011)
        add(sn + "elbow", "joint", elbow, mirror_box(around(F, pad=0.4), s),
            mix(**{sn + "Arm": 0.5, sn + "ForeArm": 0.5}), budget=0.6, voxel=0.009, low_voxel=0.03)

        cop_f = frame(fa.world((0.03, -0.18, la)), F - A, (0, 0, 1))

        def elbowcop(P, s=s, cop_f=cop_f):
            L = cop_f(mirror(P, s))
            d = sd_superq(L, (0.21, 0.15, 0.21), 2.4)
            d = cmax(d, plane(L, (0.0, -0.98, 0.2), V(0, -0.15, 0)), 0.015)
            return cmax(d, plane(absx(L), (0.5, -0.86, 0), V(0, -0.15, 0)), 0.012)
        add(sn + "elbowcop", "armour", elbowcop, mirror_box(around(cop_f.o, pad=0.35), s), rigid(sn + "ForeArm"),
            budget=2.0)

        if s < 0:
            gp = ff.world((0.0, 0.34, 0.45))
            vg = claws(gp * M, ff.dir((0.3, 0, 0.6)) * M, ff.dir((0, 1, 0)) * M, length=0.2)
        else:
            gp = ff.world((0.2, 0.28, 0.6))
            vg = claws(gp * M, ff.dir((0.5, 0.2, 0.5)) * M, ff.dir((0.4, 1, 0)) * M, n=2, length=0.16)

        def vambrace(P, s=s, vg=vg):
            L = ff(mirror(P, s))
            form = vambrace_form(L)
            d = np.maximum(form, -inter(superellipse(L[:, 0], L[:, 1], 0.25, 0.22, 3.0), L[:, 2] - lf + 0.06))
            top = plate(form, inter(slab(L[:, 2], 0.2, lf - 0.14), np.abs(L[:, 1]) - 0.2, -L[:, 0]), t=0.035,
                        gap=-0.005, k=0.014)
            d = np.minimum(d, top)
            for zc in (0.17, lf - 0.11):
                d = cut(d, np.abs(L[:, 2] - zc) - 0.007, 0.01)
            d = cut(d, inter(np.abs(rep(L[:, 2] - 0.45, 0.07)) - 0.016, slab(L[:, 2], 0.33, 0.57), 0.1 - L[:, 1],
                             np.abs(L[:, 0]) - 0.12), 0.02)                                  # vents on the inner side
            return d + 0.016 * vg(P)
        add(sn + "vambrace", "armour", vambrace, mirror_box(around(F, H, pad=0.55), s),
            blend(sn + "ForeArm", sn + "ForeArmRoll", F * M, H * M, 0.8), paint=vg, budget=1.5)

        def cuff(P, s=s):
            L = ff(mirror(P, s)) - C(0, 0, lf - 0.02)
            return cut(sd_torus(L, 0.25, 0.06), np.abs(rep(np.arctan2(L[:, 1], L[:, 0]) * 0.25, 0.04)) - 0.008, 0.01)
        add(sn + "cuff", "joint", cuff, mirror_box(around(H, pad=0.45), s), rigid(sn + "Hand"), budget=0.6,
            low_voxel=0.025)

        if s > 0:   # wrist auspex with a red light
            dev_f = frame(ff.world((0.08, 0.33, 0.62)), H - F, (0, 0, 1))
            add("wristbox", "joint", lambda P: sd_box(dev_f(P), (0.06, 0.05, 0.12), 0.012),
                around(dev_f.o, pad=0.25), rigid("LeftForeArm"), voxel=0.004)
            add("wristlight", "lens", lambda P: sd_superq(dev_f(P) - C(0, 0.05, 0.03), (0.035, 0.015, 0.035), 2.0),
                around(dev_f.o, pad=0.2), rigid("LeftForeArm"), voxel=0.004)

        def gauntlet(P, s=s):
            L = fh(mirror(P, s)) / F32(1.25)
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
            return d * F32(1.25)
        add(sn + "gauntlet", "armour", gauntlet, mirror_box(around(H, N, pad=0.5), s), rigid(sn + "Hand"),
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
            ang = np.arctan2(L[:, 0], L[:, 1])
            reg = inter(slab(L[:, 2], 0.08, lt - 0.16), (np.abs(ang - 0.15) - 1.0) * 0.45,
                        plane(Lm, (0.35, 0, 0.94), V(0, 0, lt - 0.16)), plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.08)))
            front = plate(form, reg, t=0.07, k=0.025)
            front = raise_(front, inter(np.abs(ang - 0.15) * 0.45 - 0.018, slab(L[:, 2], 0.14, lt - 0.26)), 0.012)
            front = cut(front, np.abs(reg + 0.07) - 0.006, 0.009)
            front = cut(front, inter(np.abs(rep(L[:, 2] - 0.3, 0.075)) - 0.018, slab(L[:, 2], 0.2, 0.42),
                                     slab(ang, 0.55, 1.0)), 0.03)                          # vents
            sreg = inter(slab(L[:, 2], 0.0, 0.92), (np.abs(ang - 1.8) - 0.55) * 0.45,
                         plane(L, (0, 0.35, 0.94), V(0, 0, 0.92)))
            side = plate(form, sreg, t=0.06, k=0.022)
            d = union(form, front, side)
            d = cut(d, inter(np.abs(L[:, 2] - 0.1) - 0.007, np.abs(ang) - 2.4), 0.01)
            return d + 0.016 * tg(P)
        add(sn + "thigh", "armour", thigh, mirror_box(around(Uj, K, pad=0.7), s), rigid(sn + "UpLeg"), paint=tg,
            budget=1.2)

        def knee(P, s=s):
            Q = mirror(P, s)
            return cut(sd_sphere(Q - C(*K), 0.33), np.abs(rep(Q[:, 2] - K[2], 0.06)) - 0.012, 0.012)
        add(sn + "knee", "joint", knee, mirror_box(around(K, pad=0.45), s), mix(**{sn + "UpLeg": 0.4, sn + "Leg": 0.6}),
            budget=0.5, voxel=0.009, low_voxel=0.03)

        kicon = Decal(decals["chapter"], *CHAPTER_KNEE) if s > 0 else None

        def kneepad(P, s=s, kicon=kicon):
            L = fs(mirror(P, s))
            Lk = L - C(*kc)
            d = sd_superq(Lk, (0.4, 0.22, 0.48), 2.7)
            d = cmax(d, np.abs(Lk[:, 0]) * 0.22 + Lk[:, 1] * 0.975 - 0.21, 0.015)
            d = cmax(d, plane(Lk, (0, 0.5, 0.87), V(0, 0.12, 0.44)), 0.015)
            k2 = ((np.abs(Lk[:, 0]) / 0.4) ** 2.7 + (np.abs(Lk[:, 2]) / 0.48) ** 2.7) ** (1 / 2.7)
            d = raise_(d, inter(np.abs(k2 - 0.86) * 0.42 - 0.02, 0.05 - Lk[:, 1]), 0.013)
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
            reg = inter(slab(L[:, 2], 0.34, ls - 0.2), (np.abs(ang) - 0.85) * 0.45,
                        plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.34)), plane(Lm, (0.3, 0, 0.95), V(0, 0, ls - 0.2)))
            front = plate(form, reg, t=0.07, k=0.025)
            front = raise_(front, inter(np.abs(ang) * 0.45 - 0.018, slab(L[:, 2], 0.42, ls - 0.3)), 0.012)
            front = cut(front, np.abs(reg + 0.07) - 0.006, 0.009)
            side = plate(form, inter(slab(L[:, 2], 0.45, 1.2), (np.abs(ang - 1.55) - 0.35) * 0.45), t=0.06, k=0.02)
            d = union(form, front, side)
            back = np.pi - np.abs(ang)
            d = cut(d, inter(np.abs(rep(L[:, 2] - 0.55, 0.075)) - 0.022, slab(L[:, 2], 0.3, 0.85), back * 0.45 - 0.18),
                    0.028)
            return cut(d, np.abs(L[:, 2] - 0.2) - 0.007, 0.01)
        add(sn + "greave", "armour", greave, mirror_box(around(K, Af, pad=0.75), s), rigid(sn + "Leg"), budget=1.2)

        def ankle(P, s=s):
            return sd_superq(mirror(P, s) - C(*Af), (0.4, 0.42, 0.22), 2.4)
        add(sn + "ankle", "armour", ankle, mirror_box(around(Af, pad=0.6), s), rigid(sn + "Foot"))

        heel, tip = fb.world((-0.45, 0, 0.2)), fb.world((1.0, 0, 0.15))
        bw = blend(sn + "Foot", sn + "ToeBase", heel * M, tip * M, 0.5)

        def boot(P, s=s):
            L = fb(mirror(P, s))
            x, y, z = L[:, 0], L[:, 1], L[:, 2]
            d = sd_box(L - C(0.25, 0, 0.27), (0.68, 0.38, 0.17), 0.02)
            d = cmax(d, plane(L, (0.3, 0, 1), V(0.3, 0, 0.42)), 0.025)
            d = cmax(d, superellipse(np.maximum(x - 0.2, 0), y, 0.74, 0.39, 3.5), 0.02)
            d = cmax(d, plane(absx(L), (0, 0.7, 0.7), V(0, 0.38, 0.42), 0.05), 0.012)
            for x0, x1 in ((0.3, 0.62), (0.58, 0.96)):
                d = raise_(d, inter(slab(x, x0, x1), np.abs(y) - 0.34, 0.16 - z), 0.024)
            d = raise_(d, inter(np.abs(y) - 0.022, 0.32 - x, 0.16 - z), 0.012)
            d = raise_(d, inter(-0.24 - x, slab(z, 0.14, 0.4), np.abs(y) - 0.3), 0.022)
            hinge = cmax(np.sqrt(x ** 2 + (z - 0.44) ** 2) - 0.13, np.abs(y) - 0.43, 0.015)
            hinge = cut(hinge, inter(np.sqrt(x ** 2 + (z - 0.44) ** 2) - 0.05, 0.4 - np.abs(y)), 0.012)
            return np.minimum(d, hinge)
        add(sn + "boot", "armour", boot, mirror_box(around(heel, tip, pad=0.6), s), bw, budget=1.2)

        def sole(P, s=s):
            L = fb(mirror(P, s))
            d = cmax(sd_box(L - C(0.29, 0, 0.058), (0.76, 0.4, 0.058), 0.01),
                     superellipse(np.maximum(L[:, 0] - 0.22, 0), L[:, 1], 0.8, 0.4, 3.5), 0.015)
            return cut(d, inter(np.abs(rep(L[:, 0], 0.12)) - 0.03, 0.03 - L[:, 2]), 0.02)
        add(sn + "sole", "joint", sole, mirror_box(around(heel, tip, pad=0.6), s), bw, budget=0.6)

    # ---- purity seal hanging from the right pauldron's trim (stance space of the right arm)
    seal_s = None
    for yy in np.linspace(-1.4, 0.2, 800):          # the pauldron's front surface, in stance space
        Pt = np.array([[1.25, yy, 5.72]], F32)
        if pauldron_dome(pfr(Pt))[0] < 0:
            seal_s = V(1.25, yy - 0.02, 5.72)
            break
    seal_c = (STANCE_R.T @ (seal_s - _A) + _A) * [-1, 1, 1]          # back into the bind pose, right side
    sw = mix(RightArm=0.85, RightShoulder=0.15)
    seal_decal = Decal(decals["aquila"], 0, seal_s[0] - 0.1, seal_s[0] + 0.1, 2, seal_s[2] - 0.05, seal_s[2] + 0.05,
                       1, -1)

    def seal(P):
        Ps = to_stance(P, -1)
        L = Ps - C(*seal_s)
        rr = np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2)
        ang = np.arctan2(L[:, 2], L[:, 0])
        d = smax(rr - (0.12 + 0.012 * np.sin(ang * 9)), np.abs(L[:, 1]) - 0.03, 0.012)
        d = cut(d, inter(np.abs(rr - 0.09) - 0.006, L[:, 1] + 0.01), 0.006)
        return d - 0.01 * seal_decal(Ps) * (L[:, 1] < 0)
    add("seal", "wax", seal, around(seal_c, pad=0.3), sw, voxel=0.004)

    def strips(P):
        Ps = to_stance(P, -1)
        d = None
        for k, dx in enumerate((-0.05, 0.055)):
            top = seal_s + V(dx, 0.005, -0.08)
            t = np.clip((top[2] - Ps[:, 2]) / 0.5, 0, 1)
            yc = top[1] - 0.05 * t - 0.04 * t * t + 0.006 * np.sin(Ps[:, 2] * 40 + k)
            xc = top[0] + dx * 0.6 * t
            b = inter(np.abs(Ps[:, 0] - xc) - 0.028, np.abs(Ps[:, 1] - yc) - 0.006, slab(Ps[:, 2], top[2] - 0.5, top[2]))
            d = b if d is None else np.minimum(d, b)
        return d
    add("strips", "parchment", strips, around(seal_c, pad=0.75), sw, voxel=0.004)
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
