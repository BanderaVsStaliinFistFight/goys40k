"""Hard-surface modelling library for the Space Marine unit model (tools/marine_design.py has the
design; tools/build_marine_model.py builds it).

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
