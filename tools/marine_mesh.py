"""Subdivision-surface modelling for the Space Marine (used by tools/marine_design.py).

Every armour piece is a low-poly cage built with bmesh - a quad sphere or a grid pushed onto a
shape, lofted cross-sections, plates cut out of them with planes - given a thickness (solidify),
bevelled edges and Catmull-Clark subdivision, the way hard-surface game assets are modelled.  The
subdivided surface is the sculpt; the same cage at a lower subdivision level, reduced to a
triangle budget, is the game mesh.  Fine relief (decals, braids) is added as bump in the normal
bake (see build_marine_model.py).

Blender coordinates: Z up, the marine faces -Y, his left is +X.
"""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector

import marine_geometry as geo


# --------------------------------------------------------------------------------------------
# cages
# --------------------------------------------------------------------------------------------

def quad_sphere(cuts=10):
    """A bmesh cube subdivided into a quad sphere of radius 1."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    for v in bm.verts:
        v.co = v.co.normalized()
    return bm


def grid(nu, nv):
    """A bmesh grid of nu x nv quads over u, v in [0, 1]; the vertices carry (u, v) in their
    coordinates (x = u, y = v, z = 0) until they are placed."""
    bm = bmesh.new()
    rows = [[bm.verts.new((i / nu, j / nv, 0.0)) for i in range(nu + 1)] for j in range(nv + 1)]
    for j in range(nv):
        for i in range(nu):
            bm.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
    return bm


def place(bm, fn):
    """Move every vertex: co = fn(co) (vectorised over an (N, 3) array)."""
    P = np.array([v.co[:] for v in bm.verts])
    Q = fn(P)
    for v, q in zip(bm.verts, Q):
        v.co = q
    bm.normal_update()


def loft(sections, cap0=True, cap1=True):
    """A closed tube through cross-sections (each an (N, 3) array, same N), capped at the ends."""
    bm = bmesh.new()
    rows = [[bm.verts.new(tuple(p)) for p in sec] for sec in sections]
    n = len(rows[0])
    for a, b in zip(rows[:-1], rows[1:]):
        for j in range(n):
            bm.faces.new((a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]))
    if cap0:
        bm.faces.new(rows[0][::-1])
    if cap1:
        bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def superellipse_ring(center, u, v, a, b, n=2.0, N=32, b_back=None, phase=0.0):
    """Points of a superellipse in the plane of the unit vectors u, v round center; v points to
    the front half (radius b) and -v to the back (radius b_back)."""
    t = np.linspace(0, 2 * np.pi, N, endpoint=False) + phase
    c, s = np.cos(t), np.sin(t)
    e = 2.0 / n
    x = a * np.sign(c) * np.abs(c) ** e
    y = np.sign(s) * np.abs(s) ** e * np.where(s > 0, b, b if b_back is None else b_back)
    return np.asarray(center) + np.outer(x, u) + np.outer(y, v)


def project(bm, sdf, center, rmax=2.0):
    """Push every vertex of a cage round `center` (a unit quad sphere) out along its direction onto
    the zero surface of sdf (bisection)."""
    D = np.array([v.co[:] for v in bm.verts])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    lo, hi = np.zeros(len(D)), np.full(len(D), rmax)
    c = np.asarray(center, float)
    for _ in range(36):
        mid = (lo + hi) / 2
        inside = sdf((c + D * mid[:, None]).astype(np.float32)) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    for v, p in zip(bm.verts, c + D * lo[:, None]):
        v.co = p
    bm.normal_update()


def cut(bm, point, normal):
    """Keep the side of the plane against the normal (bisect, deleting the outer part)."""
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector(point), plane_no=Vector(normal), clear_outer=True)


def mirror_x(bm):
    """Delete the x < 0 half (the Mirror modifier rebuilds it)."""
    cut(bm, (0, 0, 0), (-1, 0, 0))


def box_cutter(name, center, R, half):
    """A box object (for boolean cuts): centre, rotation matrix (columns = axes), half sizes."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co = Vector(np.asarray(center) + np.asarray(R) @ (np.asarray(v.co) * np.asarray(half)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.hide_render = ob.hide_viewport = True
    return ob


def ellipsoid_cutter(name, center, R, radii):
    """An ellipsoid object (for boolean cuts): centre, rotation matrix (columns = axes), radii."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0)
    for v in bm.verts:
        v.co = Vector(np.asarray(center) + np.asarray(R) @ (np.asarray(v.co) * np.asarray(radii)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.hide_render = ob.hide_viewport = True
    return ob


def param_shell(fn, n_around, n_out, closed=True, cap=True):
    """A cage over a parameter domain: fn(i_around_fraction (N,), j_fraction (N,)) -> points; rows of
    n_around vertices (closed round) from j = 0 to 1; the j = 0 ring is capped."""
    bm = bmesh.new()
    I = np.arange(n_around) / n_around
    rows = []
    for j in range(n_out + 1):
        P = fn(I, np.full(n_around, j / n_out))
        rows.append([bm.verts.new(tuple(p)) for p in P])
    m = n_around if closed else n_around - 1
    for a_, b_ in zip(rows[:-1], rows[1:]):
        for i in range(m):
            bm.faces.new((a_[i], a_[(i + 1) % n_around], b_[(i + 1) % n_around], b_[i]))
    if cap:
        bm.faces.new(rows[0][::-1])
    bm.normal_update()
    return bm


def to_object(bm, name, solidify=None, bevel=None, mirror=False, crease_boundary=True, smooth=True, cutters=()):
    """A Blender object of the cage with its modifiers: mirror, solidify (thickness, offset), bevel
    (width, segments, angle) and subdivision (added at evaluation)."""
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if crease_boundary:                        # open edges stay crisp under subdivision
        use = {}
        for p in me.polygons:
            for k in p.edge_keys:
                use[k] = use.get(k, 0) + 1
        ed = np.array([1.0 if use.get(e.key, 0) == 1 else 0.0 for e in me.edges], np.float32)
        attr = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", "FLOAT", "EDGE")
        attr.data.foreach_set("value", ed)
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if mirror:
        m = ob.modifiers.new("mirror", "MIRROR")
        m.use_clip = True
        m.use_mirror_merge = True
        m.merge_threshold = 1e-4
    if solidify:
        t, off = solidify
        m = ob.modifiers.new("solidify", "SOLIDIFY")
        m.thickness = t
        m.offset = off
        m.use_even_offset = True
        m.use_rim = True
        m.edge_crease_rim = 0.0
    if bevel:
        w, seg, ang = bevel
        m = ob.modifiers.new("bevel", "BEVEL")
        m.width = w
        m.segments = seg
        m.limit_method = "ANGLE"
        m.angle_limit = math.radians(ang)
        m.harden_normals = False
    m = ob.modifiers.new("subsurf", "SUBSURF")
    m.levels = m.render_levels = 2
    m.boundary_smooth = "PRESERVE_CORNERS"
    for k, c in enumerate(cutters):
        m = ob.modifiers.new(f"cut{k}", "BOOLEAN")
        m.operation = "DIFFERENCE"
        m.solver = "EXACT"
        m.object = c
    ob["cutters"] = [c.name for c in cutters]
    return ob


def evaluate(ob, levels):
    """(vertices, triangles) of the object with its subdivision at `levels`."""
    ob.modifiers["subsurf"].levels = ob.modifiers["subsurf"].render_levels = levels
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    T = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", T)
    ev.to_mesh_clear()
    return V.reshape(-1, 3).astype(float), T.reshape(-1, 3)


def delete(ob):
    for name in ob.get("cutters", []):
        c = bpy.data.objects.get(name)
        if c is not None:
            cm = c.data
            bpy.data.objects.remove(c)
            bpy.data.meshes.remove(cm)
    me = ob.data
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)


# --------------------------------------------------------------------------------------------
# parts
# --------------------------------------------------------------------------------------------

def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


class MeshPart:
    """A part of the model built as a subdivision surface (same interface as marine_geometry.Part):
    build() returns a Blender object with a 'subsurf' modifier."""

    def __init__(self, name, material, build, weight, hi_levels=3, lo_levels=1, budget=1.0, paint=None,
                 group=None, sym=False, stance_side=None, transform=None, relief=None):
        self.name, self.material, self.build, self.weight = name, material, build, weight
        self.hi_levels, self.lo_levels, self.budget, self.paint = hi_levels, lo_levels, budget, paint
        self.group = group or name
        self.sym, self.stance_side, self.transform, self.relief = sym, stance_side, transform, relief
        self.lod = "both"
        self.paint_mask = None

    def mesh(self, high, voxel=None):
        ob = self.build()
        v, f = evaluate(ob, self.hi_levels if high else self.lo_levels)
        delete(ob)
        if self.transform is not None:
            v = self.transform(v)
        if high:
            if self.relief is not None:                  # raised decals, braids: displaced along the normals
                v = v + vertex_normals(v, f) * self.relief(v.astype(np.float32))[:, None]
            self.paint_mask = self.paint(v.astype(np.float32)) if self.paint else np.zeros(len(v))
            return v, f
        target = int(max(60, geo.tri_area(v, f).sum() * geo.LOW_DENSITY * self.budget))
        if len(f) > target * 1.1:
            out = geo.decimate(v, f, target, self.sym)
            if self.sym and len(out[1]) > 1.3 * target:
                out = geo.decimate(v, f, target)
            return out
        return v, f
