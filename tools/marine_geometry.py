"""Geometry of the Space Marine unit model (used by tools/build_marine_model.py).

Every piece is a parametric surface (numpy): evaluated coarsely it is the game mesh (low poly),
evaluated finely and displaced by its detail function it is the sculpt (high poly) whose detail -
panel seams, rivets, grilles, fibre bundles, relief decals - is baked into the textures.

Blender coordinates: Z up, the marine faces -Y, his left is +X.  The armour is fitted around the
bind pose of the base game's infantry skeleton (tools/data/infantry_skeleton.json).
"""

import json
import math
import os

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
SKELETON = json.load(open(os.path.join(TOOLS, "data", "infantry_skeleton.json")))
HI_EDGE = float(os.environ.get("GOYS40K_MARINE_HI_EDGE", "0.012"))   # sculpt resolution (units)
LOW_RES = float(os.environ.get("GOYS40K_MARINE_LOW_RES", "0.8"))     # game mesh resolution factor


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
    return v / np.linalg.norm(v)


def look_rot(x_axis, z_hint):
    """3x3 rotation (columns = local axes) with x along x_axis and z close to z_hint."""
    x = unit(np.asarray(x_axis, float))
    z = np.asarray(z_hint, float)
    z = unit(z - x * z.dot(x))
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


# --------------------------------------------------------------------------------------------
# detail helpers (vectorised over points P (M, 3) and normals N (M, 3))
# --------------------------------------------------------------------------------------------

def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def box_mask(L, lo, hi, soft=0.01):
    """1 inside the local box [lo, hi] (per axis, None = unbounded), soft edges."""
    m = np.ones(len(L))
    for k in range(3):
        if lo[k] is not None:
            m *= smooth(lo[k] - soft, lo[k] + soft, L[:, k])
        if hi[k] is not None:
            m *= 1 - smooth(hi[k] - soft, hi[k] + soft, L[:, k])
    return m


def slots(x, period, width):
    """1 in narrow slots repeating along x (grilles, vents)."""
    f = np.abs(((x / period) % 1.0) - 0.5) * period
    return 1 - smooth(width * 0.5 - 0.003, width * 0.5 + 0.003, f)


def rivets(P, centers, r=0.018, h=0.012):
    out = np.zeros(len(P))
    for c in centers:
        d2 = ((P - c) ** 2).sum(1)
        out += h * np.sqrt(np.clip(1 - d2 / (r * r), 0, 1))
    return out


def ring_points(center, axis_u, axis_v, radius, n, phase=0.0):
    return [center + radius * (math.cos(phase + 2 * math.pi * k / n) * axis_u +
                               math.sin(phase + 2 * math.pi * k / n) * axis_v) for k in range(n)]


class Decal:
    """Alpha of a decal image projected on a plane: u along axis_u in [u0, u1], v along axis_v."""

    def __init__(self, alpha, axis_u, u0, u1, axis_v, v0, v1, facing, sign):
        self.a = alpha.astype(np.float32)   # rows top-down
        self.au, self.u0, self.u1 = axis_u, u0, u1
        self.av, self.v0, self.v1 = axis_v, v0, v1
        self.facing, self.sign = facing, sign

    def __call__(self, P, N):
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
        face = np.clip((N[:, self.facing] * self.sign - 0.3) * 3, 0, 1)
        return s * inside * face


# --------------------------------------------------------------------------------------------
# parametric surfaces
# --------------------------------------------------------------------------------------------

class Surf:
    """kind 'sphere': closed in U, poles at V = 0 and 1; 'tube': closed in U, open (or capped)
    ends at V = 0 and 1.  fn(U, V) -> (..., 3).  detail(P, N, U, V, L) -> displacement along N,
    where L are the points in the surface's local frame.  lod: 'both', 'low' or 'high'."""

    def __init__(self, name, material, fn, nu, nv, kind="sphere", weight=None, detail=None, lod="both",
                 caps=True, size=1.0, local=None, high_material=None, group=None):
        self.name, self.material, self.fn = name, material, fn
        self.group = group or name
        self.nu, self.nv, self.kind = nu, nv, kind
        self.weight, self.detail, self.lod, self.caps = weight, detail, lod, caps
        self.size, self.local = size, local or (lambda P: P)
        self.high_material = high_material

    def _grid(self, nu, nv):
        U = np.arange(nu) / nu
        Vs = np.linspace(0, 1, nv + 1)
        if self.kind == "sphere":
            Vs = Vs[1:-1]
        G = self.fn(U[None, :], Vs[:, None])
        return U, Vs, G

    def mesh(self, high):
        """(verts (M, 3), faces [tuple]) of the low or the high surface."""
        nu, nv = self.nu, self.nv
        if high:      # sculpt: about HI_EDGE between vertices
            _, _, G0 = self._grid(nu, nv)
            perim = np.linalg.norm(np.roll(G0, -1, 1) - G0, axis=2).sum(1).max()
            length = np.linalg.norm(np.diff(G0, axis=0), axis=2).sum(0).max() if len(G0) > 1 else 0.1
            nu = int(min(640, max(nu * 2, round(perim / HI_EDGE / 2) * 2)))
            nv = int(min(320, max(nv * 2, round(length / HI_EDGE))))
        else:         # game mesh: a little coarser than the nominal resolution
            nu = max(6, int(round(nu * LOW_RES / 2)) * 2)
            nv = max(3, int(round(nv * LOW_RES)))
        U, Vs, G = self._grid(nu, nv)
        rows, cols = G.shape[:2]
        dU = np.roll(G, -1, 1) - np.roll(G, 1, 1)
        dV = np.gradient(G, axis=0)
        N = np.cross(dU, dV)
        N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12
        center = G.reshape(-1, 3).mean(0)
        if (np.einsum("ijk,ijk->ij", N, G - center) < 0).mean() > 0.5:
            N, flip = -N, True
        else:
            flip = False
        P = G.reshape(-1, 3).copy()
        Nf = N.reshape(-1, 3)
        if high and self.detail is not None:
            UU = np.broadcast_to(U[None, :], (rows, cols)).ravel()
            VV = np.broadcast_to(Vs[:, None], (rows, cols)).ravel()
            P += Nf * self.detail(P, Nf, UU, VV, self.local(P))[:, None]
        verts = [P]
        faces = []
        idx = lambda r, c: r * cols + (c % cols)  # noqa: E731
        for r in range(rows - 1):
            for c in range(cols):
                q = (idx(r, c), idx(r, c + 1), idx(r + 1, c + 1), idx(r + 1, c))
                faces.append(q[::-1] if flip else q)
        base = rows * cols
        if self.kind == "sphere" or self.caps:
            if self.kind == "sphere":
                p0, p1 = self.fn(np.zeros(1), np.zeros(1))[0], self.fn(np.zeros(1), np.ones(1))[0]
            else:
                p0, p1 = G[0].mean(0), G[-1].mean(0)
            verts.append(np.array([p0, p1]))
            for c in range(cols):
                t0 = (base, idx(0, c + 1), idx(0, c))
                t1 = (base + 1, idx(rows - 1, c), idx(rows - 1, c + 1))
                faces.append(t0[::-1] if flip else t0)
                faces.append(t1[::-1] if flip else t1)
        return np.vstack(verts), faces


def superellipsoid(center, radii, e1=0.5, e2=0.5, rot=None, lower=1.0, upper=1.0):
    """fn of a superellipsoid (e=1 ellipsoid, small e rounded box); lower/upper squash the halves."""
    center = np.asarray(center, float)
    R = np.eye(3) if rot is None else np.asarray(rot, float)
    a, b, c = radii

    def sp(x, e):
        return np.sign(x) * np.abs(x) ** e

    def fn(U, Vv):
        eta = -np.pi / 2 + np.pi * Vv
        om = -np.pi + 2 * np.pi * U
        ce, se = sp(np.cos(eta), e1), sp(np.sin(eta), e1)
        x = a * ce * sp(np.cos(om), e2)
        y = b * ce * sp(np.sin(om), e2)
        z = c * se * np.where(se < 0, lower, upper)
        L = np.stack(np.broadcast_arrays(x, y, z), -1)
        return L @ R.T + center

    def local(P):
        return (P - center) @ R
    return fn, local


def path_frames(points, hint=(0, -1, 0)):
    """Points, tangents and normals (parallel transport) along a polyline."""
    pts = np.asarray(points, float)
    seg = np.diff(pts, axis=0)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
    return pts, L / L[-1]


def tube(points, radius, ex=1.0, flat=1.0, hint=(0, -1, 0), profile=None):
    """fn of a tube along a polyline.  radius: number, (r0, r1) or f(t); profile(t, angle) -> extra
    radius factor (rims, bulges)."""
    pts, T = path_frames(points)
    hint = np.asarray(hint, float)

    def r_of(t):
        if callable(radius):
            return radius(t)
        if isinstance(radius, (tuple, list)):
            return radius[0] + (radius[1] - radius[0]) * t
        return np.full_like(t, radius, dtype=float)

    def sp(x, e):
        return np.sign(x) * np.abs(x) ** e

    def fn(U, Vv):
        U, Vv = np.broadcast_arrays(U, Vv)
        t = Vv
        # position and tangent by linear interpolation along the polyline
        seg = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2)
        f = (t - T[seg]) / (T[seg + 1] - T[seg])
        c = pts[seg] + (pts[seg + 1] - pts[seg]) * f[..., None]
        tan = pts[seg + 1] - pts[seg]
        tan = tan / np.linalg.norm(tan, axis=-1, keepdims=True)
        u = hint - tan * (tan @ hint)[..., None]
        u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-12
        v = np.cross(tan, u)
        ang = 2 * np.pi * U
        r = r_of(t)
        if profile is not None:
            r = r * profile(t, ang)
        x, y = sp(np.cos(ang), ex), sp(np.sin(ang), ex)
        return c + u * (x * r)[..., None] + v * (y * r * flat)[..., None]

    def local(P):
        return P
    return fn, local


# --------------------------------------------------------------------------------------------
# skin weights (low poly)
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
# the Space Marine (Mk VII Aquila power armour)
# --------------------------------------------------------------------------------------------

def marine(decals):
    """All surfaces of the marine.  decals: alpha arrays 'aquila', 'skull', 'mark'."""
    S = []

    def add(name, mat, fnloc, nu, nv, weight, detail=None, kind="sphere", lod="both", caps=True, group=None):
        fn, local = fnloc
        S.append(Surf(name, mat, fn, nu, nv, kind, weight, detail, lod, caps, local=local, group=group))

    # ---- helmet: Mk VII (rounded dome, slanted lenses under a light brow, grilled rebreather beak)
    head = rigid("head")
    lens_c = [V(0.142 * s, -0.43, 6.745) for s in (1, -1)]

    def helmet_detail(P, N, U, Vv, L):
        d = -0.006 * bump(L[:, 2], -0.07, 0.006) * (L[:, 1] > -0.05)          # seam around the back
        d -= 0.005 * bump(np.abs(L[:, 0]), 0.0, 0.006) * (L[:, 2] > 0.12) * (L[:, 1] > -0.25)  # crest seam
        return d
    add("helmet", "armour", superellipsoid(V(0, 0.05, 6.79), (0.36, 0.42, 0.4), 0.8, 0.92), 22, 14, head,
        helmet_detail)

    def mask_detail(P, N, U, Vv, L):
        d = np.zeros(len(P))
        for c in lens_c:                                                     # lens sockets
            r = np.linalg.norm((P - c) * [1, 0.5, 1.3], axis=1)
            d -= 0.035 * (1 - smooth(0.085, 0.115, r))
        d -= 0.006 * bump(L[:, 2], -0.13, 0.008) * (L[:, 1] < 0)           # jaw seam
        return d
    add("mask", "armour", superellipsoid(V(0, -0.24, 6.68), (0.3, 0.22, 0.27), 0.6, 0.55), 16, 10, head,
        mask_detail)
    add("brow", "armour", superellipsoid(V(0, -0.39, 6.835), (0.27, 0.07, 0.04), 0.4, 0.5,
                                         rot=look_rot((1, 0, 0), (0, -0.5, 1))), 10, 6, head)
    beak_rot = look_rot((1, 0, 0), (0, -0.45, 1))

    def beak_detail(P, N, U, Vv, L):
        front = box_mask(L, (-0.11, None, -0.1), (0.11, -0.06, 0.07), 0.008)
        return -0.02 * front * slots(L[:, 0], 0.03, 0.014) - 0.006 * bump(L[:, 2], 0.09, 0.006)
    add("beak", "armour", superellipsoid(V(0, -0.41, 6.5), (0.15, 0.14, 0.14), 0.55, 0.45, rot=beak_rot), 14,
        8, head, beak_detail)
    add("grille", "metal", superellipsoid(V(0, -0.535, 6.47), (0.095, 0.03, 0.075), 0.3, 0.3, rot=beak_rot), 8,
        6, head, lambda P, N, U, Vv, L: -0.012 * slots(L[:, 0], 0.026, 0.012))
    for s in (1, -1):
        lc = lens_c[0 if s > 0 else 1]
        add(f"lens{s}", "lens", superellipsoid(lc + V(0, 0.012, 0), (0.084, 0.028, 0.064), 0.85, 0.85,
                                               rot=look_rot((1, 0.25 * s, 0), (0, -0.2, 1))), 12, 8, head)
        add(f"lensrim{s}", "metal", tube([lc + V(0, 0.02, 0), lc + V(0, -0.035, 0)], (0.104, 0.098),
                                         hint=(1, 0, 0), flat=0.8), 14, 2, head, kind="tube", caps=False)

        def vox_detail(P, N, U, Vv, L, s=s):
            r = np.linalg.norm(L[:, 1:], axis=1)
            return -0.008 * (np.sin(r * 130) > 0.2) * (r < 0.12)
        add(f"vox{s}", "armour", superellipsoid(V(0.35 * s, 0.03, 6.69), (0.05, 0.15, 0.15), 0.35, 0.9,
                                                rot=look_rot((s, 0, 0), (0, 0, 1))), 12, 6, head, vox_detail)
    add("neck", "joint", tube([V(0, 0.04, 5.95), V(0, 0.04, 6.45)], (0.37, 0.31), hint=(1, 0, 0), flat=0.95),
        14, 3, blend("back_mid", "head", V(0, 0, 6.0), V(0, 0, 6.45)),
        lambda P, N, U, Vv, L: -0.01 * (np.sin(P[:, 2] * 140) > 0.3), kind="tube", caps=False)

    # ---- torso ---------------------------------------------------------------------------------
    spine = rigid("back_mid")
    aquila = Decal(decals["aquila"], 0, -0.82, 0.82, 2, 5.3, 6.05, 1, -1)

    def chest_detail(P, N, U, Vv, L):
        d = 0.03 * aquila(P, N)
        d -= 0.008 * bump(L[:, 2], -0.33, 0.008) * (L[:, 1] < 0.2)            # seam over the waist
        d += rivets(P, [V(0.75 * s, -0.2, 5.25) for s in (1, -1)] + [V(0.62 * s, -0.36, 5.86) for s in (1, -1)])
        return d
    add("chest", "armour", superellipsoid(V(0, 0.03, 5.6), (0.92, 0.66, 0.58), 0.45, 0.5), 22, 12, spine,
        chest_detail)
    for s in (1, -1):
        def pec_detail(P, N, U, Vv, L, s=s):
            d = 0.03 * aquila(P, N)
            d -= 0.008 * (1 - smooth(0.82, 0.86, np.linalg.norm(L / [0.4, 0.26, 0.34], axis=1))) * 0  # (rim)
            return d
        add(f"pec{s}", "armour", superellipsoid(V(0.38 * s, -0.44, 5.62), (0.41, 0.24, 0.36), 0.5, 0.45,
                                                rot=look_rot((1, -0.15 * s, 0), (0, 0.15, 1))), 16, 10, spine,
            pec_detail)

    def lower_detail(P, N, U, Vv, L):
        return -0.008 * (bump(L[:, 2], -0.12, 0.007) + bump(L[:, 2], 0.08, 0.007)) * (L[:, 1] < 0)
    add("lower_torso", "armour", superellipsoid(V(0, 0.06, 5.02), (0.72, 0.56, 0.48), 0.5, 0.55), 16, 8,
        blend("Hip", "back_mid", V(0, 0, 4.5), V(0, 0, 5.2), 0.6), lower_detail)
    for k, z in enumerate((4.6, 4.74)):
        add(f"abplate{k}", "armour", superellipsoid(V(0, -0.44, z), (0.3 - 0.03 * k, 0.1, 0.075), 0.3, 0.5),
            10, 6, blend("Hip", "back_mid", V(0, 0, 4.3), V(0, 0, 4.9), 0.9))
    # flexible abdomen: a black core (game mesh) and, in the sculpt, its bundles of fibre cables
    add("abdomen", "joint", tube([V(0, 0.05, 4.3), V(0, 0.05, 4.92)], 0.57, flat=0.74, hint=(1, 0, 0)), 16, 3,
        blend("Hip", "back_mid", V(0, 0, 4.3), V(0, 0, 4.95), 0.9), kind="tube", caps=False, lod="low")
    for k in range(26):
        a = 2 * math.pi * k / 26
        base = V(0.57 * math.cos(a), 0.05 + 0.42 * math.sin(a), 0)
        add(f"fibre{k}", "joint", tube([base + V(0, 0, 4.3), base * [1.06, 1.06, 0] + V(0, 0.003, 4.61),
                                        base + V(0, 0, 4.92)], 0.045, hint=(0, 0, 1)), 8, 4, spine,
            lambda P, N, U, Vv, L: -0.004 * (np.sin(P[:, 2] * 90) > 0.4), kind="tube", lod="high", group="abdomen")

    def belt_detail(P, N, U, Vv, L):
        return -0.008 * (bump(P[:, 2], 4.15, 0.006) + bump(P[:, 2], 4.33, 0.006))
    add("belt", "armour", tube([V(0, 0.04, 4.1), V(0, 0.04, 4.38)], 0.69, ex=0.8, flat=0.75, hint=(1, 0, 0)),
        20, 2, rigid("Hip"), belt_detail, kind="tube")
    skull = Decal(decals["skull"], 0, -0.2, 0.2, 2, 4.08, 4.42, 1, -1)
    add("buckle", "trim", superellipsoid(V(0, -0.52, 4.25), (0.21, 0.07, 0.16), 0.3, 0.4), 10, 6, rigid("Hip"),
        lambda P, N, U, Vv, L: 0.03 * skull(P, N) - 0.006 * bump(np.abs(L[:, 0]), 0.17, 0.006))
    add("pelvis", "armour", superellipsoid(V(0, 0.06, 3.96), (0.6, 0.43, 0.35), 0.5, 0.6), 16, 8, rigid("Hip"))
    add("collar", "armour", superellipsoid(V(0, 0.25, 6.12), (0.57, 0.34, 0.29), 0.45, 0.5), 14, 8, spine,
        lambda P, N, U, Vv, L: -0.007 * bump(L[:, 2], 0.12, 0.007))

    # ---- backpack ------------------------------------------------------------------------------
    def pack_detail(P, N, U, Vv, L):
        d = -0.009 * (bump(L[:, 2], 0.22, 0.007) + bump(L[:, 2], -0.4, 0.007))
        vent = box_mask(L, (-0.3, 0.2, -0.32), (0.3, None, 0.12), 0.012)       # rear grille
        d -= 0.03 * vent * slots(L[:, 2], 0.05, 0.024)
        d += rivets(P, [V(0.52 * s, 1.0, z) for s in (1, -1) for z in (5.0, 5.95)], 0.022, 0.014)
        return d
    add("backpack", "armour", superellipsoid(V(0, 0.72, 5.5), (0.66, 0.32, 0.66), 0.25, 0.3), 16, 10, spine,
        pack_detail)
    add("pack_cowl", "armour", superellipsoid(V(0, 0.66, 6.12), (0.52, 0.29, 0.12), 0.4, 0.5), 12, 6, spine)
    for s in (1, -1):
        def stack_detail(P, N, U, Vv, L):
            return -0.008 * (np.sin(Vv * 52) > 0.55) * (Vv > 0.15) * (Vv < 0.85)
        add(f"stack{s}", "metal", tube([V(0.36 * s, 0.82, 5.85), V(0.38 * s, 0.86, 6.55)], (0.135, 0.12),
                                       hint=(1, 0, 0)), 14, 3, spine, stack_detail, kind="tube")
        add(f"stackcap{s}", "joint", tube([V(0.38 * s, 0.86, 6.5), V(0.382 * s, 0.862, 6.58)], 0.128,
                                          hint=(1, 0, 0)), 14, 1, spine, kind="tube")
        add(f"fin{s}", "armour", superellipsoid(V(0.7 * s, 0.72, 5.45), (0.07, 0.24, 0.5), 0.25, 0.3), 8, 8, spine,
            lambda P, N, U, Vv, L: -0.012 * slots(L[:, 2], 0.07, 0.035) * box_mask(L, (None, -0.2, -0.4),
                                                                                    (None, 0.2, 0.4)))
        add(f"cable{s}", "joint", tube([V(0.5 * s, 0.6, 5.0), V(0.62 * s, 0.45, 4.7), V(0.55 * s, 0.25, 4.45)],
                                       0.05, hint=(0, 0, 1)), 6, 4, spine,
            lambda P, N, U, Vv, L: -0.005 * (np.sin(Vv * 80) > 0.3), kind="tube")

    # ---- arms ------------------------------------------------------------------------------------
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"
        arm, fore, hand = B(side + "Arm"), B(side + "ForeArm"), B(side + "Hand")
        hnode = B(side + "_Hand_node")
        pw = mix(**{side + "Arm": 0.8, side + "Shoulder": 0.2})

        # pauldron: a big dome tilted outward, a raised rim with rivets
        zt = unit(V(0.45 * s, 0, 1))
        rot = look_rot((s, 0, 0), zt)
        c = arm + V(0.17 * s, 0.0, 0.03)
        mark = Decal(decals["mark"], 1, 0.42, -0.42, 2, 5.72, 6.56, 0, 1) if s > 0 else None

        def pauldron_detail(P, N, U, Vv, L, mark=mark):
            d = 0.02 * mark(P, N) if mark is not None else 0.0
            return d - 0.006 * bump(L[:, 2], 0.42, 0.008)
        add(side + "pauldron", "armour", superellipsoid(c, (0.71, 0.69, 0.6), 0.8, 0.9, rot=rot, lower=0.55), 26,
            14, pw, pauldron_detail)
        rim_c = c - zt * 0.07
        rim_pts = ring_points(rim_c, rot[:, 0], rot[:, 1], 0.74, 10, phase=0.3)

        def rim_detail(P, N, U, Vv, L, rim_pts=rim_pts):
            return rivets(P, rim_pts, 0.03, 0.022) - 0.006 * bump(L[:, 2], 0.0, 0.01)
        add(side + "pauldron_rim", "trim", superellipsoid(rim_c, (0.76, 0.74, 0.11), 0.25, 0.9, rot=rot), 28, 5,
            pw, rim_detail)

        # upper arm, elbow, forearm
        d = unit(fore - arm)
        add(side + "upperarm", "joint", tube([arm, fore], (0.21, 0.19)), 10, 3, rigid(side + "Arm"),
            lambda P, N, U, Vv, L: -0.007 * (np.sin(Vv * 60) > 0.3), kind="tube")
        add(side + "rerebrace", "armour", tube([arm + d * 0.35, fore - d * 0.12], (0.26, 0.24), ex=0.8,
                                               profile=lambda t, a: 1 + 0.06 * bump(t, 0.05, 0.05)), 12, 3,
            rigid(side + "Arm"), lambda P, N, U, Vv, L: -0.007 * bump(Vv, 0.15, 0.02), kind="tube")
        add(side + "elbow", "joint", superellipsoid(fore, (0.22, 0.22, 0.22), 1, 1), 10, 6,
            mix(**{side + "Arm": 0.5, side + "ForeArm": 0.5}), lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 40) > 0.3))
        add(side + "elbowcop", "armour", superellipsoid(fore + V(0, 0.14, 0.05), (0.17, 0.12, 0.15), 0.55, 0.6), 10,
            6, rigid(side + "ForeArm"))
        d2 = unit(hand - fore)
        add(side + "vambrace", "armour", tube([fore + d2 * 0.1, hand - d2 * 0.03], (0.29, 0.24), ex=0.7,
                                              profile=lambda t, a: 1 + 0.05 * np.sin(np.pi * t)), 12, 4,
            blend(side + "ForeArm", side + "ForeArmRoll", fore, hand, 0.8),
            lambda P, N, U, Vv, L: -0.008 * (bump(Vv, 0.88, 0.015) + bump(Vv, 0.12, 0.015)), kind="tube")
        out = unit(np.cross(d2, V(0, -1, 0))) * s
        add(side + "vamplate", "armour", superellipsoid(fore.copy() * 0.5 + hand * 0.5 + out * 0.2 + V(0, 0, 0.12),
                                                        (0.27, 0.15, 0.06), 0.4, 0.5,
                                                        rot=look_rot(d2, out + V(0, 0, 0.6))), 10, 6,
            rigid(side + "ForeArm"), lambda P, N, U, Vv, L: rivets(P, [hand - d2 * 0.12 + out * 0.27 + V(0, 0, 0.16)],
                                                                    0.025, 0.015))
        add(side + "cuff", "trim", tube([hand - d2 * 0.08, hand + d2 * 0.015], 0.255, ex=0.7), 12, 1,
            rigid(side + "Hand"), kind="tube")
        g = unit(hnode - hand)
        grot = look_rot(g, V(0, -1, 0) + V(0, 0, 0.4))
        add(side + "gauntlet", "armour", superellipsoid(hand + g * 0.24, (0.25, 0.19, 0.16), 0.45, 0.5, rot=grot),
            12, 8, rigid(side + "Hand"),
            lambda P, N, U, Vv, L: -0.008 * bump(L[:, 0], 0.08, 0.008))
        for k in range(4):        # knuckle plates (sculpt only: the game mesh keeps the fist block)
            off = (k - 1.5) * 0.085
            kc = hand + g * 0.42 + grot @ V(0, off, 0.09)
            add(f"{side}knuckle{k}", "armour", superellipsoid(kc, (0.06, 0.042, 0.04), 0.5, 0.5, rot=grot), 8, 6,
                rigid(side + "Hand"), lod="high", group=side + "gauntlet")

        # ---- legs
        upleg, leg, foot, toe = B(side + "UpLeg"), B(side + "Leg"), B(side + "Foot"), B(side + "ToeBase")
        add(side + "hipjoint", "joint", superellipsoid(upleg, (0.33, 0.33, 0.33), 1, 1), 10, 6,
            mix(**{"Hip": 0.5, side + "UpLeg": 0.5}), lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 40) > 0.3))
        t_axis = unit(leg - upleg)
        add(side + "thigh", "armour", tube([upleg + V(0, 0, 0.06), leg + V(0, 0, 0.08)], (0.45, 0.34), ex=0.7,
                                           profile=lambda t, a: 1 + 0.08 * np.sin(np.pi * t)), 14, 4,
            rigid(side + "UpLeg"), lambda P, N, U, Vv, L: -0.007 * bump(Vv, 0.2, 0.012), kind="tube")
        tp = upleg + (leg - upleg) * 0.42 + V(0.02 * s, -0.36, 0)
        add(side + "thighplate", "armour", superellipsoid(tp, (0.3, 0.11, 0.48), 0.35, 0.6,
                                                          rot=look_rot((1, 0, 0), -t_axis)), 12, 8,
            rigid(side + "UpLeg"), lambda P, N, U, Vv, L: 0.01 * bump(L[:, 0], 0.0, 0.03) * (L[:, 1] < 0))
        add(side + "knee", "joint", superellipsoid(leg, (0.3, 0.3, 0.3), 1, 1), 10, 6,
            mix(**{side + "UpLeg": 0.4, side + "Leg": 0.6}), lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 40) > 0.3))
        kp = leg + V(0.01 * s, -0.31, 0.04)
        add(side + "kneepad", "armour", superellipsoid(kp, (0.33, 0.17, 0.38), 0.6, 0.6), 14, 10, rigid(side + "Leg"),
            lambda P, N, U, Vv, L: 0.012 * bump(L[:, 0], 0.0, 0.035) * (L[:, 1] < 0))
        add(side + "kneerim", "trim", superellipsoid(kp + V(0, 0.03, 0), (0.37, 0.16, 0.42), 0.6, 0.6), 14, 8,
            rigid(side + "Leg"), lambda P, N, U, Vv, L: rivets(P, [kp + V(0.27 * math.cos(a), -0.06, 0.32 *
                                                                           math.sin(a)) for a in (0.6, 2.5, 3.8, 5.6)],
                                                                0.025, 0.018))
        add(side + "greave", "armour", tube([leg - V(0, 0, 0.12), foot + V(0, 0, 0.08)], (0.37, 0.42), ex=0.55,
                                            profile=lambda t, a: 1 + 0.06 * np.sin(np.pi * t)), 14, 4,
            rigid(side + "Leg"),
            lambda P, N, U, Vv, L: (-0.012 * slots(P[:, 2], 0.06, 0.028) * ((P[:, 0] - leg[0]) * s > 0.27) *
                                    (np.abs(P[:, 1] - leg[1]) < 0.12) * (P[:, 2] > 0.9) * (P[:, 2] < 1.35) -
                                    0.007 * bump(Vv, 0.85, 0.015)), kind="tube")
        add(side + "shinplate", "armour", superellipsoid(leg.copy() * 0.55 + foot * 0.45 + V(0, -0.33, 0.05),
                                                         (0.2, 0.09, 0.42), 0.35, 0.6,
                                                         rot=look_rot((1, 0, 0), leg - foot)), 10, 8,
            rigid(side + "Leg"), lambda P, N, U, Vv, L: 0.012 * bump(L[:, 0], 0.0, 0.03) * (L[:, 1] < 0))
        f = unit(V(toe[0] - foot[0], toe[1] - foot[1], 0))
        heel, tip = foot - f * 0.32 + V(0, 0, -0.2), foot + f * 0.85 + V(0, 0, -0.3)
        brot = look_rot(f, V(0, 0, 1))
        bc = (heel + tip) / 2 + V(0, 0, 0.02)
        add(side + "boot", "armour", superellipsoid(bc, (0.74, 0.35, 0.31), 0.35, 0.4, rot=brot), 14, 8,
            blend(side + "Foot", side + "ToeBase", heel, tip, 0.5),
            lambda P, N, U, Vv, L: -0.008 * (bump(L[:, 0], 0.18, 0.008) + bump(L[:, 0], 0.38, 0.008)) *
            (L[:, 2] > -0.05))
        add(side + "sole", "joint", superellipsoid(bc + V(0, 0, -0.21), (0.76, 0.37, 0.08), 0.25, 0.4, rot=brot), 12, 4,
            blend(side + "Foot", side + "ToeBase", heel, tip, 0.5),
            lambda P, N, U, Vv, L: -0.01 * slots(L[:, 0], 0.08, 0.035) * (L[:, 2] < -0.04))
        add(side + "ankle", "armour", superellipsoid(foot + V(0, 0, 0.04), (0.4, 0.4, 0.24), 0.5, 0.6), 12, 6,
            rigid(side + "Foot"), lambda P, N, U, Vv, L: -0.007 * bump(L[:, 2], 0.0, 0.01))

        # ---- faulds, grenades, pouches
        fw = mix(**{"Hip": 0.5, side + "UpLeg": 0.5})
        frot = look_rot((1, 0, 0), (0, -0.25, 1))
        fc = V(0.33 * s, -0.43, 3.8)
        add(side + "fauld", "armour", superellipsoid(fc, (0.27, 0.07, 0.33), 0.3, 0.5, rot=frot), 10, 6, fw,
            lambda P, N, U, Vv, L: rivets(P, [fc + frot @ V(x, -0.07, 0.22) for x in (-0.18, 0.18)], 0.022, 0.014))
        add(side + "fauldrim", "trim", superellipsoid(V(0.33 * s, -0.46, 3.51), (0.28, 0.075, 0.05), 0.3, 0.5,
                                                      rot=frot), 10, 4, fw)
        add(side + "tasset", "armour", superellipsoid(V(0.67 * s, 0.04, 3.84), (0.08, 0.33, 0.34), 0.3, 0.5), 10,
            6, fw, lambda P, N, U, Vv, L: -0.007 * bump(L[:, 2], -0.22, 0.008))
        add(side + "grenade", "metal", tube([V(0.63 * s, -0.3, 4.0), V(0.63 * s, -0.3, 4.32)], 0.075,
                                            hint=(1, 0, 0)), 10, 2, rigid("Hip"),
            lambda P, N, U, Vv, L: -0.006 * (np.sin(P[:, 2] * 110) > 0.5), kind="tube")
        add(side + "pouch", "leather", superellipsoid(V(0.38 * s, 0.53, 4.12), (0.17, 0.1, 0.15), 0.3, 0.3), 10, 6,
            rigid("Hip"), lambda P, N, U, Vv, L: -0.006 * bump(L[:, 2], 0.06, 0.006))

    # ---- purity seal on the right pauldron
    pw = mix(RightArm=0.8, RightShoulder=0.2)
    seal = B("RightArm") + V(-0.22, -0.64, 0.12)
    seal_decal = Decal(decals["aquila"], 0, seal[0] - 0.1, seal[0] + 0.1, 2, seal[2] - 0.06, seal[2] + 0.06, 1, -1)
    add("seal", "wax", superellipsoid(seal, (0.11, 0.05, 0.11), 0.6, 0.6), 10, 6, pw,
        lambda P, N, U, Vv, L: 0.012 * seal_decal(P, N) - 0.008 * bump(np.linalg.norm(L[:, [0, 2]], axis=1), 0.08,
                                                                      0.01))
    for k, dx in enumerate((-0.05, 0.05)):
        top = seal + V(dx, -0.05, -0.06)
        add(f"strip{k}", "parchment", tube([top, top + V(dx * 0.5, -0.05, -0.2), top + V(dx * 0.8, -0.09, -0.4)],
                                           0.048, ex=0.25, flat=0.2, hint=(1, 0, 0)), 4, 4, pw, kind="tube")
    return S


# --------------------------------------------------------------------------------------------
# the Godwyn-pattern boltgun: grip at the origin, barrel towards -Y, up +Z (the weapon frame)
# --------------------------------------------------------------------------------------------

def bolter(decals):
    S = []
    root = rigid("Root")

    def add(name, mat, fnloc, nu, nv, detail=None, kind="sphere", lod="both"):
        fn, local = fnloc
        S.append(Surf(name, mat, fn, nu, nv, kind, root, detail, lod, local=local))
    aquila = Decal(decals["aquila"], 1, -0.95, 0.05, 2, 0.08, 0.5, 0, 1)

    def receiver_detail(P, N, U, Vv, L):
        d = -0.008 * (bump(L[:, 1], -0.35, 0.008) + bump(L[:, 2], 0.12, 0.008))
        d += 0.015 * (aquila(P, N) + Decal(decals["aquila"], 1, 0.05, -0.95, 2, 0.08, 0.5, 0, -1)(P, N))
        return d
    add("receiver", "gun_casing", superellipsoid(V(0, -0.42, 0.27), (0.19, 0.92, 0.31), 0.2, 0.22), 10, 6,
        receiver_detail)
    add("receiver_top", "gun_casing", superellipsoid(V(0, -0.55, 0.58), (0.16, 0.64, 0.06), 0.2, 0.2), 8, 4,
        lambda P, N, U, Vv, L: -0.006 * slots(L[:, 1], 0.06, 0.02))
    add("shroud", "gun_casing", superellipsoid(V(0, -1.8, 0.31), (0.14, 0.52, 0.16), 0.2, 0.22), 10, 6,
        lambda P, N, U, Vv, L: -0.02 * slots(L[:, 1], 0.12, 0.06) * box_mask(L, (None, -0.4, -0.05),
                                                                                (None, 0.4, 0.08)))
    add("barrel_under", "metal", superellipsoid(V(0, -1.8, 0.12), (0.065, 0.5, 0.065), 0.9, 0.9), 8, 6)
    add("muzzle", "metal", superellipsoid(V(0, -2.4, 0.3), (0.17, 0.14, 0.2), 0.25, 0.25), 10, 6,
        lambda P, N, U, Vv, L: -0.03 * box_mask(L, (None, -0.08, -0.06), (None, 0.08, 0.06), 0.01) *
        (np.abs(L[:, 0]) > 0.12) * slots(L[:, 1], 0.07, 0.035))
    add("muzzle_bore", "gun_casing", superellipsoid(V(0, -2.54, 0.3), (0.07, 0.02, 0.07), 0.9, 0.9), 8, 4)
    add("sight", "metal", superellipsoid(V(0, -0.25, 0.69), (0.065, 0.17, 0.075), 0.25, 0.25), 8, 4)
    add("sight_front", "metal", superellipsoid(V(0, -2.08, 0.51), (0.03, 0.05, 0.08), 0.3, 0.3), 6, 4)
    add("ejection", "trim", superellipsoid(V(-0.19, -0.55, 0.37), (0.02, 0.19, 0.075), 0.3, 0.3), 6, 4)
    add("stock", "gun_casing", superellipsoid(V(0, 0.86, 0.28), (0.115, 0.52, 0.22), 0.25, 0.25), 8, 6,
        lambda P, N, U, Vv, L: -0.006 * bump(L[:, 2], 0.0, 0.008))
    add("butt", "metal", superellipsoid(V(0, 1.38, 0.24), (0.125, 0.05, 0.27), 0.3, 0.3), 8, 4,
        lambda P, N, U, Vv, L: -0.008 * slots(L[:, 2], 0.05, 0.02))
    add("grip", "gun_casing", tube([V(0, 0.02, 0.05), V(0, 0.2, -0.6)], (0.12, 0.1), ex=0.4, flat=0.7,
                                   hint=(1, 0, 0)), 8, 3,
        lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 60) > 0.3), kind="tube")
    add("guard", "metal", tube([V(0, -0.28, 0.0), V(0, -0.15, -0.22), V(0, -0.02, -0.22)], 0.035,
                               hint=(1, 0, 0)), 6, 4, kind="tube")
    add("magazine", "gun_casing", tube([V(0, -0.62, 0.05), V(0, -0.68, -0.35), V(0, -0.84, -0.7),
                                        V(0, -1.05, -0.95)], (0.16, 0.14), ex=0.35, flat=0.75, hint=(1, 0, 0)),
        6, 6, lambda P, N, U, Vv, L: -0.007 * (np.sin(Vv * 30) > 0.6), kind="tube")
    return S
