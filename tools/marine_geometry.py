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
HI_EDGE = float(os.environ.get("GOYS40K_MARINE_HI_EDGE", "0.0085"))   # sculpt resolution (units)
LOW_RES = float(os.environ.get("GOYS40K_MARINE_LOW_RES", "0.85"))     # game mesh resolution factor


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


def gouge_at(fnloc, u, v, angle_deg, length=0.24, n=3, spacing=0.05, width=0.008):
    """Claw marks: n parallel straight scrapes centred on the surface point (u, v), at angle_deg in
    its tangent plane.  Returns mask(P) -> 0..1."""
    fn = fnloc[0]
    c = fn(np.array([u]), np.array([v]))[0]
    tu = fn(np.array([u + 1e-3]), np.array([v]))[0] - fn(np.array([u - 1e-3]), np.array([v]))[0]
    tv = fn(np.array([u]), np.array([min(v + 1e-3, 0.999)]))[0] - fn(np.array([u]), np.array([max(v - 1e-3, 0.001)]))[0]
    tu, tv = unit(tu), unit(tv - tu * tv.dot(unit(tu)))
    a = math.radians(angle_deg)
    along, across = math.cos(a) * tu + math.sin(a) * tv, -math.sin(a) * tu + math.cos(a) * tv

    def mask(P):
        out = np.zeros(len(P))
        for k in range(n):
            ck = c + across * (k - (n - 1) / 2) * spacing + along * (k % 2) * 0.03
            t = (P - ck) @ along
            dist = np.linalg.norm(P - ck - np.outer(t, along), axis=1)
            half = length * (0.5 - 0.12 * abs(k - (n - 1) / 2))
            taper = np.clip(1 - np.abs(t) / half, 0, 1) ** 0.6
            out = np.maximum(out, bump(dist, 0, width * (0.6 + 0.6 * taper)) * taper)
        return out
    return mask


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
                 caps=True, size=1.0, local=None, high_material=None, group=None, paint=None):
        self.name, self.material, self.fn = name, material, fn
        self.group = group or name
        self.paint = paint          # paint(P, N, U, V, L) -> 0..1 mask of bare, scraped ceramite (gouges)
        self.paint_mask = None      # its values on the last sculpt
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
        UU = np.broadcast_to(U[None, :], (rows, cols)).ravel()
        VV = np.broadcast_to(Vs[:, None], (rows, cols)).ravel()
        if high:
            self.paint_mask = (self.paint(P, Nf, UU, VV, self.local(P)) if self.paint is not None
                               else np.zeros(len(P)))
        if high and self.detail is not None:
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
            if high:
                self.paint_mask = np.concatenate([self.paint_mask, [0.0, 0.0]])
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
# the Space Marine: Mk X Tacticus power armour, Ultramarines (after Space Marine 2)
# --------------------------------------------------------------------------------------------

def panel(N, axis, inner=0.9, depth=0.008, lip=0.006, width=0.018):
    """Hard-surface plate look from the surface normal: an inset panel line running parallel to the
    edge of the plate's face (where the normal turns `inner` away from `axis`) and a raised lip
    along the plate's bevel."""
    dot = N @ (np.asarray(axis, float) / np.linalg.norm(axis))
    return -depth * bump(dot, inner, width) + 0.35 * lip * bump(dot, 0.7, 0.07)


def marine(decals):
    """All surfaces of the marine.  decals: alpha arrays 'aquila', 'skull', 'chapter', 'arrow'.
    The joints are the base game infantry skeleton's; the bulk is armour around them: a small
    helmet sunk between huge pauldrons, a very broad chest, massive limbs.  Every plate gets a
    panel line, a raised lip and its own details (see panel())."""
    S = []

    def add(name, mat, fnloc, nu, nv, weight, detail=None, kind="sphere", lod="both", caps=True, group=None,
            paint=None):
        fn, local = fnloc
        S.append(Surf(name, mat, fn, nu, nv, kind, weight, detail, lod, caps, local=local, group=group, paint=paint))

    def with_gouges(detail, *masks, depth=0.014):
        """A detail function plus claw marks (and their paint mask)."""
        def m(P):
            out = np.zeros(len(P))
            for f in masks:
                out = np.maximum(out, f(P))
            return out

        def d(P, N, U, Vv, L):
            return (detail(P, N, U, Vv, L) if detail else 0.0) - depth * m(P)
        return d, lambda P, N, U, Vv, L: m(P)

    none = lambda P: np.zeros(len(P))  # noqa: E731
    FRONT, BACK, UP = V(0, -1, 0), V(0, 1, 0), V(0, 0, 1)

    # ---- helmet (Mk X) -----------------------------------------------------------------------------
    head = rigid("head")
    lens_c = [V(0.125 * s, -0.385, 6.665) for s in (1, -1)]

    def dome_detail(P, N, U, Vv, L):
        d = -0.006 * bump(L[:, 2], -0.06, 0.006) * (L[:, 1] > -0.05)                 # rear seam
        d += 0.012 * bump(np.abs(L[:, 0]), 0.0, 0.035) * (L[:, 2] > 0.02) * (L[:, 1] < 0.32)   # crest ridge
        d -= 0.006 * bump(np.abs(L[:, 0]), 0.12, 0.005) * (L[:, 2] > 0.12)          # edges of the stripe
        d -= 0.006 * bump(L[:, 2] + 0.35 * L[:, 1], -0.02, 0.006) * (np.abs(L[:, 0]) > 0.2)   # side panel lines
        return d
    add("helmet", "armour", superellipsoid(V(0, 0.08, 6.72), (0.31, 0.37, 0.34), 0.8, 0.9), 24, 16, head,
        dome_detail)

    def mask_detail(P, N, U, Vv, L):
        d = np.zeros(len(P))
        for k, c in enumerate(lens_c):
            q = P - c
            s = 1 if k == 0 else -1
            q = np.stack([q[:, 0], q[:, 1], q[:, 2] - 0.3 * s * q[:, 0]], 1)
            r = np.linalg.norm(q * [1, 0.6, 1.9], axis=1)
            d -= 0.03 * (1 - smooth(0.085, 0.11, r))
        d += 0.01 * bump(np.abs(L[:, 0]), 0.0, 0.02) * (L[:, 1] < -0.12) * (L[:, 2] > -0.08)   # nose ridge
        d -= 0.006 * bump(L[:, 2], -0.12, 0.007) * (L[:, 1] < 0)
        return d
    add("mask", "armour", superellipsoid(V(0, -0.19, 6.6), (0.26, 0.21, 0.24), 0.5, 0.48), 18, 12, head, mask_detail)
    for s in (1, -1):
        brot = look_rot((1, 0, 0.32 * s), (0, -0.4, 1))
        add(f"brow{s}", "armour", superellipsoid(V(0.125 * s, -0.37, 6.735), (0.145, 0.055, 0.032), 0.35, 0.45,
                                                 rot=brot), 10, 6, head)
        add(f"lens{s}", "lens", superellipsoid(lens_c[0 if s > 0 else 1], (0.085, 0.022, 0.04), 0.7, 0.7,
                                               rot=look_rot((1, 0, 0.3 * s), (0, -0.25, 1))), 12, 8, head)
        crot = look_rot((0.3 * s, -1, 0), (0, 0, 1))
        add(f"cheek{s}", "armour", superellipsoid(V(0.235 * s, -0.22, 6.5), (0.17, 0.09, 0.15), 0.4, 0.45, rot=crot),
            12, 8, head, lambda P, N, U, Vv, L: (-0.01 * slots(L[:, 2], 0.04, 0.018) *
                                                 box_mask(L, (-0.1, None, -0.08), (0.08, None, 0.08)) +
                                                 panel(N, crot[:, 1] * -1, 0.88, 0.006, 0.004)))
        add(f"vox{s}", "armour", superellipsoid(V(0.31 * s, 0.06, 6.62), (0.045, 0.14, 0.14), 0.35, 0.9,
                                                rot=look_rot((s, 0, 0), (0, 0, 1))), 12, 6, head,
            lambda P, N, U, Vv, L: -0.008 * (np.sin(np.linalg.norm(L[:, 1:], axis=1) * 140) > 0.2))
    jaw_rot = look_rot((1, 0, 0), (0, -0.55, 1))

    def jaw_detail(P, N, U, Vv, L):
        front = box_mask(L, (-0.12, None, -0.09), (0.12, -0.06, 0.07), 0.008)
        center = box_mask(L, (-0.035, None, -0.1), (0.035, -0.05, 0.08), 0.006)
        return (-0.02 * front * slots(L[:, 2] + 0.6 * np.abs(L[:, 0]), 0.032, 0.014) * (1 - center) - 0.01 * center +
                panel(N, jaw_rot[:, 1] * -1, 0.93, 0.005, 0.004))
    add("jaw", "armour", superellipsoid(V(0, -0.36, 6.44), (0.165, 0.14, 0.13), 0.45, 0.42, rot=jaw_rot), 16, 10,
        head, jaw_detail)
    add("neck", "joint", tube([V(0, 0.06, 5.95), V(0, 0.06, 6.45)], (0.36, 0.3), hint=(1, 0, 0), flat=0.95),
        14, 3, blend("back_mid", "head", V(0, 0, 6.0), V(0, 0, 6.45)),
        lambda P, N, U, Vv, L: -0.01 * (np.sin(P[:, 2] * 140) > 0.3), kind="tube", caps=False)
    add("collar", "armour", superellipsoid(V(0, 0.22, 6.28), (0.64, 0.45, 0.34), 0.45, 0.55), 20, 10,
        rigid("back_mid"), lambda P, N, U, Vv, L: (-0.007 * bump(L[:, 2], 0.14, 0.007) + panel(N, BACK, 0.9) +
                                                    0.008 * bump(np.abs(L[:, 0]), 0.0, 0.03) * (L[:, 2] > 0.1)))

    # ---- torso ----------------------------------------------------------------------------------------
    spine = rigid("back_mid")
    aquila = Decal(decals["aquila"], 0, -0.92, 0.92, 2, 5.3, 6.12, 1, -1)
    brot = look_rot((1, 0, 0), (0, 0.18, 1))
    breast = superellipsoid(V(0, -0.47, 5.6), (0.9, 0.28, 0.43), 0.26, 0.3, rot=brot)
    gouges = [gouge_at(breast, 0.25 + 0.06, 0.62, -30, length=0.2, spacing=0.04),
              gouge_at(breast, 0.25 - 0.09, 0.42, 55, length=0.16, spacing=0.035, n=2)]
    add("chest", "armour", superellipsoid(V(0, 0.04, 5.52), (1.02, 0.72, 0.68), 0.42, 0.48), 26, 14, spine,
        lambda P, N, U, Vv, L: (0.045 * aquila(P, N) - 0.008 * bump(L[:, 2], -0.4, 0.008) * (L[:, 1] < 0.2) +
                                panel(N, UP, 0.92, 0.007, 0.0)))

    def breast_detail(P, N, U, Vv, L):
        d = 0.045 * aquila(P, N) + panel(N, -brot[:, 1], 0.9, 0.009, 0.006)
        d -= 0.007 * bump(L[:, 0], 0.0, 0.007) * (L[:, 1] < 0) * (aquila(P, N) < 0.5)   # split between the halves
        d -= 0.006 * bump(L[:, 2], -0.25, 0.007) * (np.abs(L[:, 0]) > 0.3) * (L[:, 1] < 0)  # lower rib line
        return d
    d_b, p_b = with_gouges(breast_detail, *gouges)
    add("breastplate", "armour", breast, 30, 14, spine, d_b, paint=p_b)
    skull = Decal(decals["skull"], 0, -0.15, 0.15, 2, 5.56, 5.88, 1, -1)
    add("chest_skull", "trim", superellipsoid(V(0, -0.8, 5.72), (0.13, 0.08, 0.15), 0.7, 0.7), 12, 8, spine,
        lambda P, N, U, Vv, L: 0.025 * skull(P, N))

    def lower_detail(P, N, U, Vv, L):
        vent = box_mask(np.abs(L), (0.32, None, None), (0.72, None, 0.16), 0.01) * (L[:, 1] < -0.25) * (L[:, 2] > -0.12)
        d = -0.025 * vent * slots(L[:, 2] - 0.45 * np.abs(L[:, 0]), 0.055, 0.026)
        return d - 0.008 * bump(L[:, 2], -0.18, 0.007) * (L[:, 1] < 0) + panel(N, FRONT, 0.9, 0.006, 0.005)
    add("lower_torso", "armour", superellipsoid(V(0, 0.06, 4.92), (0.84, 0.62, 0.5), 0.45, 0.5), 20, 10,
        blend("Hip", "back_mid", V(0, 0, 4.5), V(0, 0, 5.2), 0.6), lower_detail)
    abw = blend("Hip", "back_mid", V(0, 0, 4.3), V(0, 0, 4.9), 0.9)
    for k, z in enumerate((4.48, 4.62, 4.76)):          # segmented abdominal plates
        add(f"abplate{k}", "armour", superellipsoid(V(0, -0.53 - 0.01 * k, z), (0.36 - 0.03 * k, 0.1, 0.075),
                                                    0.3, 0.4), 12, 6, abw,
            lambda P, N, U, Vv, L: panel(N, FRONT, 0.94, 0.005, 0.004))
    add("abdomen", "joint", tube([V(0, 0.05, 4.28), V(0, 0.05, 4.92)], 0.62, flat=0.74, hint=(1, 0, 0)), 20, 3,
        blend("Hip", "back_mid", V(0, 0, 4.3), V(0, 0, 4.95), 0.9), kind="tube", caps=False, lod="low")
    for k in range(32):
        a = 2 * math.pi * k / 32
        base = V(0.62 * math.cos(a), 0.05 + 0.46 * math.sin(a), 0)
        add(f"fibre{k}", "joint", tube([base + V(0, 0, 4.28), base * [1.06, 1.06, 0] + V(0, 0.003, 4.6),
                                        base + V(0, 0, 4.92)], 0.044, hint=(0, 0, 1)), 8, 4, spine,
            lambda P, N, U, Vv, L: -0.004 * (np.sin(P[:, 2] * 90) > 0.4), kind="tube", lod="high", group="abdomen")

    # belt, buckle, hip skull, pouches, grenades, tabard, pelvis plates
    hipw = rigid("Hip")

    def belt_detail(P, N, U, Vv, L):
        stitch = (bump(Vv, 0.18, 0.04) + bump(Vv, 0.82, 0.04)) * slots(U, 1 / 160, 1 / 420)
        return -0.006 * (bump(P[:, 2], 4.11, 0.006) + bump(P[:, 2], 4.31, 0.006)) - 0.003 * stitch
    add("belt", "leather", tube([V(0, 0.04, 4.08), V(0, 0.04, 4.34)], 0.76, ex=0.85, flat=0.73, hint=(1, 0, 0)),
        24, 2, hipw, belt_detail, kind="tube")
    bskull = Decal(decals["skull"], 0, -0.17, 0.17, 2, 4.06, 4.38, 1, -1)
    add("buckle", "trim", superellipsoid(V(0, -0.58, 4.21), (0.2, 0.07, 0.16), 0.35, 0.4), 12, 8, hipw,
        lambda P, N, U, Vv, L: 0.03 * bskull(P, N) - 0.006 * bump(np.abs(L[:, 0]), 0.16, 0.006))
    hskull = Decal(decals["skull"], 0, 0.5, 0.76, 2, 4.06, 4.34, 1, -1)
    add("hipskull", "trim", superellipsoid(V(0.63, -0.42, 4.2), (0.12, 0.06, 0.12), 0.6, 0.6), 10, 6, hipw,
        lambda P, N, U, Vv, L: 0.02 * hskull(P, N))
    for s in (1, -1):
        pc = V(0.45 * s, 0.6, 4.1)
        add(f"pouch{s}", "leather", superellipsoid(pc, (0.19, 0.11, 0.17), 0.3, 0.3), 10, 6, hipw,
            lambda P, N, U, Vv, L: -0.004 * slots(L[:, 0], 0.02, 0.006) * bump(L[:, 2], -0.12, 0.01))
        add(f"flap{s}", "leather", superellipsoid(pc + V(0, 0.03, 0.08), (0.2, 0.12, 0.08), 0.3, 0.3), 10, 6, hipw,
            lambda P, N, U, Vv, L: -0.004 * bump(L[:, 2], -0.05, 0.006))
        add(f"grenade{s}", "metal", tube([V(0.74 * s, -0.12, 3.98), V(0.74 * s, -0.12, 4.3)], 0.075, hint=(1, 0, 0)),
            10, 2, hipw, lambda P, N, U, Vv, L: -0.006 * (np.sin(P[:, 2] * 110) > 0.5), kind="tube")
    tab = [V(0, -0.62, 4.12), V(0.01, -0.66, 3.6), V(0.03, -0.64, 3.1), V(0.04, -0.6, 2.82)]

    def tabard_detail(P, N, U, Vv, L):
        folds = 0.008 * np.sin(P[:, 0] * 38 + P[:, 2] * 4) + 0.004 * np.sin(P[:, 0] * 95)
        weave = 0.0012 * np.sin(P[:, 0] * 900) * np.sin(P[:, 2] * 900)
        fringe = -0.012 * (Vv > 0.94) * slots(P[:, 0], 0.025, 0.012)
        return folds + weave + fringe - 0.004 * bump(P[:, 2], 3.95, 0.01)
    add("tabard", "cloth", tube(tab, (0.22, 0.2), ex=0.15, flat=0.1, hint=(1, 0, 0)), 10, 8, hipw, tabard_detail,
        kind="tube")
    add("pelvis", "armour", superellipsoid(V(0, 0.06, 3.9), (0.7, 0.5, 0.38), 0.5, 0.6), 18, 8, hipw)
    add("groin", "armour", superellipsoid(V(0, -0.47, 3.83), (0.3, 0.1, 0.22), 0.3, 0.4), 10, 6, hipw,
        lambda P, N, U, Vv, L: panel(N, FRONT, 0.92, 0.006, 0.005))
    add("rearplate", "armour", superellipsoid(V(0, 0.52, 3.92), (0.55, 0.12, 0.3), 0.3, 0.45), 12, 6, hipw,
        lambda P, N, U, Vv, L: panel(N, BACK, 0.92, 0.006, 0.005))

    # ---- backpack ---------------------------------------------------------------------------------------
    def pack_detail(P, N, U, Vv, L):
        d = -0.009 * (bump(L[:, 2], 0.25, 0.007) + bump(L[:, 2], -0.45, 0.007))
        vent = box_mask(L, (-0.34, 0.25, -0.38), (0.34, None, 0.12), 0.012)
        d -= 0.03 * vent * slots(L[:, 2], 0.05, 0.024)
        d += panel(N, BACK, 0.94, 0.007, 0.005)
        return d + rivets(P, [V(0.62 * s, 1.22, z) for s in (1, -1) for z in (5.1, 6.05)], 0.024, 0.014)
    add("backpack", "armour", superellipsoid(V(0, 0.86, 5.62), (0.8, 0.38, 0.8), 0.28, 0.32), 20, 12, spine,
        pack_detail)
    add("pack_cowl", "armour", superellipsoid(V(0, 0.78, 6.36), (0.6, 0.32, 0.16), 0.35, 0.45), 16, 6, spine,
        lambda P, N, U, Vv, L: panel(N, UP, 0.92, 0.006, 0.004))
    for s in (1, -1):
        tc = V(0.5 * s, 0.98, 6.22)
        add(f"thruster{s}", "armour", superellipsoid(tc, (0.33, 0.3, 0.37), 0.85, 0.9), 20, 12, spine,
            lambda P, N, U, Vv, L: (-0.016 * slots(L[:, 2], 0.05, 0.024) * box_mask(L, (-0.22, 0.12, -0.25),
                                                                                     (0.22, None, 0.12)) +
                                    0.006 * bump(L[:, 2], -0.28, 0.01)))
        add(f"thrusterring{s}", "metal", tube([tc + V(0, 0.2, -0.05), tc + V(0, 0.32, -0.08)], 0.2, hint=(1, 0, 0)),
            16, 1, spine, lambda P, N, U, Vv, L: -0.006 * (np.sin(U * 2 * np.pi * 24) > 0.5), kind="tube", caps=False)
        add(f"exhaust{s}", "metal", tube([V(0.17 * s, 0.98, 6.3), V(0.18 * s, 1.02, 6.78)], (0.1, 0.09),
                                         hint=(1, 0, 0)), 12, 2, spine,
            lambda P, N, U, Vv, L: -0.007 * (np.sin(Vv * 40) > 0.55), kind="tube")
        for k, dz in enumerate((0.0, 0.18)):
            add(f"cable{s}{k}", "joint", tube([V(0.58 * s, 0.7, 5.0 - dz), V(0.72 * s, 0.5, 4.7 - dz),
                                               V(0.62 * s, 0.28, 4.45 - dz * 0.4)], 0.05, hint=(0, 0, 1)), 6, 4, spine,
                lambda P, N, U, Vv, L: -0.005 * (np.sin(Vv * 80) > 0.3), kind="tube")

    # ---- arms ---------------------------------------------------------------------------------------------
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"
        arm, fore, hand = B(side + "Arm"), B(side + "ForeArm"), B(side + "Hand")
        hnode = B(side + "_Hand_node")
        pw = mix(**{side + "Arm": 0.8, side + "Shoulder": 0.2})

        # pauldron: a tall bell over the shoulder, panelled face, rivets, braided gold rim at its edge
        zt = unit(V(0.35 * s, 0, 1))
        rot = look_rot((s, 0, 0), zt)
        c = arm + V(0.34 * s, 0.03, -0.06)
        dome = superellipsoid(c, (0.75, 0.65, 0.92), 0.6, 0.78, rot=rot, lower=0.12)
        icon = (Decal(decals["chapter"], 1, 0.44, -0.44, 2, 5.78, 6.62, 0, 1) if s > 0 else
                Decal(decals["arrow"], 1, -0.28, 0.28, 2, 5.9, 6.46, 0, -1))
        gouge = gouge_at(dome, 0.5, 0.75, 40 * s) if s > 0 else gouge_at(dome, 0.62, 0.68, -25, length=0.18)
        rim_c = c - zt * 0.035
        studs = ring_points(rim_c + zt * 0.17, rot[:, 0], rot[:, 1], 0.7, 14, phase=0.2)
        outward = rot[:, 0]
        d_p, p_p = with_gouges(lambda P, N, U, Vv, L, icon=icon, studs=studs, outward=outward: (
            0.012 * icon(P, N) + panel(N, outward, 0.8, 0.008, 0.006) + rivets(P, studs, 0.028, 0.02) -
            0.006 * bump(L[:, 2], 0.62, 0.012)), gouge)
        add(side + "pauldron", "armour", dome, 32, 18, pw, d_p, paint=p_p)

        def rim_detail(P, N, U, Vv, L):
            ang = np.arctan2(L[:, 1], L[:, 0])
            braid = np.sin(ang * 64 + np.abs(L[:, 2]) * 70) * (np.abs(L[:, 2]) < 0.09)
            return 0.008 * braid - 0.006 * bump(np.abs(L[:, 2]), 0.11, 0.008)
        add(side + "pauldron_rim", "trim", superellipsoid(rim_c, (0.8, 0.7, 0.13), 0.25, 0.78, rot=rot), 36, 6,
            pw, rim_detail)

        # upper arm (two overlapping bands), elbow, forearm, gauntlet
        d = unit(fore - arm)
        add(side + "upperarm", "joint", tube([arm, fore], (0.25, 0.23)), 12, 3, rigid(side + "Arm"),
            lambda P, N, U, Vv, L: -0.007 * (np.sin(Vv * 60) > 0.3), kind="tube")
        for k, (a0, a1, r0) in enumerate(((0.38, 0.62, 0.3), (0.58, 0.88, 0.315))):
            add(f"{side}rerebrace{k}", "armour", tube([arm + (fore - arm) * a0, arm + (fore - arm) * a1], (r0, r0 - 0.02),
                                                     ex=0.8, profile=lambda t, a: 1 + 0.05 * bump(t, 0.1, 0.08)), 14, 3,
                rigid(side + "Arm"), lambda P, N, U, Vv, L: -0.007 * bump(Vv, 0.2, 0.03), kind="tube")
        add(side + "elbow", "joint", superellipsoid(fore, (0.27, 0.27, 0.27), 1, 1), 12, 6,
            mix(**{side + "Arm": 0.5, side + "ForeArm": 0.5}), lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 40) > 0.3))
        add(side + "elbowcop", "armour", superellipsoid(fore + V(0, 0.17, 0.06), (0.21, 0.15, 0.19), 0.5, 0.55),
            12, 8, rigid(side + "ForeArm"), lambda P, N, U, Vv, L: panel(N, BACK, 0.88, 0.006, 0.005))
        d2 = unit(hand - fore)
        vam = tube([fore + d2 * 0.1, hand - d2 * 0.04], (0.37, 0.31), ex=0.7,
                   profile=lambda t, a: 1 + 0.06 * np.sin(np.pi * t))
        vg = (gouge_at(vam, 0.25, 0.5, 70, length=0.2, spacing=0.045) if s < 0 else
              gouge_at(vam, 0.7, 0.45, -50, length=0.16, spacing=0.04, n=2))
        d_v, p_v = with_gouges(lambda P, N, U, Vv, L: -0.008 * (bump(Vv, 0.88, 0.015) + bump(Vv, 0.12, 0.015)) -
                               0.006 * bump(Vv, 0.5, 0.01), vg)
        add(side + "vambrace", "armour", vam, 16, 5, blend(side + "ForeArm", side + "ForeArmRoll", fore, hand, 0.8),
            d_v, kind="tube", paint=p_v)
        out = unit(np.cross(d2, V(0, -1, 0))) * s
        vrot = look_rot(d2, out + V(0, 0, 0.6))
        add(side + "vamplate", "armour", superellipsoid(fore * 0.5 + hand * 0.5 + out * 0.25 + V(0, 0, 0.14),
                                                        (0.3, 0.17, 0.07), 0.35, 0.45, rot=vrot), 12, 6,
            rigid(side + "ForeArm"), lambda P, N, U, Vv, L, vrot=vrot: panel(N, vrot[:, 2], 0.9, 0.006, 0.005) +
            rivets(P, [fore * 0.5 + hand * 0.5 + out * 0.25 + V(0, 0, 0.14) + vrot @ V(x, 0, 0.065)
                       for x in (-0.22, 0.22)], 0.022, 0.012))
        if s > 0:   # wrist device with a red light
            dc = fore * 0.35 + hand * 0.65 + V(0, -0.3, 0.05)
            add("wristbox", "joint", superellipsoid(dc, (0.12, 0.06, 0.05), 0.3, 0.3, rot=look_rot(d2, V(0, 0, 1))),
                8, 4, rigid(side + "ForeArm"))
            add("wristlight", "lens", superellipsoid(dc + V(0, -0.055, 0.0), (0.04, 0.012, 0.018), 0.5, 0.5,
                                                     rot=look_rot(d2, V(0, 0, 1))), 6, 4, rigid(side + "ForeArm"))
        add(side + "cuff", "joint", tube([hand - d2 * 0.1, hand + d2 * 0.02], 0.3, ex=0.7), 12, 1,
            rigid(side + "Hand"), lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 30) > 0.3), kind="tube")
        g = unit(hnode - hand)
        grot = look_rot(g, V(0, -1, 0) + V(0, 0, 0.4))
        add(side + "gauntlet", "armour", superellipsoid(hand + g * 0.26, (0.32, 0.24, 0.21), 0.42, 0.48, rot=grot),
            16, 10, rigid(side + "Hand"), lambda P, N, U, Vv, L, grot=grot: (-0.008 * bump(L[:, 0], 0.1, 0.008) +
                                                                              panel(N, grot[:, 2], 0.9, 0.006, 0.004)))
        for k in range(4):
            off = (k - 1.5) * 0.105
            add(f"{side}knuckle{k}", "armour", superellipsoid(hand + g * 0.5 + grot @ V(0, off, 0.12),
                                                              (0.075, 0.05, 0.05), 0.45, 0.45, rot=grot), 8, 6,
                rigid(side + "Hand"), lod="high", group=side + "gauntlet")
            add(f"{side}finger{k}", "joint", tube([hand + g * 0.42 + grot @ V(0.0, off, -0.05),
                                                   hand + g * 0.56 + grot @ V(0.0, off, -0.14)], 0.045, hint=(0, 0, 1)),
                6, 2, rigid(side + "Hand"), kind="tube", lod="high", group=side + "gauntlet")

        # ---- legs
        upleg, leg, foot, toe = B(side + "UpLeg"), B(side + "Leg"), B(side + "Foot"), B(side + "ToeBase")
        add(side + "hipjoint", "joint", superellipsoid(upleg, (0.38, 0.38, 0.38), 1, 1), 12, 6,
            mix(**{"Hip": 0.5, side + "UpLeg": 0.5}), lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 40) > 0.3))
        t_axis = unit(leg - upleg)
        add(side + "thigh", "armour", tube([upleg + V(0, 0, 0.06), leg + V(0, 0, 0.1)], (0.54, 0.42), ex=0.72,
                                           profile=lambda t, a: 1 + 0.1 * np.sin(np.pi * t)), 18, 5,
            rigid(side + "UpLeg"), lambda P, N, U, Vv, L: -0.007 * (bump(Vv, 0.2, 0.012) + bump(Vv, 0.75, 0.012)),
            kind="tube")
        trot = look_rot((1, 0, 0), -t_axis)
        tp = superellipsoid(upleg + (leg - upleg) * 0.42 + V(0.02 * s, -0.47, 0), (0.36, 0.13, 0.54), 0.32, 0.5,
                            rot=trot)
        tg = gouge_at(tp, 0.25, 0.55, 20, length=0.26) if s < 0 else none
        d_t, p_t = with_gouges(lambda P, N, U, Vv, L, trot=trot: (0.012 * bump(L[:, 0], 0.0, 0.03) * (L[:, 1] < 0) +
                                                                   panel(N, -trot[:, 1], 0.88, 0.008, 0.006)), tg)
        add(side + "thighplate", "armour", tp, 16, 12, rigid(side + "UpLeg"), d_t, paint=p_t)
        srot = look_rot((0, 1, 0), -t_axis)
        add(side + "thighside", "armour", superellipsoid(upleg + (leg - upleg) * 0.4 + V(0.46 * s, 0.02, 0),
                                                         (0.34, 0.12, 0.5), 0.32, 0.5,
                                                         rot=look_rot((0, 1, 0), -t_axis) @ np.diag([1, 1, 1])
                                                         if s > 0 else srot), 14, 10, rigid(side + "UpLeg"),
            lambda P, N, U, Vv, L, s=s: panel(N, V(s, 0, 0), 0.88, 0.007, 0.005))
        add(side + "tasset", "armour", superellipsoid(V(0.84 * s, 0.04, 3.8), (0.11, 0.42, 0.42), 0.3, 0.45), 12, 8,
            mix(**{"Hip": 0.5, side + "UpLeg": 0.5}),
            lambda P, N, U, Vv, L, s=s: -0.007 * bump(L[:, 2], -0.26, 0.008) + panel(N, V(s, 0, 0), 0.9, 0.007, 0.005))
        add(side + "knee", "joint", superellipsoid(leg, (0.34, 0.34, 0.34), 1, 1), 12, 6,
            mix(**{side + "UpLeg": 0.4, side + "Leg": 0.6}), lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 40) > 0.3))
        kp = leg + V(0.01 * s, -0.39, 0.06)
        kicon = Decal(decals["chapter"], 0, kp[0] - 0.3, kp[0] + 0.3, 2, kp[2] - 0.3, kp[2] + 0.3, 1, -1)
        add(side + "kneepad", "armour", superellipsoid(kp, (0.41, 0.22, 0.47), 0.5, 0.52), 18, 14, rigid(side + "Leg"),
            lambda P, N, U, Vv, L, ki=(kicon if s > 0 else None): (
                (0.01 * ki(P, N) if ki is not None else 0.012 * bump(L[:, 0], 0.0, 0.04) * (L[:, 1] < 0)) +
                panel(N, FRONT, 0.86, 0.009, 0.007) +
                rivets(P, [kp + V(0.3 * math.cos(a), -0.12, 0.36 * math.sin(a)) for a in (0.5, 2.6, 3.7, 5.7)],
                       0.026, 0.016)))
        add(side + "greave", "armour", tube([leg - V(0, 0, 0.14), foot + V(0, 0, 0.08)], (0.45, 0.5), ex=0.55,
                                            profile=lambda t, a: 1 + 0.08 * np.sin(np.pi * t)), 18, 5,
            rigid(side + "Leg"), lambda P, N, U, Vv, L: -0.007 * (bump(Vv, 0.85, 0.015) + bump(Vv, 0.15, 0.015)),
            kind="tube")
        shrot = look_rot((1, 0, 0), leg - foot)
        add(side + "shinplate", "armour", superellipsoid(leg * 0.55 + foot * 0.45 + V(0, -0.45, 0.05),
                                                         (0.27, 0.11, 0.5), 0.32, 0.5, rot=shrot), 14, 10,
            rigid(side + "Leg"), lambda P, N, U, Vv, L, shrot=shrot: (0.012 * bump(L[:, 0], 0.0, 0.03) * (L[:, 1] < 0) +
                                                                       panel(N, -shrot[:, 1], 0.88, 0.007, 0.005)))
        add(side + "calf", "armour", superellipsoid(leg * 0.55 + foot * 0.45 + V(0, 0.42, 0.1), (0.3, 0.12, 0.45),
                                                    0.35, 0.5, rot=shrot), 12, 8, rigid(side + "Leg"),
            lambda P, N, U, Vv, L: -0.01 * slots(L[:, 2], 0.08, 0.03) * (L[:, 1] > 0.02))
        f = unit(V(toe[0] - foot[0], toe[1] - foot[1], 0))
        heel, tip = foot - f * 0.36 + V(0, 0, -0.2), foot + f * 0.92 + V(0, 0, -0.3)
        brot = look_rot(f, V(0, 0, 1))
        bc = (heel + tip) / 2 + V(0, 0, 0.03)
        bw = blend(side + "Foot", side + "ToeBase", heel, tip, 0.5)
        add(side + "boot", "armour", superellipsoid(bc, (0.86, 0.43, 0.36), 0.38, 0.42, rot=brot), 18, 10, bw,
            lambda P, N, U, Vv, L: (-0.008 * (bump(L[:, 0], 0.2, 0.008) + bump(L[:, 0], 0.42, 0.008)) * (L[:, 2] > -0.05) +
                                    panel(N, UP, 0.93, 0.006, 0.004)))
        for k, (dx, h) in enumerate(((0.42, 0.12), (0.62, 0.06))):     # layered toe plates
            add(f"{side}toecap{k}", "armour", superellipsoid(bc + brot @ V(dx, 0, h), (0.36 - 0.08 * k, 0.4 - 0.03 * k,
                                                                                     0.2 - 0.04 * k), 0.42, 0.5, rot=brot),
                12, 8, bw, lambda P, N, U, Vv, L: panel(N, UP, 0.9, 0.006, 0.005))
        add(side + "sole", "joint", superellipsoid(bc + V(0, 0, -0.25), (0.88, 0.45, 0.08), 0.25, 0.4, rot=brot), 14, 4,
            bw, lambda P, N, U, Vv, L: -0.01 * slots(L[:, 0], 0.08, 0.035) * (L[:, 2] < -0.04))
        add(side + "ankle", "armour", superellipsoid(foot + V(0, 0, 0.06), (0.5, 0.5, 0.27), 0.5, 0.6), 16, 6,
            rigid(side + "Foot"), lambda P, N, U, Vv, L: -0.007 * bump(L[:, 2], 0.0, 0.01))

    # ---- purity seal on the right pauldron
    pw = mix(RightArm=0.8, RightShoulder=0.2)
    seal = B("RightArm") + V(-0.34, -0.66, 0.2)
    seal_decal = Decal(decals["aquila"], 0, seal[0] - 0.1, seal[0] + 0.1, 2, seal[2] - 0.05, seal[2] + 0.05, 1, -1)
    add("seal", "wax", superellipsoid(seal, (0.12, 0.05, 0.12), 0.6, 0.6), 12, 8, pw,
        lambda P, N, U, Vv, L: 0.012 * seal_decal(P, N) - 0.008 * bump(np.linalg.norm(L[:, [0, 2]], axis=1), 0.09,
                                                                      0.01) + 0.004 * np.sin(np.arctan2(L[:, 2], L[:, 0]) * 14) *
        (np.linalg.norm(L[:, [0, 2]], axis=1) > 0.1))
    for k, dx in enumerate((-0.05, 0.05)):
        top = seal + V(dx, -0.05, -0.07)
        add(f"strip{k}", "parchment", tube([top, top + V(dx * 0.5, -0.05, -0.22), top + V(dx * 0.8, -0.09, -0.45)],
                                           0.05, ex=0.25, flat=0.2, hint=(1, 0, 0)), 4, 6, pw,
            lambda P, N, U, Vv, L: 0.003 * np.sin(P[:, 2] * 60), kind="tube")
    return S


# --------------------------------------------------------------------------------------------
# the bolt rifle (Mk X pattern): grip at the origin, barrel towards -Y, up +Z (the weapon frame)
# --------------------------------------------------------------------------------------------

def bolter(decals):
    S = []
    root = rigid("Root")

    def add(name, mat, fnloc, nu, nv, detail=None, kind="sphere", lod="both"):
        fn, local = fnloc
        S.append(Surf(name, mat, fn, nu, nv, kind, root, detail, lod, local=local))

    def receiver_detail(P, N, U, Vv, L):
        d = -0.008 * (bump(L[:, 1], -0.4, 0.008) + bump(L[:, 2], 0.12, 0.008) + bump(L[:, 1], 0.45, 0.008))
        side = box_mask(np.abs(L), (None, None, None), (None, 0.7, 0.2), 0.01)
        return d - 0.01 * side * slots(L[:, 1], 0.18, 0.05) * (np.abs(L[:, 0]) > 0.17)
    add("receiver", "gun_casing", superellipsoid(V(0, -0.3, 0.27), (0.2, 1.0, 0.32), 0.18, 0.2), 10, 6,
        receiver_detail)
    add("rail", "gun_casing", superellipsoid(V(0, -0.45, 0.62), (0.1, 0.8, 0.05), 0.2, 0.2), 8, 4,
        lambda P, N, U, Vv, L: -0.008 * slots(L[:, 1], 0.06, 0.025))
    add("scope", "metal", tube([V(0, 0.05, 0.82), V(0, -0.75, 0.82)], 0.11, hint=(1, 0, 0)), 14, 3,
        lambda P, N, U, Vv, L: -0.007 * (bump(Vv, 0.15, 0.03) + bump(Vv, 0.85, 0.03)), kind="tube")
    add("scope_mount", "gun_casing", superellipsoid(V(0, -0.35, 0.7), (0.07, 0.26, 0.07), 0.3, 0.3), 6, 4)
    add("scope_lens", "lens", superellipsoid(V(0, -0.76, 0.82), (0.085, 0.01, 0.085), 0.9, 0.9), 10, 4)
    add("shroud", "gun_casing", superellipsoid(V(0, -1.85, 0.3), (0.15, 0.58, 0.17), 0.2, 0.22), 10, 6,
        lambda P, N, U, Vv, L: -0.02 * slots(L[:, 1], 0.13, 0.065) * box_mask(L, (None, -0.45, -0.06),
                                                                                (None, 0.45, 0.09)))
    add("barrel", "metal", tube([V(0, -2.3, 0.3), V(0, -2.75, 0.3)], 0.085, hint=(1, 0, 0)), 12, 2, kind="tube")
    add("muzzle", "metal", superellipsoid(V(0, -2.78, 0.3), (0.13, 0.12, 0.14), 0.3, 0.3), 10, 6,
        lambda P, N, U, Vv, L: -0.025 * box_mask(L, (None, -0.07, -0.05), (None, 0.07, 0.05), 0.01) *
        (np.abs(L[:, 0]) > 0.09) * slots(L[:, 1], 0.06, 0.03))
    add("bore", "gun_casing", superellipsoid(V(0, -2.9, 0.3), (0.06, 0.02, 0.06), 0.9, 0.9), 8, 4)
    add("light", "metal", tube([V(0.17, -1.5, 0.22), V(0.17, -1.85, 0.22)], 0.06, hint=(0, 0, 1)), 10, 2,
        kind="tube")
    add("ejection", "metal", superellipsoid(V(-0.205, -0.5, 0.36), (0.02, 0.2, 0.08), 0.3, 0.3), 6, 4)
    add("stock", "gun_casing", superellipsoid(V(0, 0.95, 0.27), (0.11, 0.48, 0.23), 0.25, 0.25), 8, 6,
        lambda P, N, U, Vv, L: -0.02 * box_mask(L, (None, -0.3, -0.12), (None, 0.3, 0.1), 0.012))
    add("butt", "gun_casing", superellipsoid(V(0, 1.44, 0.22), (0.12, 0.06, 0.3), 0.3, 0.3), 8, 4,
        lambda P, N, U, Vv, L: -0.008 * slots(L[:, 2], 0.05, 0.02))
    add("grip", "gun_casing", tube([V(0, 0.08, 0.05), V(0, 0.26, -0.62)], (0.12, 0.1), ex=0.4, flat=0.75,
                                   hint=(1, 0, 0)), 8, 3,
        lambda P, N, U, Vv, L: -0.006 * (np.sin(Vv * 60) > 0.3), kind="tube")
    add("guard", "metal", tube([V(0, -0.26, 0.0), V(0, -0.13, -0.24), V(0, 0.04, -0.24)], 0.035, hint=(1, 0, 0)),
        6, 4, kind="tube")
    add("magazine", "gun_casing", tube([V(0, -0.72, 0.05), V(0, -0.86, -0.45), V(0, -1.02, -0.9)], (0.17, 0.15),
                                       ex=0.3, flat=0.7, hint=(1, 0, 0)), 6, 5,
        lambda P, N, U, Vv, L: -0.008 * (np.sin(Vv * 36) > 0.6), kind="tube")
    add("foregrip", "gun_casing", tube([V(0, -1.45, 0.08), V(0, -1.5, -0.32)], (0.07, 0.06), ex=0.6, hint=(1, 0, 0)),
        6, 2, kind="tube")
    return S
