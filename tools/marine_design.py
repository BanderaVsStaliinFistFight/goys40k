"""The Space Marine unit model's design (used by tools/build_marine_model.py).

A Primaris Space Marine in Mk X Tacticus armour, Ultramarines, after Space Marine 2 artwork.
Every part is a signed distance field (tools/marine_geometry.py has the modelling library, the
meshing and the skin weights): anatomical forms carry armour plates with a real thickness and
45 degree chamfered edges, layered with visible seams; panel lines, vents and slits are cut,
borders, ridges, rivets and relief decals raised.

Blender coordinates: Z up, the marine faces -Y, his left is +X.  The armour is fitted around the
bind pose of the base game's infantry skeleton (tools/data/infantry_skeleton.json); the limbs are
designed on the left and mirrored.  In the limb frames z runs down the bone and +y is the front.

Proportions (measured on the reference): the helmet sunk to the eyes in a high collar; the
pauldrons about 1.7 times the helmet's height, covering the upper arms; a broad chest over a
narrower waist; armoured limbs, big vambraces and fists.
"""

import math

import numpy as np

from marine_geometry import (B, C, F32, V, Decal, Part, _len, absx, around, blend, bump, claws, cmax, cmin, cut,
                             euler, frame, inter, mirror, mirror_box, mix, nearest, no_paint, plane, plate, raise_,
                             rep, rigid, sd_box, sd_box2, sd_capsule, sd_radial, sd_sphere, sd_superq, sd_torus,
                             sd_tube, slab, smax, smin, smooth, superellipse, union, unit)

# --------------------------------------------------------------------------------------------
# the stance space: the arms hang well below the bind pose's in the base game's stances, so the
# pauldrons are designed with the upper arm lowered by STANCE degrees about the shoulder joint
# and turned back into the bind pose (they follow the arm)
# --------------------------------------------------------------------------------------------

STANCE = 40.0
_A = B("LeftArm")


def _ry(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


STANCE_R = _ry(STANCE)


def to_stance(P, s=1):
    """Bind pose points in the stance space of the left (s = 1) or right (s = -1) arm, mirrored onto
    the left."""
    Q = mirror(P, s)
    return ((Q - _A.astype(F32)) @ STANCE_R.T.astype(F32) + _A.astype(F32)).astype(F32)


def from_stance(Ps, s=1):
    Q = (np.asarray(Ps, float) - _A) @ STANCE_R + _A
    return Q * [s, 1, 1]


# --------------------------------------------------------------------------------------------
# proportions and decal placements (the build paints with the same projections)
# --------------------------------------------------------------------------------------------

HELMET_SCALE, HELMET_PIVOT = 1.3, V(0, 0.02, 6.6)


def _hw(p):
    """A point of the helmet's design space in the world."""
    return HELMET_PIVOT + (np.asarray(p, float) - HELMET_PIVOT) * HELMET_SCALE


STRIPE_RED, STRIPE_WHITE = 0.1 * HELMET_SCALE, 0.15 * HELMET_SCALE          # crest stripe half widths
STRIPE_TOP, STRIPE_BACK = _hw((0, 0.43, 6.79))[2], _hw((0, 0.43, 6.79))[1]  # where it starts, ends
AQUILA = (0, -0.86, 0.86, 2, 5.37, 6.15, 1, -1)               # the winged skull of the breastplate

PAULDRON_C = V(0.97, 0.12, 5.76)                               # pauldron centre (stance space, left)
PAULDRON_F = frame(PAULDRON_C, (0.15, 0, 1), (1, 0, 0))        # its frame (local +y: back)
PAULDRON_R, PAULDRON_N = (0.6, 0.7, 0.76), 2.3
PAULDRON_FRONT = (unit((-0.92, -0.26, 0.3)), 0.37)             # its inner front edge: normal, offset
PAULDRON_BOTTOM = (unit((0, 0.35, -1)), 0.5)                   # its lower edge, rising towards the back
_pc = PAULDRON_F.world((0.64, 0.02, -0.1))                     # centre of its outer face (stance space)
CHAPTER_PAULDRON = (1, _pc[1] + 0.32, _pc[1] - 0.32, 2, _pc[2] - 0.32, _pc[2] + 0.32, 0, 1)
_ps = PAULDRON_F.world((0.6, -0.12, 0.16))                     # the veteran's skull and star (right)
STAR_PAULDRON = (1, _ps[1] - 0.36, _ps[1] + 0.36, 2, _ps[2] - 0.36, _ps[2] + 0.36, 0, -1)
_K, _Af = B("LeftLeg"), B("LeftFoot")
KNEE_FRAME = frame(_K, _Af - _K, (1, 0, 0))
KNEE_C = V(0.0, 0.38, 0.02)                                    # kneepad centre in the shin frame
_kw = KNEE_FRAME.world(KNEE_C)
CHAPTER_KNEE = (0, _kw[0] - 0.28, _kw[0] + 0.28, 2, _kw[2] - 0.25, _kw[2] + 0.33, 1, -1)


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


def _pauldron_surface(n=720):
    """Points on the pauldron dome (local), found along rays from its centre."""
    th, ph = np.meshgrid(np.linspace(-np.pi, np.pi, n), np.linspace(-1.5, 1.5, n // 2))
    dirs = np.stack([np.cos(ph) * np.cos(th), np.cos(ph) * np.sin(th), np.sin(ph)], -1).reshape(-1, 3)
    lo, hi = np.zeros(len(dirs)), np.full(len(dirs), 2.0)
    for _ in range(30):
        mid = (lo + hi) / 2
        inside = pauldron_dome((dirs * mid[:, None]).astype(F32)) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return dirs * lo[:, None]


def _pauldron_rivets():
    """Rivets down the front band and along the braided band (local coordinates)."""
    P = _pauldron_surface()
    ef, eb = pauldron_edges(P.astype(F32))
    cand = P[((np.abs(ef - 0.06) < 0.006) & (eb > 0.15)) | ((np.abs(eb - 0.1) < 0.006) & (ef > 0.3))]
    picked = []
    for p in cand[np.argsort(-cand[:, 2])]:
        if all(np.linalg.norm(p - q) > 0.13 for q in picked):
            picked.append(p)
    return [C(*(p + unit(p) * 0.032)) for p in picked]


def side_name(s):
    return "Left" if s > 0 else "Right"


# --------------------------------------------------------------------------------------------
# the Space Marine
# --------------------------------------------------------------------------------------------

REPLACED = ("chest", "breastplate", "Leftpauldron", "Rightpauldron", "Leftpauldron_trim", "Rightpauldron_trim",
            "helmet", "Leftthigh", "Rightthigh", "Leftgreave", "Rightgreave", "Leftvambrace", "Rightvambrace",
            "Leftrerebrace", "Rightrerebrace", "Leftkneepad", "Rightkneepad", "Leftboot", "Rightboot", "lenses",
            "rebreathers", "vet_skull", "scroll", "seal", "strips", "helmet_skull")


def marine(decals):
    """The model: the big forms as subdivision surfaces (subd_parts), the details as distance fields."""
    return [p for p in marine_details(decals) if p.name not in REPLACED] + subd_parts(decals)


def marine_details(decals):
    """All parts.  decals: alpha arrays 'aquila' (the winged skull), 'skull', 'chapter', 'star',
    'scroll'."""
    parts = []

    def add(name, mat, sdf, box, weight, **kw):
        parts.append(Part(name, mat, sdf, box, weight, **kw))

    head, spine, hip = rigid("head"), rigid("back_mid"), rigid("Hip")
    aquila = Decal(decals["aquila"], *AQUILA)
    Hs, Hp = F32(HELMET_SCALE), HELMET_PIVOT.astype(F32)

    def hspace(P):
        """Helmet parts are designed at 1/HELMET_SCALE round the pivot."""
        return (P - Hp) / Hs + Hp

    # ================================================================================================
    # helmet: a round shell (dome, straight back and sides, cheeks sweeping forward) with a raised crest
    # band, ear plates and vox units; a separate shield-shaped faceplate; ribbed rebreathers at the jaw
    # ================================================================================================
    face_f = euler(V(0, -0.27, 6.55), rx=-6)
    tan24 = math.tan(math.radians(24))
    face_poly = ((0, 0.12), (0.235, 0.21), (0.25, 0.06), (0.2, -0.08), (0, -0.2))   # x >= 0, clockwise

    def face_outline(L):
        p = np.stack([np.abs(L[:, 0]), L[:, 2]], 1)
        d = None
        for (x0, z0), (x1, z1) in zip(face_poly[:-1], face_poly[1:]):
            n = unit((-(z1 - z0), x1 - x0))
            e = (p - np.array([x0, z0], F32)) @ n.astype(F32)
            d = e if d is None else np.maximum(d, e)
        return d

    def face_front(L):
        ax = np.abs(L[:, 0])
        return -0.12 + tan24 * ax + 1.0 * ax * ax + 0.3 * np.maximum(-L[:, 2] - 0.04, 0) ** 2

    def brow_line(L):
        return 0.12 + 0.383 * np.abs(L[:, 0])

    def eye_region(L):
        return inter(slab(L[:, 2] - brow_line(L), -0.072, -0.026), slab(np.abs(L[:, 0]), 0.035, 0.2))

    vents = [(np.array([0.115, -0.04 - 0.048 * k], F32), unit((0.8, 0.6)).astype(F32)) for k in range(3)]

    def helmet(P):
        Q = absx(hspace(P))
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        d = sd_superq(Q - C(0, 0.08, 6.74), (0.29, 0.34, 0.32), 2.25)                         # dome
        d = smin(d, cmax(superellipse(x, y - 0.1, 0.275, 0.29, 2.6), slab(z, 6.4, 6.76), 0.03), 0.05)
        cheeks = cmax(sd_box(Q - C(0, -0.12, 6.52), (0.25, 0.18, 0.14), 0.04),
                      plane(Q, (0.7, -0.71, 0), V(0.25, -0.18, 6.5), 0.02), 0.02)
        d = smin(d, cheeks, 0.04)
        d = raise_(d, inter(x - 0.15, 6.79 - z, y - 0.43), 0.009)                              # crest band
        d = cut(d, inter(np.abs(x - 0.158) - 0.0045, 6.79 - z, y - 0.43), 0.006)
        ear = sd_box2(y - 0.07, z - 6.6, (0.14, 0.15), 0.06)
        d = raise_(d, inter(ear, 0.2 - x), 0.012)                                              # ear plates
        d = cut(d, inter(np.abs(ear + 0.025) - 0.004, 0.2 - x), 0.006)
        vx = Q - C(0.285, 0.07, 6.62)                                                          # vox units
        ring = np.sqrt(vx[:, 1] ** 2 + vx[:, 2] ** 2)
        d = cmin(d, cmax(ring - 0.09, np.abs(vx[:, 0]) - 0.045, 0.014), 0.01)
        d = cut(d, inter(np.abs(rep(ring, 0.026)) - 0.0055, ring - 0.075, 0.02 - vx[:, 0]), 0.008)
        d = np.minimum(d, cmax(ring - 0.028, np.abs(vx[:, 0] - 0.035) - 0.03, 0.008))
        d = cut(d, inter(np.abs(rep(z - 6.55, 0.034)) - 0.0075, x - 0.13, 0.3 - y, slab(z, 6.48, 6.64)), 0.012)
        d = cut(d, inter(np.abs(z - 6.47 + 0.4 * (y - 0.1)) - 0.0045, 0.2 - x, y + 0.05), 0.006)   # cheek seam
        L = face_f(Q)                                                                           # faceplate
        outline = face_outline(L)
        fp = cmax(outline, inter(L[:, 1] - 0.03, face_front(L) - L[:, 1]), 0.016)
        fp = cut(fp, np.abs(outline + 0.022) - 0.004, 0.005)
        fp = raise_(fp, inter(np.abs(L[:, 0]) - 0.013, slab(L[:, 2], -0.19, 0.08), -0.06 - L[:, 1]), 0.008)
        eye = eye_region(L)
        fp = raise_(fp, inter(np.abs(eye + 0.006) - 0.007, -0.06 - L[:, 1]), 0.007)             # lens frames
        fp = cut(fp, eye, 0.045)
        for c, u in vents:
            q = np.stack([np.abs(L[:, 0]), L[:, 2]], 1) - c
            nrm = np.array([-u[1], u[0]], F32)
            fp = cut(fp, inter(np.abs(q @ nrm) - 0.011, np.abs(q @ u) - 0.062), 0.035)
        d = np.minimum(d, fp)
        return d * Hs
    add("helmet", "armour", helmet, ((-0.5, -0.7, 6.1), (0.5, 0.65, 7.3)), head, voxel=0.004, budget=4.0, sym=True)

    def lenses(P):
        L = face_f(absx(hspace(P)))
        d = inter(slab(L[:, 2] - brow_line(L), -0.076, -0.022), slab(np.abs(L[:, 0]), 0.03, 0.205),
                  slab(L[:, 1] - face_front(L), 0.035, 0.055))
        return d * Hs
    add("lenses", "lens", lenses, ((-0.35, -0.65, 6.5), (0.35, -0.2, 6.95)), head, voxel=0.004, budget=1.5,
        sym=True)

    forehead_skull = Decal(decals["skull"], 0, -0.05, 0.05, 2, 6.77, 6.87, 1, -1)

    def helmet_skull(P):
        Q = hspace(P)
        d = sd_superq(Q - C(0, -0.262, 6.82), (0.045, 0.03, 0.05), 2.2)
        return (d - 0.012 * forehead_skull(Q) * (Q[:, 1] < -0.27)) * Hs
    add("helmet_skull", "metal", helmet_skull, ((-0.15, -0.5, 6.65), (0.15, -0.1, 7.1)), head, voxel=0.003, budget=2.0)

    reb_f = frame(V(0.255, -0.1, 6.45), (1, -0.5, -0.35), (0, 0, 1))
    reb_hose = []
    for t0, t1 in zip(np.linspace(0, 1, 7)[:-1], np.linspace(0, 1, 7)[1:]):
        a, b, c = V(0.2, -0.04, 6.47), V(0.27, 0.08, 6.4), V(0.2, 0.18, 6.32)
        reb_hose.append(tuple((1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c for t in (t0, t1)))

    def rebreathers(P):
        Q = absx(hspace(P))
        L = reb_f(Q)
        d = sd_tube(L, -0.08, 0.08, 0.095, round_=0.014)
        d = cut(d, inter(np.abs(rep(L[:, 2], 0.02)) - 0.005, L[:, 2] - 0.055), 0.013)          # coils
        d = cut(d, inter(np.sqrt(L[:, 0] ** 2 + L[:, 1] ** 2) - 0.05, 0.065 - L[:, 2]), 0.016)   # open end
        hose = union(*(sd_capsule(Q, p0, p1, 0.032) for p0, p1 in reb_hose))
        hose = cut(hose, np.abs(rep(Q[:, 1] * 0.9 + Q[:, 2] * 0.3, 0.022)) - 0.005, 0.007)
        return np.minimum(d, hose) * Hs
    add("rebreathers", "metal", rebreathers, ((-0.6, -0.5, 6.1), (0.6, 0.35, 6.7)), head, voxel=0.0035, budget=2.0,
        sym=True)

    # ================================================================================================
    # collar: two stepped rings with rivets, low at the front, rising at the sides and the back; a dark
    # lining inside
    # ================================================================================================
    collar_rivets = []
    for k in range(22):
        a = math.pi * (0.06 + 0.88 * k / 21) - math.pi / 2
        collar_rivets.append(C(0.69 * math.cos(a), 0.08 - 0.62 * math.sin(a), 0))

    def collar(P):
        Q = absx(P)
        y, z = Q[:, 1], Q[:, 2]
        rise = smooth(-0.45, 0.35, y) - 0.07 * bump(Q[:, 0], 0, 0.16) * (y < 0)
        L = Q - C(0, 0.08, 0)
        outer = superellipse(L[:, 0], L[:, 1], 0.78, 0.68, 2.4)
        mid = superellipse(L[:, 0], L[:, 1], 0.6, 0.56, 2.3)
        inner = superellipse(L[:, 0], L[:, 1], 0.43, 0.43, 2.2)
        top_low, top_high = 6.26 + 0.12 * rise, 6.36 + 0.18 * rise
        low = cmax(np.maximum(outer, -mid), inter(z - top_low, 5.95 - z), 0.035)
        high = cmax(np.maximum(mid + 0.012, -inner), inter(z - top_high, 5.95 - z), 0.03)
        d = np.minimum(low, high)
        d = cut(d, inter(np.abs(mid + 0.06) - 0.006, z - 6.1), 0.008)
        R = np.stack([Q[:, 0], Q[:, 1], Q[:, 2] - top_low + 0.004], 1)
        return np.minimum(d, nearest(R, collar_rivets) - 0.02)
    add("collar", "armour", collar, ((-0.8, -0.65, 5.85), (0.8, 0.8, 6.75)), spine, sym=True, budget=1.3)

    def lining(P):
        L = absx(P) - C(0, 0.08, 0)
        r = superellipse(L[:, 0], L[:, 1], 0.43, 0.43, 2.2)
        d = cmax(np.abs(r + 0.03) - 0.03, slab(P[:, 2], 5.98, 6.42), 0.01)
        return cut(d, np.abs(rep(P[:, 2], 0.05)) - 0.01, 0.01)
    add("collar_lining", "joint", lining, ((-0.6, -0.5, 5.9), (0.6, 0.65, 6.5)), spine, sym=True, budget=0.5,
        low_voxel=0.025)

    def neck(P):
        d = sd_tube(P - C(0, 0.05, 0), 5.9, 6.45, 0.3, 1.0, 1.05, 0.04)
        return cut(d, np.abs(rep(P[:, 2], 0.055)) - 0.011, 0.012)
    add("neck", "joint", neck, ((-0.42, -0.4, 5.8), (0.42, 0.45, 6.55)),
        blend("back_mid", "head", V(0, 0, 6.0), V(0, 0, 6.45)), sym=True, budget=0.15, voxel=0.009, low_voxel=0.03)

    # ================================================================================================
    # torso: an anatomical chest under a breastplate with the winged skull; vent plates; abdominal lames
    # over a ribbed waist; side plates with ports; power cables from the backpack
    # ================================================================================================
    def chest_form(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.06, 5.55), (0.83, 0.6, 0.6), 2.6)                         # rib cage
        d = smin(d, sd_superq(Q - C(0.34, -0.36, 5.7), (0.4, 0.25, 0.3), 2.3), 0.08)        # pectorals
        d = smin(d, sd_superq(Q - C(0, -0.42, 5.64), (0.2, 0.22, 0.36), 2.2), 0.08)         # sternum
        d = smin(d, sd_superq(Q - C(0, 0.32, 5.82), (0.76, 0.46, 0.4), 2.2), 0.1)          # upper back
        d = smin(d, sd_superq(Q - C(0.56, 0.12, 5.35), (0.27, 0.4, 0.42), 2.2), 0.12)      # lats
        return smin(d, sd_superq(Q - C(0, 0.06, 4.98), (0.6, 0.44, 0.34), 2.4), 0.12)      # waist
    add("chest", "armour", chest_form, ((-1.05, -0.85, 4.55), (1.05, 0.95, 6.35)), spine, sym=True, budget=0.45,
        voxel=0.008)

    g1 = claws(V(0.44, -0.72, 5.8), (1, 0, -0.6), (0.25, -1, 0.1))
    g2 = claws(V(-0.6, -0.6, 5.42), (0.4, 0, 1), (-0.45, -1, 0), n=2, length=0.16)

    def breast_paint(P):
        return np.maximum(g1(P), g2(P))

    def pec_region(Q):
        """Each pectoral plate: from the centre line to under the arm, its lower edge arching up."""
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        u = x / 0.78
        return inter(slab(x, 0.035, 0.78), 5.34 + 0.2 * u * u - z, z - 6.1 + 0.1 * u * u, y + 0.05)

    def breastplate(P):
        """Two pectoral plates with the winged skull, a raised sternum plate, a collarbone band, a vented
        lower plate across the chest and ribbed side plates."""
        Q = absx(P)
        x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
        form = chest_form(P)
        reg = pec_region(Q)
        pecs = plate(form, reg, t=0.085, k=0.03)
        pecs = cut(pecs, np.abs(reg + 0.075) - 0.0065, 0.01)
        pecs = pecs - 0.036 * aquila(P) * (y < -0.3)
        st_reg = inter(x - 0.15, slab(z, 5.08, 5.62), y + 0.1)
        sternum = plate(form, st_reg, t=0.12, k=0.03)
        sternum = raise_(sternum, inter(x - 0.02, slab(z, 5.1, 5.45)), 0.012)
        collarbone = plate(form, inter(x - 0.6, slab(z, 5.98 + 0.12 * (x / 0.6) ** 2, 6.2), y + 0.05), t=0.06, k=0.02)
        low_reg = inter(x - 0.74, slab(z, 5.04 + 0.1 * (x / 0.74) ** 2, 5.4 + 0.2 * (x / 0.78) ** 2 - 0.05), y + 0.05)
        lower = plate(form, low_reg, t=0.065, k=0.022)
        lower = raise_(lower, inter(slab(x, 0.38, 0.68), slab(z, 5.1, 5.3), y + 0.3), 0.012)
        lower = cut(lower, inter(np.abs(rep(x - 0.5, 0.065)) - 0.015, slab(x, 0.41, 0.64), slab(z, 5.13, 5.28),
                                 y + 0.3), 0.028)
        side_reg = inter(slab(x, 0.6, 0.95), slab(z, 5.1, 5.75), slab(y, -0.3, 0.35))
        sides = plate(form, side_reg, t=0.06, k=0.02)
        sides = cut(sides, inter(np.abs(rep(z - 5.4, 0.07)) - 0.014, slab(z, 5.18, 5.62), slab(y, -0.25, 0.2)), 0.02)
        d = union(pecs, sternum, collarbone, lower, sides)
        return d + 0.016 * breast_paint(P)
    add("breastplate", "armour", breastplate, ((-1.05, -0.95, 4.9), (1.05, 0.5, 6.35)), spine, voxel=0.0045,
        budget=2.0, paint=breast_paint, sym=True)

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
        d = sd_tube(L, 4.2, 4.98, 0.56, 1.0, 0.78, 0.04)
        d = cut(d, np.abs(rep(P[:, 2] - 4.2, 0.055)) - 0.012, 0.012)
        return cut(d, np.abs(rep(np.arctan2(L[:, 1], L[:, 0]) * 0.6, 0.05)) - 0.0065, 0.01)
    add("abdomen", "joint", abdomen, ((-0.75, -0.6, 4.1), (0.75, 0.65, 5.1)), abd_w, sym=True, budget=0.5,
        voxel=0.008, low_voxel=0.03)

    def lames(P):
        Q = absx(P)
        L = Q - C(0, 0.06, 0)
        ang = np.arctan2(L[:, 0], -L[:, 1])
        rad = sd_radial(L, 0.56, 1.0, 0.78)
        d = None
        for z0, z1, off in ((4.84, 5.1, 0.085), (4.62, 4.88, 0.075), (4.42, 4.66, 0.065)):
            b = plate(rad, inter(slab(Q[:, 2], z0, z1), (np.abs(ang) - 1.15) * 0.5), t=0.05, gap=off - 0.05, k=0.02)
            d = b if d is None else np.minimum(d, b)
        return raise_(d, inter(Q[:, 0] - 0.018, slab(Q[:, 2], 4.44, 5.08), 0.5 - np.abs(Q[:, 1])), 0.009)
    add("lames", "armour", lames, ((-0.85, -0.7, 4.3), (0.85, 0.45, 5.2)), abd_w, sym=True, budget=1.2)

    def flanks(P):
        L = P - C(0, 0.06, 0)
        rad = sd_radial(L, 0.61, 1.0, 0.8)
        d = plate(rad, inter(slab(P[:, 2], 4.32, 4.9), np.abs(L[:, 1]) - 0.3), t=0.05, gap=-0.01, k=0.02)
        d = cut(d, np.abs(P[:, 2] - 4.6) - 0.006, 0.008)
        ports = nearest(absx(P), [C(0.64, -0.12, 4.75), C(0.64, 0.16, 4.75)])
        return cut(raise_(d, ports - 0.06, 0.012), ports - 0.035, 0.012)
    add("flanks", "armour", flanks, ((-0.85, -0.5, 4.2), (0.85, 0.55, 5.0)), abd_w, sym=True)

    cable_segs = []
    for dz in (0.0, 0.13):
        a, b, c = V(0.5, 0.8, 4.98 - dz), V(0.72, 0.5, 4.8 - dz), V(0.64, 0.2, 4.6 - dz * 0.6)
        pts = [(1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c for t in np.linspace(0, 1, 9)]
        cable_segs += list(zip(pts[:-1], pts[1:]))

    def cables(P):
        Q = absx(P)
        d = union(*(sd_capsule(Q, p0, p1, 0.048) for p0, p1 in cable_segs))
        return cut(d, np.abs(rep(Q[:, 2] * 0.8 + Q[:, 1] * 0.6, 0.045)) - 0.009, 0.01)
    add("cables", "joint", cables, ((-0.95, 0.0, 4.3), (0.95, 1.0, 5.15)), spine, sym=True, budget=0.8)

    # ================================================================================================
    # waist: a thick stitched belt with a blue buckle plate and a gold sunburst, pouches, grenades, a
    # reliquary on a chain, a hip skull, codpiece and rear plate, tassets, a long frayed tabard
    # ================================================================================================
    def belt(P):
        d = cmax(sd_radial(P - C(0, 0.06, 0), 0.74, 1.0, 0.8), slab(P[:, 2], 4.02, 4.36), 0.02)
        d = cut(d, np.abs(np.abs(P[:, 2] - 4.19) - 0.13) - 0.0045, 0.005)
        return cut(d, inter(np.abs(rep(np.arctan2(P[:, 1] - 0.06, P[:, 0]) * 0.74, 0.03)) - 0.007,
                            np.abs(np.abs(P[:, 2] - 4.19) - 0.13) - 0.006), 0.008)
    add("belt", "leather", belt, ((-0.9, -0.7, 3.9), (0.9, 0.8, 4.5)), hip, sym=True, budget=0.7)

    def buckle(P):
        L = P - C(0, -0.585, 4.2)
        d = cmax(sd_box(L, (0.19, 0.055, 0.17), 0.01), plane(absx(L), (0.6, -0.8, 0), V(0.19, -0.055, 0), 0.025), 0.01)
        return cut(d, inter(np.abs(sd_box2(L[:, 0], L[:, 2], (0.19, 0.17), 0.02) + 0.03) - 0.0055, L[:, 1] + 0.02),
                   0.008)
    add("buckle", "armour", buckle, ((-0.3, -0.8, 3.95), (0.3, -0.45, 4.45)), hip, voxel=0.004, budget=1.2, sym=True)
    emblem_skull = Decal(decals["skull"], 0, -0.05, 0.05, 2, 4.15, 4.25, 1, -1)

    def emblem(P):
        L = P - C(0, -0.645, 4.2)
        r = np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2)
        ang = np.arctan2(L[:, 2], L[:, 0])
        d = cmax(r - (0.06 + 0.055 * np.clip(np.cos(ang * 8), 0, 1) ** 6), np.abs(L[:, 1]) - 0.014, 0.006)
        return np.minimum(d, sd_superq(L - C(0, -0.012, 0), (0.05, 0.025, 0.055), 2.2) - 0.012 * emblem_skull(P))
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
                g = sd_tube(Q - C(0.81, yy, 0), 3.98, 4.32, 0.07, round_=0.025)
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
        d = np.maximum(d, -inter(sd_box2(L[:, 0], L[:, 2], (0.055, 0.11), 0.01), L[:, 1] + 0.035))
        return np.minimum(d, sd_capsule(L, (0, -0.02, -0.09), (0, -0.02, 0.09), 0.018))
    add("reliquary", "trim", reliquary, ((0.25, -0.8, 3.4), (0.6, -0.45, 3.92)), hip, voxel=0.0035, budget=2.0)

    hip_skull = Decal(decals["skull"], 0, -0.66, -0.44, 2, 4.09, 4.31, 1, -1)

    def hipskull(P):
        d = sd_superq(P - C(-0.55, -0.4, 4.2), (0.1, 0.055, 0.11), 2.3)
        return d - 0.018 * hip_skull(P) * (P[:, 1] < -0.41)
    add("hipskull", "trim", hipskull, ((-0.75, -0.6, 4.0), (-0.35, -0.2, 4.4)), hip, voxel=0.004)

    gf = euler(V(0, -0.45, 3.8))

    def pelvis(P):
        Q = absx(P)
        d = sd_superq(Q - C(0, 0.07, 3.9), (0.6, 0.47, 0.34), 2.3)
        L = gf(Q)
        g = cmax(sd_box(L, (0.22, 0.065, 0.22), 0.01), plane(L, (0.45, 0, -0.9), V(0, 0, -0.22)), 0.015)
        g = cmax(g, plane(L, (0.25, -0.97, 0), V(0, -0.065, 0)), 0.012)
        d = np.minimum(d, g)
        rear = cmax(sd_box(Q - C(0, 0.5, 3.9), (0.44, 0.075, 0.26), 0.01),
                    plane(Q, (0.6, 0.8, 0), V(0.44, 0.575, 3.9), 0.03), 0.015)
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
        return np.maximum(d, -inter(np.abs(rep(x, 0.022)) - 0.006, z - ragged))
    add("tabard", "cloth", tabard, ((-0.35, -0.95, 2.3), (0.5, -0.45, 4.2)), hip, voxel=0.004, budget=1.2)

    for s in (1, -1):
        def tasset(P, s=s):
            Q = mirror(P, s)
            L = Q - C(0, 0.06, 0)
            rad = sd_radial(L, lambda zz: 0.82 + 0.1 * np.clip((4.08 - zz) / 0.7, 0, 1), 1.0, 0.72)
            outline = sd_box2(L[:, 1] - 0.01, Q[:, 2] - 3.74, (0.36, 0.38), 0.08)
            d = plate(rad, inter(outline, 0.3 - L[:, 0]), t=0.055, gap=-0.01, k=0.02)
            d = raise_(d, inter(np.abs(Q[:, 2] - 3.98) - 0.03, rad - 0.08), 0.011)
            return cut(d, inter(np.abs(outline + 0.055) - 0.0055, -rad), 0.007)
        add(f"tasset{s}", "armour", tasset, mirror_box(((0.35, -0.5, 3.25), (1.1, 0.55, 4.2)), s),
            mix(**{"Hip": 0.5, side_name(s) + "UpLeg": 0.5}), budget=1.5)

    # ================================================================================================
    # backpack: a big rounded box rising behind the helmet with vent grilles, a spine, two exhaust stacks
    # ================================================================================================
    def backpack(P):
        """A rounded body rising behind the helmet with a central grille between two vertical exhaust
        housings, side vents, a spine plate."""
        L = absx(P) - C(0, 0.98, 5.72)
        x, y, z = L[:, 0], L[:, 1], L[:, 2]
        d = sd_box(L, (0.68, 0.32, 0.78), 0.02)
        d = cmax(d, plane(L, (0.7, 0.7, 0), V(0.68, 0.32, 0), 0.14), 0.015)
        d = cmax(d, superellipse(x, z, 0.68, 0.78, 3.2), 0.03)
        d = cmax(d, plane(L, (0, 0.6, -0.8), V(0, 0.32, -0.78), 0.12), 0.015)
        housing = cmax(sd_tube(L - C(0.42, 0.1, 0), -0.55, 0.62, 0.2, 1.0, 0.95), plane(L, (0, 0, 1), V(0, 0, 0.62)),
                       0.03)
        housing = cut(housing, inter(np.abs(rep(z - 0.05, 0.08)) - 0.012, slab(z, -0.4, 0.5), 0.1 - (y - 0.1)), 0.012)
        d = np.minimum(d, housing)
        d = cut(d, inter(np.abs(rep(z - 0.2, 0.055)) - 0.016, x - 0.16, slab(z, -0.15, 0.55), 0.2 - y), 0.045)
        d = cut(d, inter(np.abs(sd_box2(x, z - 0.2, (0.2, 0.39), 0.03)) - 0.0065, 0.2 - y), 0.01)
        d = raise_(d, inter(x - 0.05, slab(z, -0.7, -0.25), 0.2 - y), 0.02)
        d = cut(d, inter(np.abs(rep(z + 0.45, 0.06)) - 0.016, slab(x, 0.5, 0.64), slab(z, -0.6, -0.3), 0.05 - y), 0.03)
        return np.minimum(d, nearest(L, [C(0.2, 0.31, zz) for zz in (0.65, -0.7)]) - 0.026)
    add("backpack", "armour", backpack, ((-0.9, 0.5, 4.8), (0.9, 1.5, 6.65)), spine, sym=True, budget=1.2)

    ex_f = frame(V(0.42, 1.08, 6.3), (0, 0.22, 1), (1, 0, 0))

    def exhausts(P):
        L = ex_f(absx(P))
        d = sd_tube(L, -0.08, 0.42, lambda zz: 0.13 + 0.012 * np.clip(zz / 0.4, 0, 1), round_=0.012)
        d = np.maximum(d, -sd_tube(L, 0.28, 0.7, 0.1))
        return cut(d, inter(np.abs(rep(L[:, 2] - 0.04, 0.06)) - 0.012, L[:, 2] - 0.24, -L[:, 2]), 0.012)
    add("exhausts", "metal", exhausts, ((-0.65, 0.75, 6.1), (0.65, 1.35, 6.95)), spine, sym=True)

    # ================================================================================================
    # arms and legs (designed on the left, mirrored)
    # ================================================================================================
    A, F, H, N = (B("Left" + k) for k in ("Arm", "ForeArm", "Hand", "_Hand_node"))
    Uj, K, Af, T = (B("Left" + k) for k in ("UpLeg", "Leg", "Foot", "ToeBase"))
    pfr = PAULDRON_F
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
    fb = frame(V(Af[0], Af[1], 0), (0, 0, 1), unit((T - Af) * [1, 1, 0]))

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

    knee_rivets = [C(*(KNEE_C + V(0.3 * math.cos(a), 0.15, 0.36 * math.sin(a)))) for a in (0.6, 2.55, 3.75, 5.7)]
    vet_c = PAULDRON_F.world((0.62, -0.14, 0.16))                # the veteran's skull (stance space, left)
    vet_f = frame(vet_c, (0.25, -0.15, 1), PAULDRON_F.dir((1, -0.3, 0)))

    for s in (1, -1):
        sn = side_name(s)
        M = np.array([s, 1, 1], float)
        pw = mix(**{sn + "Arm": 0.85, sn + "Shoulder": 0.15})

        # ---- pauldron: a dome over the shoulder, its sides dropping straight down, cut along a slanted
        # inner front edge and a lower edge rising to the back (a heater shield from the front); a
        # stepped border inside a riveted gold front band and a braided lower band; the Chapter symbol
        # on the left, a veteran's skull on a red star over a scroll on the right
        icon = Decal(decals["chapter"], *CHAPTER_PAULDRON) if s > 0 else None
        gl = pfr.world((0.45, -0.3, 0.3))
        pg_s = claws(gl, V(0, -1, 0.6) if s > 0 else V(0.3, -1, -0.3), gl - PAULDRON_C, length=0.2)

        def pg(P, s=s, pg_s=pg_s):
            return pg_s(to_stance(P, s))

        def pauldron(P, icon=icon, pg=pg, s=s):
            Ps = to_stance(P, s)
            L = pfr(Ps)
            ef, eb = pauldron_edges(L)
            m = np.minimum(ef, eb)
            d = plate(pauldron_dome(L), -m, t=0.06, gap=-0.06, k=0.02)
            d = raise_(d, inter(slab(m, 0.115, 0.165), -m), 0.009)                          # stepped border
            d = raise_(d, inter(np.abs(L[:, 1] + 0.02) - 0.012, 0.3 - L[:, 0], 0.2 - m), 0.006)    # crease
            d = cut(d, inter(np.abs(L[:, 2] - 0.44) - 0.0065, ef - 0.25), 0.009)
            if icon is not None:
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
            chevron = np.abs(rep(along + np.abs(eb - 0.06) * 1.3, 0.045)) - 0.01
            d = cut(d, inter(chevron, eb - ef, eb - 0.08), 0.011)                               # braid
            d = cut(d, np.abs(np.minimum(ef, eb) - 0.106) - 0.0045, 0.006)
            return np.minimum(d, nearest(L, rivets) - 0.022)
        add(sn + "pauldron_trim", "trim", trim, mirror_box(around(A, PAULDRON_C, pad=1.4), s), pw, voxel=0.0045,
            budget=1.4, stance_side=s)

        if s < 0:
            def vet_skull(P):
                """A bone-white skull (cranium, cheekbones, eye sockets, nose, teeth) on the right pauldron."""
                L = vet_f(to_stance(P, -1)) / F32(1.9)          # designed at 1/1.9 scale
                x, y, z = L[:, 0], L[:, 1], L[:, 2]
                d = sd_superq(L - C(-0.02, 0, 0.03), (0.12, 0.11, 0.115), 2.2)                     # cranium
                d = smin(d, sd_box(L - C(0.05, 0, -0.08), (0.06, 0.075, 0.05), 0.03), 0.04)         # face
                d = smin(d, sd_box(L - C(0.06, 0, -0.15), (0.05, 0.055, 0.03), 0.015), 0.02)        # jaw
                eyes = nearest(np.stack([x, np.abs(y), z], 1), [C(0.1, 0.045, -0.035)]) - 0.032
                d = np.maximum(d, -eyes)
                d = np.maximum(d, -inter(sd_box2(y, z + 0.085, (0.014, 0.02), 0.006), 0.06 - x))      # nose
                d = cut(d, inter(np.abs(rep(y, 0.022)) - 0.004, np.abs(z + 0.14) - 0.02, 0.07 - x), 0.01)   # teeth
                return d * F32(1.9)
            add("vet_skull", "white", vet_skull, around(from_stance(vet_c, -1), pad=0.3), pw, voxel=0.003,
                budget=3.0, stance_side=-1)
            scroll_text = Decal(decals["scroll"], 1, _pc[1] + 0.34, _pc[1] - 0.34, 2, _pc[2] - 0.36, _pc[2] - 0.2,
                                0, -1)

            def scroll(P):
                """A white scroll across the lower face of the right pauldron, its ends swallow-tailed."""
                Ps = to_stance(P, -1)
                L = pfr(Ps)
                yy = L[:, 1] + 0.02
                band = slab(L[:, 2] + 0.3 + 0.2 * yy, -0.085, 0.085)
                ends = np.abs(yy) - 0.5 + 0.06 * np.clip(1 - np.abs(L[:, 2] + 0.3 + 0.2 * yy) / 0.085, 0, 1)
                d = plate(pauldron_dome(L), inter(band, ends, 0.3 - L[:, 0]), t=0.022, gap=-0.004, k=0.008)
                return d - 0.006 * scroll_text(Ps)
            add("scroll", "white", scroll, mirror_box(around(A, PAULDRON_C, pad=1.4), -1), pw, voxel=0.004,
                budget=1.2, stance_side=-1)

        # ---- upper arm, elbow, vambrace, gauntlet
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
            d = cmax(sd_superq(L, (0.21, 0.15, 0.21), 2.4), plane(L, (0.0, -0.98, 0.2), V(0, -0.15, 0)), 0.015)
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
            """A dark forearm core with two big overlapping plates: the outer one, over the top and the
            outside, with a ridge and vents, and the inner one under it; a lip at the wrist."""
            L = ff(mirror(P, s))
            form = vambrace_form(L)
            ang = np.arctan2(L[:, 1], L[:, 0])                     # 0 on top, + towards the front
            outer = plate(form, inter(slab(L[:, 2], 0.1, lf - 0.04), (np.abs(ang - 0.25) - 1.75) * 0.3), t=0.07,
                          gap=-0.02, k=0.022)
            outer = raise_(outer, inter(np.abs(ang - 0.25) * 0.3 - 0.02, slab(L[:, 2], 0.16, lf - 0.12)), 0.012)
            outer = cut(outer, inter(np.abs(rep(L[:, 2] - 0.45, 0.07)) - 0.016, slab(L[:, 2], 0.33, 0.57),
                                     slab(ang, 0.9, 1.5)), 0.022)
            outer = cut(outer, inter(np.abs(L[:, 2] - (lf - 0.16)) - 0.0065, (np.abs(ang - 0.25) - 1.6) * 0.3), 0.009)
            inner = plate(form, inter(slab(L[:, 2], 0.16, lf - 0.1), (np.abs(np.abs(ang) - np.pi) - 1.2) * 0.3),
                          t=0.05, gap=-0.035, k=0.018)
            core = cmax(superellipse(L[:, 0], L[:, 1], 0.26, 0.24, 2.6), slab(L[:, 2], 0.05, lf), 0.02)
            d = union(outer, inner, core)
            d = np.maximum(d, -inter(superellipse(L[:, 0], L[:, 1], 0.22, 0.2, 3.0), L[:, 2] - lf + 0.06))
            return d + 0.016 * vg(P)
        add(sn + "vambrace", "armour", vambrace, mirror_box(around(F, H, pad=0.6), s),
            blend(sn + "ForeArm", sn + "ForeArmRoll", F * M, H * M, 0.8), paint=vg, budget=1.6)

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

        # ---- legs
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
            """Two overlapping cuisse plates down the front (the upper one with vents), a side plate, the
            thigh's own armour round the back."""
            L = ft(mirror(P, s))
            Lm = absx(L)
            form = thigh_form(L)
            ang = np.arctan2(L[:, 0], L[:, 1])
            sector = (np.abs(ang - 0.15) - 1.0) * 0.45
            up_reg = inter(slab(L[:, 2], 0.08, 0.66), sector, plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.08)))
            upper = plate(form, up_reg, t=0.075, k=0.025)
            upper = cut(upper, np.abs(up_reg + 0.065) - 0.006, 0.008)
            upper = cut(upper, inter(np.abs(rep(L[:, 2] - 0.3, 0.07)) - 0.016, slab(L[:, 2], 0.2, 0.42),
                                     slab(ang, 0.5, 0.95)), 0.03)
            lo_reg = inter(slab(L[:, 2], 0.6, lt - 0.14), sector + 0.02, plane(Lm, (0.35, 0, 0.94), V(0, 0, lt - 0.14)))
            lower = plate(form, lo_reg, t=0.06, gap=-0.012, k=0.022)
            lower = raise_(lower, inter(np.abs(ang - 0.15) * 0.45 - 0.016, slab(L[:, 2], 0.66, lt - 0.24)), 0.011)
            sreg = inter(slab(L[:, 2], 0.0, 0.92), (np.abs(ang - 1.8) - 0.55) * 0.45,
                         plane(L, (0, 0.35, 0.94), V(0, 0, 0.92)))
            side = plate(form, sreg, t=0.06, k=0.022)
            side = cut(side, np.abs(sreg + 0.06) - 0.006, 0.008)
            d = union(form, upper, lower, side)
            d = cut(d, inter(np.abs(L[:, 2] - 0.1) - 0.007, np.abs(ang) - 2.4), 0.01)
            return d + 0.016 * tg(P)
        add(sn + "thigh", "armour", thigh, mirror_box(around(Uj, K, pad=0.7), s), rigid(sn + "UpLeg"), paint=tg,
            budget=1.3)

        def knee(P, s=s):
            Q = mirror(P, s)
            return cut(sd_sphere(Q - C(*K), 0.33), np.abs(rep(Q[:, 2] - K[2], 0.06)) - 0.012, 0.012)
        add(sn + "knee", "joint", knee, mirror_box(around(K, pad=0.45), s), mix(**{sn + "UpLeg": 0.4, sn + "Leg": 0.6}),
            budget=0.5, voxel=0.009, low_voxel=0.03)

        kicon = Decal(decals["chapter"], *CHAPTER_KNEE) if s > 0 else None

        def kneepad(P, s=s, kicon=kicon):
            L = fs(mirror(P, s))
            Lk = L - C(*KNEE_C)
            d = sd_superq(Lk, (0.4, 0.22, 0.48), 2.7)
            d = cmax(d, np.abs(Lk[:, 0]) * 0.22 + Lk[:, 1] * 0.975 - 0.21, 0.015)
            d = cmax(d, plane(Lk, (0, 0.5, 0.87), V(0, 0.12, 0.44)), 0.015)
            k2 = ((np.abs(Lk[:, 0]) / 0.4) ** 2.7 + (np.abs(Lk[:, 2]) / 0.48) ** 2.7) ** (1 / 2.7)
            d = raise_(d, inter(np.abs(k2 - 0.86) * 0.42 - 0.02, 0.05 - Lk[:, 1]), 0.013)
            if kicon is not None:
                d = d - 0.011 * kicon(P) * (Lk[:, 1] > 0.1)
            return np.minimum(d, nearest(L, knee_rivets) - 0.026)
        add(sn + "kneepad", "armour", kneepad, mirror_box(around(fs.world(KNEE_C), pad=0.6), s), rigid(sn + "Leg"),
            budget=1.6)

        def greave(P, s=s):
            """Two overlapping shin plates with a keel, a calf plate with vents behind, a side plate."""
            L = fs(mirror(P, s))
            Lm = absx(L)
            form = shin_form(L)
            ang = np.arctan2(L[:, 0], L[:, 1])
            sector = (np.abs(ang) - 0.85) * 0.45
            up_reg = inter(slab(L[:, 2], 0.34, 0.86), sector, plane(Lm, (0.3, 0, -0.95), V(0, 0, 0.34)))
            upper = plate(form, up_reg, t=0.075, k=0.025)
            lo_reg = inter(slab(L[:, 2], 0.8, ls - 0.18), sector + 0.02, plane(Lm, (0.3, 0, 0.95), V(0, 0, ls - 0.18)))
            lower = plate(form, lo_reg, t=0.06, gap=-0.012, k=0.022)
            keel = inter(np.abs(ang) * 0.45 - 0.017, slab(L[:, 2], 0.4, ls - 0.28))
            upper, lower = raise_(upper, keel, 0.012), raise_(lower, keel, 0.011)
            upper = cut(upper, np.abs(up_reg + 0.065) - 0.006, 0.008)
            back = np.pi - np.abs(ang)
            calf_reg = inter(slab(L[:, 2], 0.25, 1.0), back * 0.4 - 0.5)
            calf = plate(form, calf_reg, t=0.06, k=0.022)
            calf = cut(calf, inter(np.abs(rep(L[:, 2] - 0.55, 0.07)) - 0.02, slab(L[:, 2], 0.36, 0.82), back * 0.4 - 0.2),
                       0.03)
            side = plate(form, inter(slab(L[:, 2], 0.45, 1.2), (np.abs(ang - 1.55) - 0.35) * 0.45), t=0.06, k=0.02)
            d = union(form, upper, lower, calf, side)
            return cut(d, np.abs(L[:, 2] - 0.2) - 0.007, 0.01)
        add(sn + "greave", "armour", greave, mirror_box(around(K, Af, pad=0.75), s), rigid(sn + "Leg"), budget=1.3)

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

    # ---- a purity seal on the left pauldron's face (stance space of the left arm)
    seal_s = V(1.2, -0.55, 5.66)
    for yy in np.linspace(-1.4, 0.2, 800):
        if pauldron_dome(pfr(np.array([[1.2, yy, 5.66]], F32)))[0] < 0:
            seal_s = V(1.2, yy - 0.02, 5.66)
            break
    seal_c = from_stance(seal_s, 1)
    sw = mix(LeftArm=0.85, LeftShoulder=0.15)
    seal_decal = Decal(decals["aquila"], 0, seal_s[0] - 0.1, seal_s[0] + 0.1, 2, seal_s[2] - 0.05, seal_s[2] + 0.05,
                       1, -1)

    def seal(P):
        Ps = to_stance(P, 1)
        L = Ps - C(*seal_s)
        rr = np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2)
        ang = np.arctan2(L[:, 2], L[:, 0])
        d = smax(rr - (0.11 + 0.011 * np.sin(ang * 9)), np.abs(L[:, 1]) - 0.028, 0.011)
        d = cut(d, inter(np.abs(rr - 0.082) - 0.0055, L[:, 1] + 0.01), 0.006)
        return d - 0.009 * seal_decal(Ps) * (L[:, 1] < 0)
    add("seal", "wax", seal, around(seal_c, pad=0.3), sw, voxel=0.004)

    def strips(P):
        Ps = to_stance(P, 1)
        d = None
        for k, dx in enumerate((-0.045, 0.05)):
            top = seal_s + V(dx, 0.005, -0.075)
            t = np.clip((top[2] - Ps[:, 2]) / 0.46, 0, 1)
            yc = top[1] - 0.05 * t - 0.04 * t * t + 0.006 * np.sin(Ps[:, 2] * 40 + k)
            xc = top[0] + dx * 0.6 * t
            b = inter(np.abs(Ps[:, 0] - xc) - 0.026, np.abs(Ps[:, 1] - yc) - 0.0055, slab(Ps[:, 2], top[2] - 0.46, top[2]))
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
        d = cut(d, inter(sd_box2(L[:, 1] + 0.45, L[:, 2] - 0.1, (0.2, 0.07), 0.02), L[:, 0] + 0.12), 0.05)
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
    add("barrel", "metal", lambda P: sd_tube(brl(P), 0.0, 0.48, 0.085), ((-0.2, -2.9, 0.1), (0.2, -2.2, 0.5)),
        budget=2.0)

    def muzzle(P):
        L = P - C(0, -2.8, 0.3)
        Q = absx(L)
        d = sd_box(L, (0.13, 0.11, 0.13), 0.03)
        d = cut(d, inter(np.abs(rep(L[:, 1], 0.07)) - 0.02, np.abs(L[:, 2]) - 0.07, np.abs(L[:, 1]) - 0.08,
                         0.08 - Q[:, 0]), 0.05)
        return np.maximum(d, -inter(np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2) - 0.055, L[:, 1]))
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


# --------------------------------------------------------------------------------------------
# subdivision-surface pieces (the big forms; tools/marine_mesh.py)
# --------------------------------------------------------------------------------------------

TORSO = (   # z, half width, depth to the front, depth to the back, centre y, superellipse exponent
    (4.85, 0.58, 0.42, 0.44, 0.06, 3.0), (5.05, 0.68, 0.5, 0.5, 0.05, 3.2), (5.3, 0.8, 0.6, 0.56, 0.04, 3.4),
    (5.55, 0.86, 0.66, 0.6, 0.04, 3.4), (5.8, 0.84, 0.64, 0.62, 0.08, 3.2), (6.0, 0.74, 0.56, 0.58, 0.12, 2.8),
    (6.15, 0.56, 0.44, 0.48, 0.14, 2.3))


def _torso_params(z):
    t = np.array(TORSO)
    return [np.interp(z, t[:, 0], t[:, k]) for k in range(1, 6)]


def torso_sdf(P):
    """The torso's lofted surface as a distance estimate (for projections)."""
    a, bf, bb, yc, n = _torso_params(np.clip(P[:, 2], TORSO[0][0], TORSO[-1][0]))
    x, y = P[:, 0], P[:, 1] - yc
    b = np.where(y < 0, bf, bb)
    k = (np.abs(x / a) ** n + np.abs(y / b) ** n) ** (1 / n)
    d = (k - 1) * np.minimum(a, b)
    return np.maximum(d, np.maximum(TORSO[0][0] - P[:, 2], P[:, 2] - TORSO[-1][0]))


# ---- pauldrons: a rounded dome over the shoulder whose rim curves - low at the front and outside,
# rising to the back and up the neck side (stance space of the left arm, local frame P2_F) ------------------
P2_C = V(1.0, 0.12, 5.85)
P2_F = frame(P2_C, (0.45, 0, 1), (1, 0, 0))          # z: the dome's pole (outward and up), x: out, y: back


P2_BOX, P2_ROUND, P2_DEPTH = (0.56, 0.66, 0.78), 0.42, 1.25


def p2_sdf(L):
    """The pauldron's form (local): a rounded box - a flat shield face, a flat top, a firm rounded edge
    between them - whose walls flare a little going down."""
    z = L[:, 2]
    f = 1 + 0.13 * np.clip(-z / 0.8, 0, 1)
    q = np.stack([L[:, 0] / f, L[:, 1] / f, z + (P2_DEPTH - P2_BOX[2]) / 2], 1).astype(F32)
    return sd_box(q, (P2_BOX[0], P2_BOX[1], (P2_BOX[2] + P2_DEPTH) / 2), P2_ROUND) * f


def p2_local(th, t):
    """The pauldron's outer surface along rays from its centre: azimuth th (0 out, -pi/2 front, pi/2
    back, pi towards the neck), t = polar angle / 90 degrees (0 the pole, 1 the equator, more below)."""
    th, t = np.broadcast_arrays(np.asarray(th, float), np.asarray(t, float))
    phi = t * np.pi / 2
    d = np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], -1).reshape(-1, 3)
    lo, hi = np.zeros(len(d)), np.full(len(d), 2.5)
    for _ in range(34):
        mid = (lo + hi) / 2
        inside = p2_sdf(d * mid[:, None]) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return (d * lo[:, None]).reshape(th.shape + (3,))


def p2_edge(th):
    """Height of the rim (local z) round the pauldron."""
    return -0.74 + 0.12 * np.sin(th) + 1.2 * smooth(0.35, 0.97, np.cos(th + 2.25))      # rising at the front-inner side


def p2_tedge(th):
    """t where the rim crosses each azimuth."""
    th = np.atleast_1d(np.asarray(th, float))
    ts = np.linspace(0.0, 1.8, 181)
    z = p2_local(th[:, None], ts[None, :])[..., 2]
    ze = p2_edge(th)[:, None]
    below = z <= ze
    k = np.where(below.any(1), below.argmax(1), len(ts) - 1)
    k0 = np.maximum(k - 1, 0)
    z0, z1 = z[np.arange(len(th)), k0], z[np.arange(len(th)), k]
    w = np.clip((z0 - ze[:, 0]) / np.maximum(z0 - z1, 1e-9), 0, 1)
    return ts[k0] + w * (ts[k] - ts[k0])


def p2_out(L):
    """Outward normals of the pauldron form (finite differences)."""
    L = np.asarray(L, float)
    e = 1e-3
    g = np.stack([p2_sdf(L + [e, 0, 0]) - p2_sdf(L - [e, 0, 0]), p2_sdf(L + [0, e, 0]) - p2_sdf(L - [0, e, 0]),
                  p2_sdf(L + [0, 0, e]) - p2_sdf(L - [0, 0, e])], 1)
    return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)


def p2_to_stance(L):
    return np.asarray(L) @ P2_F.R.T + P2_F.o


_face = p2_to_stance(p2_local(np.array([-0.45]), np.array([0.95])))[0]     # centre of the outer face
CHAPTER_PAULDRON = (1, _face[1] + 0.33, _face[1] - 0.33, 2, _face[2] - 0.3, _face[2] + 0.36, 0, 1)
STAR_PAULDRON = (1, _face[1] - 0.32, _face[1] + 0.32, 2, _face[2] - 0.3, _face[2] + 0.34, 0, -1)
SKULL_PAULDRON = (1, _face[1] - 0.17, _face[1] + 0.17, 2, _face[2] - 0.12, _face[2] + 0.22, 0, -1)


def subd_parts(decals):
    """The big forms as subdivision surfaces: torso, breastplate, pauldrons and their gold trim, the
    helmet's shell and faceplate, limbs, kneepads, sabatons."""
    import bmesh as _bmesh
    import marine_mesh as mm
    parts = []
    spine, head = rigid("back_mid"), rigid("head")

    def reverse(bm):
        _bmesh.ops.reverse_faces(bm, faces=bm.faces[:])

    # ---- torso and breastplate ----------------------------------------------------------------------
    def torso():
        secs = []
        for z, a, bf, bb, yc, n in TORSO:
            secs.append(mm.superellipse_ring((0, yc, z), (1, 0, 0), (0, -1, 0), a, bf, n, 32, b_back=bb))
        return mm.to_object(mm.loft(secs), "torso", bevel=None, crease_boundary=False)
    parts.append(mm.MeshPart("torso", "armour", torso, spine, hi_levels=3, lo_levels=1, budget=0.5, sym=True))

    def breast_point(U, Vv):
        th = U * 1.28
        zb, zt = 5.12 + 0.3 * U * U, 6.12 - 0.12 * U * U
        z = zb + Vv * (zt - zb)
        D = np.stack([np.sin(th), -np.cos(th), np.zeros_like(th)], 1)
        yc = _torso_params(z)[3]
        base = np.stack([np.zeros_like(z), yc, z], 1)
        lo, hi = np.zeros(len(U)), np.full(len(U), 1.5)
        for _ in range(30):
            mid = (lo + hi) / 2
            inside = torso_sdf(base + D * mid[:, None]) < 0
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        pec = 0.05 * np.exp(-((np.abs(U) - 0.45) / 0.38) ** 4 - ((Vv - 0.6) / 0.42) ** 4)
        keel = 0.045 * np.clip(1 - np.abs(U) / 0.06, 0, 1) * (Vv < 0.55)
        return base + D * (lo + 0.012 + pec + keel)[:, None]

    def breastplate():
        bm = mm.grid(28, 14)
        mm.place(bm, lambda P: breast_point(P[:, 0] * 2 - 1, P[:, 1]))
        return mm.to_object(bm, "breastplate", solidify=(0.075, 0.0), bevel=(0.014, 2, 35))
    aquila = Decal(decals["aquila"], *AQUILA)
    parts.append(mm.MeshPart("breastplate", "armour", breastplate, spine, hi_levels=3, lo_levels=1, budget=1.6,
                             sym=True, relief=lambda P: 0.034 * aquila(P) * (P[:, 1] < -0.3) - 0.01 * (
                                 1 - smooth(0.006, 0.012, np.abs(P[:, 2] - 5.4 - 0.25 * (P[:, 0] / 0.8) ** 2))) *
                             (np.abs(P[:, 0]) > 0.12) * (np.abs(P[:, 0]) < 0.75)))

    # ---- pauldrons ------------------------------------------------------------------------------------
    chapter_icon = Decal(decals["chapter"], *CHAPTER_PAULDRON)
    skull_icon = Decal(decals["skull"], *SKULL_PAULDRON)
    for s in (1, -1):
        sn = side_name(s)
        pw = mix(**{sn + "Arm": 0.85, sn + "Shoulder": 0.15})

        def to_bind(L, s=s):
            return from_stance(p2_to_stance(L), s)

        def shell(s=s, to_bind=to_bind):
            def fn(I, J):
                th = -np.pi + 2 * np.pi * I
                return to_bind(p2_local(th, 0.05 + (p2_tedge(th) - 0.05) * J))
            bm = mm.param_shell(fn, 64, 22)
            if s < 0:
                reverse(bm)
            return mm.to_object(bm, f"pauldron{s}", solidify=(0.065, 0.0), bevel=(0.012, 2, 35))

        def shell_relief(P, s=s):
            Ps = to_stance(P, s)
            if s > 0:
                return 0.014 * chapter_icon(Ps) * (Ps[:, 0] > 1.3)
            return 0.02 * skull_icon(Ps) * (Ps[:, 0] > 1.3)
        parts.append(mm.MeshPart(sn + "pauldron", "armour", shell, pw, hi_levels=3, lo_levels=1, budget=1.3,
                                 stance_side=s, relief=shell_relief))

        def lining(s=s, to_bind=to_bind):
            def fn(I, J):
                th = -np.pi + 2 * np.pi * I
                L = p2_local(th, 0.05 + (p2_tedge(th) - 0.07) * J)
                return to_bind(L - p2_out(L) * 0.05)
            bm = mm.param_shell(fn, 48, 12)
            if s < 0:
                reverse(bm)
            return mm.to_object(bm, f"lining{s}", solidify=(0.012, 0.0))
        parts.append(mm.MeshPart(sn + "pauldron_lining", "joint", lining, pw, hi_levels=2, lo_levels=0, budget=0.3,
                                 stance_side=s))

        def trim(s=s, to_bind=to_bind):
            def fn(I, J):
                th = -np.pi + 2 * np.pi * I
                L = p2_local(th, p2_tedge(th) - 0.15 + 0.15 * J)
                return to_bind(L + p2_out(L) * 0.034)
            bm = mm.param_shell(fn, 128, 3, cap=False)
            if s < 0:
                reverse(bm)
            return mm.to_object(bm, f"trim{s}", solidify=(0.05, 0.0), bevel=(0.01, 2, 35))

        def braid(P, s=s):
            L = P2_F(to_stance(P, s))
            th = np.arctan2(L[:, 1], L[:, 0])
            low = p2_edge(th) < -0.25
            dz = L[:, 2] - p2_edge(th)
            chev = np.abs(rep(th * 0.75 + np.abs(dz - 0.065) * 1.4, 0.04))
            groove = (1 - smooth(0.005, 0.011, chev)) * low * (dz < 0.125)
            line = 1 - smooth(0.004, 0.008, np.abs(dz - 0.118))
            return -0.01 * np.maximum(groove, line * low)
        parts.append(mm.MeshPart(sn + "pauldron_trim", "trim", trim, pw, hi_levels=3, lo_levels=1, budget=1.3,
                                 stance_side=s, relief=braid))
        ths = np.linspace(-np.pi, np.pi, 400, endpoint=False)
        ths = ths[p2_edge(ths) > -0.22]
        riv, last = [], None
        for th in ths:
            L = p2_local(np.array([th]), np.array([p2_tedge(np.array([th]))[0] - 0.065]))
            L = L + p2_out(L) * 0.06
            if last is None or np.linalg.norm(L[0] - last) > 0.13:
                riv.append(C(*L[0]))
                last = L[0]

        def rivets(P, s=s, riv=riv):
            return nearest(P2_F(to_stance(P, s)), riv) - 0.025
        parts.append(Part(sn + "pauldron_rivets", "trim", rivets, mirror_box(around(B("LeftArm"), P2_C, pad=1.4), s), pw,
                          voxel=0.004, budget=1.0, stance_side=s))

    # a purity seal on the left pauldron's front
    seal_l = p2_local(np.array([-1.35]), np.array([1.05]))
    seal_s = p2_to_stance(seal_l + p2_out(seal_l) * 0.035)[0]
    seal_c = from_stance(seal_s, 1)
    sw = mix(LeftArm=0.85, LeftShoulder=0.15)
    seal_decal = Decal(decals["aquila"], 0, seal_s[0] - 0.1, seal_s[0] + 0.1, 2, seal_s[2] - 0.05, seal_s[2] + 0.05,
                       1, -1)

    def seal(P):
        Ps = to_stance(P, 1)
        L = Ps - C(*seal_s)
        rr = np.sqrt(L[:, 0] ** 2 + L[:, 2] ** 2)
        ang = np.arctan2(L[:, 2], L[:, 0])
        d = smax(rr - (0.11 + 0.011 * np.sin(ang * 9)), np.abs(L[:, 1]) - 0.028, 0.011)
        d = cut(d, inter(np.abs(rr - 0.082) - 0.0055, L[:, 1] + 0.01), 0.006)
        return d - 0.009 * seal_decal(Ps) * (L[:, 1] < 0)
    parts.append(Part("seal", "wax", seal, around(seal_c, pad=0.3), sw, voxel=0.004))

    def strips(P):
        Ps = to_stance(P, 1)
        d = None
        for k, dx in enumerate((-0.045, 0.05)):
            top = seal_s + V(dx, 0.005, -0.075)
            t = np.clip((top[2] - Ps[:, 2]) / 0.46, 0, 1)
            yc = top[1] - 0.05 * t - 0.04 * t * t + 0.006 * np.sin(Ps[:, 2] * 40 + k)
            xc = top[0] + dx * 0.6 * t
            b = inter(np.abs(Ps[:, 0] - xc) - 0.026, np.abs(Ps[:, 1] - yc) - 0.0055, slab(Ps[:, 2], top[2] - 0.46, top[2]))
            d = b if d is None else np.minimum(d, b)
        return d
    parts.append(Part("strips", "parchment", strips, around(seal_c, pad=0.75), sw, voxel=0.004))

    # ---- helmet (after the Space Marine 2 Lieutenant Titus figure): a smooth round dome with a raised
    # crest band and a skull at its front, a narrow shield-shaped faceplate jutting forward like a visor
    # with a nose ridge, dark angled eye slits under the dome's brow, stacked chevron vents at the mouth,
    # round rebreather discs at the cheeks; sunk in the collar ---------------------------------------------
    Hs, Hp = HELMET_SCALE, HELMET_PIVOT

    def hw(P):
        return Hp + (np.asarray(P, float) - Hp) * Hs

    def hspace32(P):
        return (P - C(*Hp)) / F32(Hs) + C(*Hp)

    def shell_sdf(P):
        Q = np.abs(P) * [1, 0, 0] + P * [0, 1, 1]
        d = sd_superq(Q - C(0, 0.06, 6.74), (0.3, 0.34, 0.3), 2.4)                      # dome
        d = smin(d, sd_box(Q - C(0, 0.0, 6.5), (0.25, 0.24, 0.14), 0.1), 0.08)          # jaw and cheeks
        return smin(d, sd_box(Q - C(0, 0.14, 6.48), (0.25, 0.18, 0.1), 0.08), 0.06)    # nape

    def shell_relief(P):
        Q = hspace32(P)
        x, y, z = np.abs(Q[:, 0]), Q[:, 1], Q[:, 2]
        crest = (1 - smooth(0.068, 0.08, x)) * smooth(6.6, 6.64, z) * (1 - smooth(0.38, 0.42, y))
        brow = (1 - smooth(0.008, 0.016, np.abs(z - 6.705 - 0.3 * x))) * (x < 0.24) * (y < -0.12)
        return (0.026 * crest + 0.016 * brow) * F32(Hs)

    def helmet_shell():
        bm = mm.quad_sphere(16)
        mm.project(bm, shell_sdf, (0, 0.04, 6.6))
        mm.place(bm, hw)
        return mm.to_object(bm, "helmet_shell", crease_boundary=False)
    parts.append(mm.MeshPart("helmet", "armour", helmet_shell, head, hi_levels=3, lo_levels=1, budget=3.0, sym=True,
                             relief=shell_relief))

    face_f = euler(V(0, -0.27, 6.53), rx=-4)
    poly = ((0, 0.075), (0.2, 0.13), (0.215, -0.02), (0.12, -0.17), (0, -0.245))
    tan30 = math.tan(math.radians(30))

    def depth(x, z):
        """The faceplate's front: a nose ridge, the halves angled back, the lower face jutting forward."""
        ax = np.abs(x)
        jut = 0.1 * np.clip((0.04 - z) / 0.25, 0, 1)
        return -0.12 - jut + tan30 * ax + 1.0 * ax * ax

    def brow(x):
        return 0.075 + 0.275 * np.abs(x)

    def face_world(L):
        return hw(np.asarray(L, float) @ face_f.R.T + face_f.o)

    def rot_y(a):
        return np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])

    eye_x = 0.11
    eye_z = float(brow(eye_x)) - 0.036
    eye_a = math.atan(0.275)

    def faceplate():
        bm = mm.grid(16, 26)
        mm.place(bm, lambda P: np.stack([P[:, 0] * 0.24, np.zeros(len(P)), -0.27 + P[:, 1] * 0.42], 1))
        for (x0, z0), (x1, z1) in zip(poly[:-1], poly[1:]):
            mm.cut(bm, (x0, 0, z0), unit((-(z1 - z0), 0, x1 - x0)))
        mm.place(bm, lambda P: face_world(np.stack([P[:, 0], depth(P[:, 0], P[:, 2]), P[:, 2]], 1)))
        cutters = []
        for side in (1, -1):
            c = face_world((side * eye_x, float(depth(eye_x, eye_z)), eye_z))
            cutters.append(mm.ellipsoid_cutter(f"eye{side}", c, face_f.R @ rot_y(eye_a * side),
                                               np.array([0.085, 0.06, 0.021]) * Hs))
            for k in range(3):                                 # chevron vents: two arms meeting at the ridge
                zk = -0.04 - 0.045 * k
                cx, cz = side * 0.042, zk - 0.026
                c = face_world((cx, float(depth(cx, cz)), cz))
                a = math.atan2(-0.052, side * 0.084)
                cutters.append(mm.box_cutter(f"vent{side}{k}", c, face_f.R @ rot_y(a), np.array([0.05, 0.08, 0.0085]) * Hs))
        return mm.to_object(bm, "faceplate", solidify=(0.045, 0.0), bevel=(0.009, 2, 35), mirror=True, cutters=cutters)

    def face_relief(P):
        L = face_f(hspace32(P))
        return 0.008 * (1 - smooth(0.008, 0.016, np.abs(L[:, 0]))) * (L[:, 2] < 0.05) * (L[:, 2] > -0.22) * F32(Hs)
    parts.append(mm.MeshPart("faceplate", "armour", faceplate, head, hi_levels=3, lo_levels=1, budget=3.0, sym=True,
                             relief=face_relief))

    def lenses(P):
        d = None
        for side in (1, -1):
            c = face_world((side * eye_x, float(depth(eye_x, eye_z)) + 0.03, eye_z))
            L = (P - C(*c)) @ (face_f.R @ rot_y(eye_a * side)).astype(F32)
            e = sd_superq(L, np.array([0.08, 0.012, 0.02]) * Hs, 2.0)
            d = e if d is None else np.minimum(d, e)
        return d
    parts.append(Part("lenses", "lens", lenses, ((-0.4, -0.75, 6.5), (0.4, -0.2, 6.95)), head, voxel=0.003,
                      budget=1.5, sym=True))
    disc_c = V(0.2, -0.235, 6.47)
    disc_f = frame(disc_c, (0.55, -0.83, -0.1), (0, 0, 1))

    def discs(P):
        """Round rebreather units at the cheeks: a rim, concentric grilles, a hub."""
        L = disc_f(absx(hspace32(P)))
        rr = np.sqrt(L[:, 0] ** 2 + L[:, 1] ** 2)
        d = cmax(rr - 0.085, np.abs(L[:, 2] + 0.0) - 0.03, 0.012)
        d = cut(d, inter(np.abs(rep(rr, 0.022)) - 0.0055, rr - 0.065, -L[:, 2]), 0.01)
        return np.minimum(d, cmax(rr - 0.025, np.abs(L[:, 2] - 0.02) - 0.02, 0.006)) * F32(Hs)
    parts.append(Part("rebreathers", "metal", discs, ((-0.6, -0.65, 6.15), (0.6, 0.1, 6.75)), head, voxel=0.0035,
                      budget=2.0, sym=True))
    skull = Decal(decals["skull"], 0, -0.045, 0.045, 2, 6.76, 6.86, 1, -1)

    def crest_skull(P):
        Q = hspace32(P)
        d = sd_superq(Q - C(0, -0.29, 6.81), (0.04, 0.03, 0.045), 2.2)
        return (d - 0.012 * skull(Q) * (Q[:, 1] < -0.3)) * F32(Hs)
    parts.append(Part("helmet_skull", "metal", crest_skull, ((-0.15, -0.55, 6.6), (0.15, -0.15, 7.15)), head,
                      voxel=0.003, budget=2.0))

    # ---- limbs ----------------------------------------------------------------------------------------
    A, F, H = B("LeftArm"), B("LeftForeArm"), B("LeftHand")
    Uj, K, Af, T = B("LeftUpLeg"), B("LeftLeg"), B("LeftFoot"), B("LeftToeBase")
    fa, ff = frame(A, F - A, (0, 0, 1)), frame(F, H - F, (0, 0, 1))
    ft, fs = frame(Uj, K - Uj, (1, 0, 0)), KNEE_FRAME
    fb = frame(V(Af[0], Af[1], 0), (0, 0, 1), unit((T - Af) * [1, 1, 0]))
    la, lf = float(np.linalg.norm(F - A)), float(np.linalg.norm(H - F))
    lt, ls = float(np.linalg.norm(K - Uj)), float(np.linalg.norm(Af - K))

    def world(fr, L, s):
        return (np.asarray(L) @ fr.R.T + fr.o) * [s, 1, 1]

    def form_tube(fr, z0, z1, radius, s, nz=14, n=24, cap=True):
        secs = []
        for z in np.linspace(z0, z1, nz):
            rx, ry, e = radius(z)
            secs.append(world(fr, mm.superellipse_ring((0, 0, z), (1, 0, 0), (0, 1, 0), rx, ry, e, n), s))
        bm = mm.loft(secs, cap, cap)
        if s < 0:
            reverse(bm)
        return bm

    def plate_on(fr, form_r, z0, z1, a0, a1, off, s, nu=18, nv=12):
        """A plate over a limb form between heights z0..z1 and angles a0..a1 (0 at the front, + outwards),
        off(angle) above it."""
        bm = mm.grid(nu, nv)

        def placefn(P):
            ang = a0 + P[:, 0] * (a1 - a0)
            z = z0(ang) + P[:, 1] * (z1(ang) - z0(ang)) if callable(z0) else z0 + P[:, 1] * (z1 - z0)
            o = off(ang) if callable(off) else np.full(len(ang), off)
            out = []
            for zz, aa, oo in zip(z, ang, o):
                rx, ry, e = form_r(zz)
                c, sn_ = math.sin(aa), math.cos(aa)
                r = 1 / (abs(c) ** e + abs(sn_) ** e) ** (1 / e)
                out.append((rx * r * c * (1 + oo / rx), ry * r * sn_ * (1 + oo / ry), zz))
            return world(fr, np.array(out), s)
        mm.place(bm, placefn)
        if s < 0:
            reverse(bm)
        return bm

    def ridge(width, base=0.035, h=0.045):
        return lambda a: base + h * np.clip(1 - np.abs(a) / width, 0, 1)

    def mk(fn, name, solid=None, bev=(0.012, 2, 35)):
        return lambda: mm.to_object(fn(), name, solidify=solid, bevel=bev, crease_boundary=solid is not None)

    for s in (1, -1):
        sn = side_name(s)
        M = np.array([s, 1, 1], float)

        def thigh_r(z):
            t = np.clip(z / lt, 0, 1)
            return 0.47 - 0.09 * t + 0.03 * math.sin(math.pi * t), 0.45 - 0.08 * t + 0.04 * math.sin(math.pi * t), 2.5

        def shin_r(z):
            t = np.clip(z / ls, 0, 1)
            calf = 0.035 * math.exp(-((t - 0.3) / 0.22) ** 2)
            bell = 0.14 * t ** 1.6
            return 0.37 + bell + calf * 0.5, 0.39 + bell + calf, 2.6

        def vamb_r(z):
            t = np.clip(z / lf, 0, 1)
            r = 0.32 + 0.035 * math.sin(math.pi * 0.85 * t) + 0.02 * t
            return r * 1.08, r * 0.94, 4.0

        def rere_r(z):
            return 0.33, 0.32, 2.4

        parts.append(mm.MeshPart(sn + "thigh", "armour", mk(lambda s=s: form_tube(ft, -0.04, lt - 0.06, thigh_r, s),
                                                              f"thigh{s}", bev=None), rigid(sn + "UpLeg"), budget=0.9))

        def thigh_vents(P, s=s):
            L = ft(mirror(P, s))
            ang = np.arctan2(L[:, 0], L[:, 1])
            slots_ = (1 - smooth(0.012, 0.02, np.abs(rep(L[:, 2] - 0.28, 0.075)))) * (L[:, 2] > 0.18) * (L[:, 2] < 0.42)
            return -0.022 * slots_ * (ang > 0.45) * (ang < 0.95)
        parts.append(mm.MeshPart(sn + "cuisse", "armour",
                                 mk(lambda s=s: plate_on(ft, thigh_r, lambda a: 0.08 + 0.06 * np.abs(a),
                                                         lambda a: lt - 0.16 - 0.12 * np.abs(a), -0.95, 1.15,
                                                         ridge(0.5), s, 24, 14),
                                    f"cuisse{s}", solid=(0.07, 0.0)), rigid(sn + "UpLeg"), budget=1.4,
                                 relief=thigh_vents))
        parts.append(mm.MeshPart(sn + "thighside", "armour",
                                 mk(lambda s=s: plate_on(ft, thigh_r, 0.02, 0.9, 1.3, 2.3, 0.03, s, 10, 10),
                                    f"thighside{s}", solid=(0.06, 0.0)), rigid(sn + "UpLeg"), budget=1.0))
        parts.append(mm.MeshPart(sn + "greave", "armour", mk(lambda s=s: form_tube(fs, 0.06, ls - 0.02, shin_r, s),
                                                              f"greave{s}", bev=None), rigid(sn + "Leg"), budget=0.9))
        parts.append(mm.MeshPart(sn + "shinplate", "armour",
                                 mk(lambda s=s: plate_on(fs, shin_r, lambda a: 0.36 + 0.12 * np.abs(a),
                                                         lambda a: ls + 0.02 - 0.2 * np.abs(a), -0.95, 0.95,
                                                         ridge(0.55, 0.04, 0.06), s, 22, 16),
                                    f"shin{s}", solid=(0.07, 0.0)), rigid(sn + "Leg"), budget=1.4))
        parts.append(mm.MeshPart(sn + "calfplate", "armour",
                                 mk(lambda s=s: plate_on(fs, shin_r, 0.25, 1.0, np.pi - 0.75, np.pi + 0.75, 0.03, s,
                                                         12, 10),
                                    f"calf{s}", solid=(0.06, 0.0)), rigid(sn + "Leg"), budget=1.0))
        vw = blend(sn + "ForeArm", sn + "ForeArmRoll", F * M, H * M, 0.8)
        parts.append(mm.MeshPart(sn + "vambrace", "armour", mk(lambda s=s: form_tube(ff, 0.08, lf - 0.02, vamb_r, s),
                                                                f"vamb{s}", bev=None), vw, budget=1.0))
        parts.append(mm.MeshPart(sn + "vambplate", "armour",
                                 mk(lambda s=s: plate_on(ff, vamb_r, 0.12, lf - 0.06, -1.5, 1.9, 0.03, s, 20, 10),
                                    f"vplate{s}", solid=(0.06, 0.0)), vw, budget=1.4))
        for k, (z0, z1) in enumerate(((0.32, 0.64), (0.58, 0.93))):
            parts.append(mm.MeshPart(f"{sn}rerebrace{k}", "armour",
                                     mk(lambda s=s, z0=z0, z1=z1: plate_on(fa, rere_r, z0, z1, -np.pi, np.pi, -0.02, s,
                                                                           24, 6),
                                        f"rere{s}{k}", solid=(0.04, 0.0)), rigid(sn + "Arm"), budget=0.8))

        # kneepad: a big rounded shield with a ridge down its middle, a raised rim, the Chapter symbol (left)
        kc = KNEE_C

        def knee_sdf(L):
            Lk = L - C(*kc)
            d = sd_superq(Lk, (0.42, 0.25, 0.5), 2.6)
            return cmax(d, np.abs(Lk[:, 0]) * 0.25 + Lk[:, 1] * 0.97 - 0.235, 0.03)

        def kneepad(s=s):
            bm = mm.quad_sphere(12)
            mm.project(bm, knee_sdf, kc)
            mm.cut(bm, kc + V(0, -0.02, 0), (0, -1, 0))
            mm.place(bm, lambda P: world(fs, P, s))
            if s < 0:
                reverse(bm)
            return mm.to_object(bm, f"kneepad{s}", solidify=(0.05, 0.0), bevel=(0.012, 2, 35))
        kicon = Decal(decals["chapter"], *CHAPTER_KNEE) if s > 0 else None

        def knee_relief(P, s=s, kicon=kicon):
            L = fs(mirror(P, s)) - C(*kc)
            k2 = ((np.abs(L[:, 0]) / 0.42) ** 2.6 + (np.abs(L[:, 2]) / 0.5) ** 2.6) ** (1 / 2.6)
            rim = 0.012 * (1 - smooth(0.02, 0.04, np.abs(k2 - 0.86)))
            icon = 0.011 * kicon(P) if kicon is not None else 0.0
            return (rim + icon) * (L[:, 1] > 0.05)
        parts.append(mm.MeshPart(sn + "kneepad", "armour", kneepad, rigid(sn + "Leg"), budget=1.6, relief=knee_relief))

        # sabaton: a chunky lofted boot with stepped toe plates and a ridge
        heel, tip = fb.world((-0.48, 0, 0.2)), fb.world((1.0, 0, 0.15))
        bw = blend(sn + "Foot", sn + "ToeBase", heel * M, tip * M, 0.5)
        boot_secs = ((-0.5, 0.27, 0.33, 0.17), (-0.25, 0.28, 0.38, 0.2), (0.1, 0.27, 0.41, 0.2), (0.45, 0.22, 0.4, 0.15),
                     (0.75, 0.17, 0.35, 0.1), (0.98, 0.14, 0.25, 0.06))

        def boot(s=s):
            secs = [world(fb, mm.superellipse_ring((x, 0, zc), (0, 1, 0), (0, 0, 1), w, h, 3.0, 24), s)
                    for x, zc, w, h in boot_secs]
            bm = mm.loft(secs, True, True)
            if s < 0:
                reverse(bm)
            return mm.to_object(bm, f"boot{s}", bevel=None, crease_boundary=False)

        def boot_relief(P, s=s):
            L = fb(mirror(P, s))
            x, y, z = L[:, 0], L[:, 1], L[:, 2]
            top = z > 0.16
            steps = 0.02 * (smooth(0.28, 0.31, x) - smooth(0.6, 0.63, x)) + 0.02 * smooth(0.6, 0.63, x) * (x < 0.97)
            rid = 0.012 * (1 - smooth(0.012, 0.022, np.abs(y))) * (x > 0.3)
            heelp = 0.018 * smooth(-0.22, -0.26, x) * (z > 0.14) * (z < 0.4)
            return (steps + rid) * top * (np.abs(y) < 0.33) + heelp
        parts.append(mm.MeshPart(sn + "boot", "armour", boot, bw, hi_levels=3, budget=1.3, relief=boot_relief))
    return parts
