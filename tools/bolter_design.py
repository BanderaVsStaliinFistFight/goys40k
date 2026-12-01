"""The Space Marine's boltgun (used by tools/build_marine_model.py): a Godwyn-pattern bolter -
a blocky receiver with a top rail, front and rear sights, a short muzzle with a second barrel over
it, a ribbed fore-grip, a sickle magazine, a pistol grip with finger grooves and a chunky stock
block; a winged skull in copper relief on both sides of the receiver, the Chapter mark under the
ejection slot.

Every piece is a side profile (a polygon in the drawing's pixel coordinates, see px) extruded to its
thickness with rounded edges, with grooves, slots and bolt heads cut into it or raised from it, as
signed distance fields (tools/marine_geometry.py).  The reliefs (winged skull, mark, bolt heads)
are baked into the game mesh's textures.

Weapon space (Blender coordinates): the barrel points along -Y, Z is up, the gun's left side
faces +X; the origin is where the hand holds the grip (the right hand node).
"""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from marine_geometry import F32, Decal, Part, V, cut, frame, inter, raise_, rep, rigid, sd_box2, sd_tube, slab, smax

S = 0.0031                       # units per pixel of the drawing (1200 x 1200, the gun about 1110 px long)
X0, Y0 = 945.0, 600.0            # the drawing's point at the hand (top of the grip)


def px(*pts):
    """Drawing pixels (x to the back, y down) -> weapon (y, z)."""
    return np.array([((x - X0) * S, -(y - Y0) * S) for x, y in pts], F32)


def py(x):
    return (x - X0) * S


def pz(y):
    return -(y - Y0) * S


def sd_poly(a, b, pts):
    """Signed distance to a closed polygon in the plane of the coordinates (a, b)."""
    d = np.full(len(a), 1e9, F32)
    s = np.ones(len(a), F32)
    n = len(pts)
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        e = p1 - p0
        wa, wb = a - p0[0], b - p0[1]
        t = np.clip((wa * e[0] + wb * e[1]) / float(e @ e), 0, 1)
        da, db = wa - e[0] * t, wb - e[1] * t
        d = np.minimum(d, da * da + db * db)
        c1, c2, c3 = b >= p0[1], b < p1[1], e[0] * wb > e[1] * wa
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
    return s * np.sqrt(d)


def extrude(d2, x, half, r):
    """A profile (2D distance d2) extruded to |x| <= half; the edges round the profile rounded by r."""
    wa, wb = d2 + r, np.abs(x) - half + r
    return np.minimum(np.maximum(wa, wb), 0) + np.sqrt(np.maximum(wa, 0) ** 2 + np.maximum(wb, 0) ** 2) - r


def profile(pts, half, r=0.02):
    pts = px(*pts)
    return lambda P: extrude(sd_poly(P[:, 1], P[:, 2], pts), P[:, 0], half, r)


def sd_hex(a, b, r):
    """A hexagon (flat top) of inner radius r in the coordinates (a, b)."""
    k = (-0.8660254, 0.5, 0.57735)
    a, b = np.abs(a), np.abs(b)
    dot = np.minimum(k[0] * a + k[1] * b, 0)
    a, b = a - 2 * dot * k[0], b - 2 * dot * k[1]
    a = a - np.clip(a, -k[2] * r, k[2] * r)
    b = b - r
    return np.sqrt(a * a + b * b) * np.sign(b)


def box_of(pts, half, pad=0.05):
    p = px(*pts)
    return ((-half - pad, p[:, 0].min() - pad, p[:, 1].min() - pad), (half + pad, p[:, 0].max() + pad, p[:, 1].max() + pad))


# --------------------------------------------------------------------------------------------
# the winged skull (a height map, drawn)
# --------------------------------------------------------------------------------------------

EMBLEM = (205, 578, 376, 534)        # drawing pixels: x0, x1, y0, y1


def winged_skull_height(k=3):
    """Height map (0..1, rows top-down) of the receiver's winged skull: a skull in profile looking
    forward (left) and a wing of six layered feathers sweeping back from it; drawn at k times the
    drawing's pixels, then softened so that the relief has rounded edges."""
    x0, x1, y0, y1 = EMBLEM
    W, H = (x1 - x0) * k, (y1 - y0) * k
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)

    def P(x, y):
        return ((x - x0) * k, (y - y0) * k)

    # the wing: feathers from the back of the skull, the upper ones longest, each a rounded blade
    # with a lighter edge line between layers
    for i in reversed(range(6)):
        root = (318 + i * 3, 404 + i * 19)
        tip_x = 574 - i * 36
        tip_y = 398 + i * 21
        width = 40 - i * 2
        a = math.atan2(tip_y - root[1], tip_x - root[0])
        nx, ny = -math.sin(a), math.cos(a)
        poly = []
        for t in np.linspace(0, 1, 14):
            x = root[0] + (tip_x - root[0]) * t
            y = root[1] + (tip_y - root[1]) * t - 10 * math.sin(math.pi * t)       # a slight arch
            w = width * (0.8 + 0.2 * math.sin(math.pi * min(t * 1.4, 1))) * (1 - 0.55 * max(0.0, t - 0.8) / 0.2)
            poly.append((x, y, w))
        top = [P(x - nx * w / 2, y - ny * w / 2) for x, y, w in poly]
        bot = [P(x + nx * w / 2, y + ny * w / 2) for x, y, w in reversed(poly)]
        d.polygon(top + bot, fill=205 - i * 8)
        d.line(top, fill=120, width=k)                          # the step onto the feather below
    # the skull: cranium, face, jaw, teeth; eye socket and nose hollow
    d.ellipse([P(232, 382), P(340, 488)], fill=255)
    d.polygon([P(236, 440), P(222, 470), P(226, 498), P(238, 528), P(304, 530), P(322, 492), P(300, 452)], fill=255)
    d.polygon([P(262, 500), P(318, 486), P(330, 512), P(306, 530), P(266, 530)], fill=235)   # jaw
    d.ellipse([P(236, 432), P(266, 466)], fill=70)                                           # eye
    d.polygon([P(222, 472), P(236, 474), P(230, 492)], fill=110)                              # nose
    for t in range(5):                                                                         # teeth
        x = 236 + t * 9
        d.line([P(x, 500), P(x, 516)], fill=150, width=2 * k)
    d.line([P(244, 508), P(290, 508)], fill=150, width=2 * k)
    d.arc([P(248, 456), P(300, 504)], 200, 330, fill=170, width=3 * k)                        # cheekbone
    img = img.filter(ImageFilter.GaussianBlur(1.6 * k))
    return np.asarray(img).astype(np.float32) / 255


def cog_skull_height(size=160):
    """Height map of the small cog with a skull in it (the Mechanicus's mark, by the rear sight)."""
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    c, r = size / 2, size * 0.36
    for k in range(10):                                         # teeth
        a = 2 * math.pi * k / 10
        ca, sa = math.cos(a), math.sin(a)
        pts = [(c + ca * rr - sa * w, c + sa * rr + ca * w) for rr, w in ((r * 0.8, -9), (r * 1.3, -7), (r * 1.3, 7),
                                                                         (r * 0.8, 9))]
        d.polygon(pts, fill=200)
    d.ellipse([c - r, c - r, c + r, c + r], fill=200)
    d.ellipse([c - r * 0.72, c - r * 0.72, c + r * 0.72, c + r * 0.72], fill=60)     # the ring's hollow
    d.ellipse([c - r * 0.5, c - r * 0.62, c + r * 0.5, c + r * 0.3], fill=255)       # skull
    d.rectangle([c - r * 0.3, c + r * 0.1, c + r * 0.3, c + r * 0.55], fill=255)    # jaw
    for sx in (-1, 1):
        d.ellipse([c + sx * r * 0.22 - r * 0.15, c - r * 0.3, c + sx * r * 0.22 + r * 0.15, c - r * 0.02], fill=90)
    img = img.filter(ImageFilter.GaussianBlur(size / 90))
    return np.asarray(img).astype(np.float32) / 255


def curve(x_of_y, y0, y1, n):
    """Points (x(y), y) of an edge in the drawing, y from y0 to y1."""
    return [(float(x_of_y(y)), float(y)) for y in np.linspace(y0, y1, n)]


# --------------------------------------------------------------------------------------------
# the gun
# --------------------------------------------------------------------------------------------

RECEIVER = [(160, 347), (768, 347), (790, 300), (905, 300), (915, 330), (975, 330), (975, 548), (160, 548)]
HALF = 0.17                       # half the receiver's width


def bolter(decals):
    parts = []
    root = rigid("Root")

    def add(name, mat, sdf, box, budget=1.0, lod="both", group=None):
        p = Part(name, mat, sdf, box, root, voxel=0.0042, budget=1.6 * budget, group=group)
        p.lod = lod
        parts.append(p)

    # ---- receiver: the ejection slot, bolt heads, the rear sight's notch, the Chapter mark --------
    recv = profile(RECEIVER, HALF, 0.034)
    cog = Decal(cog_skull_height(), 1, py(824), py(870), 2, pz(434), pz(388), 0, 1)
    bolts = [(190, 372), (190, 522), (548, 522), (948, 356), (948, 522)]
    slot = px((588, 396), (765, 456))
    mark = Decal(decals["chapter"], 1, py(645), py(717), 2, pz(538), pz(468), 0, 1)

    def receiver(P):
        d = recv(P)
        y, z, ax = P[:, 1], P[:, 2], np.abs(P[:, 0])
        side = HALF - 0.04 - ax                                         # only on the side faces
        c = (slot[0] + slot[1]) / 2
        hw = np.abs(slot[1] - slot[0]) / 2
        frame_ = np.abs(sd_box2(y - c[0], z - c[1], hw, 0.02)) - 0.008      # the slot's outline
        d = cut(d, inter(frame_, side), 0.012)
        for zz in (pz(414), pz(440)):                                        # two louvres in it
            d = cut(d, inter(sd_box2(y - c[0], z - zz, (hw[0] - 0.04, 0.022), 0.012), side), 0.03)
        for bx, by in bolts:                                                 # hex bolt heads
            d = raise_(d, sd_hex(y - py(bx), z - pz(by), 0.032), 0.012)
        d = cut(d, inter(sd_box2(y - py(848), z - pz(300), (0.06, 0.03), 0.01), np.abs(P[:, 0]) - 0.03), 0.04)
        d = raise_(d, inter(0.5 - mark(P), side), 0.008)                     # the Chapter mark
        d = raise_(d, inter(0.2 - cog(P), side), 0.01 * np.clip(cog(P) * 1.3, 0, 1))   # the cog and skull
        # panel line round the back of the receiver
        d = cut(d, inter(np.abs(y - py(915)) - 0.006, z - pz(345), side), 0.01)
        return d
    add("receiver", "gun_casing", receiver, box_of(RECEIVER, HALF), budget=1.3)

    # the winged skull, copper, standing off both sides (baked into the receiver's textures)
    hgt = Decal(winged_skull_height(), 1, py(EMBLEM[0]), py(EMBLEM[1]), 2, pz(EMBLEM[3]), pz(EMBLEM[2]), 0, 1)

    def emblem(P):
        h = hgt(P)
        ax = np.abs(P[:, 0])
        return inter(ax - (HALF - 0.004 + 0.045 * h), HALF - 0.03 - ax, (0.06 - h) * 0.3)
    add("emblem", "copper", emblem, ((-HALF - 0.08, py(EMBLEM[0]) - 0.05, pz(EMBLEM[3]) - 0.05),
                                     (HALF + 0.08, py(EMBLEM[1]) + 0.05, pz(EMBLEM[2]) + 0.05)),
        lod="high", group="receiver")

    # ---- top rail, sights ---------------------------------------------------------------------
    def rail(P):
        y, z = P[:, 1], P[:, 2]
        d = extrude(sd_box2(y - py(533), z - pz(339), ((765 - 300) * S / 2, 0.035), 0.006), P[:, 0], 0.08, 0.01)
        return cut(d, inter(np.abs(rep(y - py(300), 0.062)) - 0.016, z - pz(343)), 0.022)
    add("rail", "gun_casing", rail, ((-0.15, py(295), pz(355)), (0.15, py(770), pz(322))))
    sight = [(172, 349), (184, 286), (220, 286), (254, 331), (254, 349)]
    add("front_sight", "gun_casing", profile(sight, 0.045, 0.01), box_of(sight, 0.045))

    # ---- muzzle and the barrel over it ------------------------------------------------------------
    mz = frame(V(0, py(165), pz(508)), (0, -1, 0), (1, 0, 0))

    def muzzle(P):
        L = mz(P)
        n = (165 - 40) * S
        d = np.minimum(sd_tube(L, 0.0, n - 0.05, 0.118, round_=0.02), sd_tube(L, n - 0.07, n, 0.104, round_=0.015))
        d = smax(d, -sd_tube(L, 0.05, 0.6, 0.064), 0.008)                    # the bore
        return cut(d, inter(np.abs(L[:, 2] - 0.12) - 0.012, np.sqrt(L[:, 0] ** 2 + L[:, 1] ** 2) - 0.2), 0.012)
    add("muzzle", "gun_casing", muzzle, ((-0.2, py(30), pz(600)), (0.2, py(175), pz(410))), budget=1.5)
    tb = frame(V(0, py(165), pz(362)), (0, -1, 0), (1, 0, 0))

    def top_barrel(P):
        L = tb(P)
        return smax(sd_tube(L, 0.0, (165 - 112) * S, 0.055, round_=0.01), -sd_tube(L, 0.05, 0.4, 0.03), 0.005)
    add("top_barrel", "gun_casing", top_barrel, ((-0.12, py(100), pz(400)), (0.12, py(175), pz(320))))

    # ---- fore-grip: five rounded pockets on each side, a lug under the muzzle -----------------------
    fore = [(160, 546), (556, 546), (556, 640), (532, 668), (186, 668), (160, 642)]
    fg = profile(fore, 0.15, 0.036)

    def foregrip(P):
        d = fg(P)
        y, z = P[:, 1], P[:, 2]
        for cx in (212, 287, 362, 437, 512):
            d = cut(d, inter(sd_box2(y - py(cx), z - pz(612), (0.068, 0.12), 0.06), 0.15 - 0.04 - np.abs(P[:, 0])),
                    0.035)
        d = cut(d, inter(np.abs(z - pz(560)) - 0.005, 0.11 - np.abs(P[:, 0])), 0.01)
        return d
    add("foregrip", "gun_casing", foregrip, box_of(fore, 0.15))
    lug = [(96, 606), (162, 606), (162, 642), (104, 642)]
    add("lug", "gun_casing", profile(lug, 0.03, 0.008), box_of(lug, 0.03))

    # ---- lower receiver (steel): magazine well, trigger guard, magazine release -------------------
    lower = [(545, 546), (978, 546), (978, 588), (868, 588), (868, 700), (700, 700), (700, 648), (556, 648)]
    lw = profile(lower, 0.155, 0.03)
    hole = px((786, 606), (858, 606), (858, 668), (800, 668), (786, 640))

    def lower_receiver(P):
        d = lw(P)
        d = np.maximum(d, -sd_poly(P[:, 1], P[:, 2], hole) - 0.0)          # the trigger guard's opening
        y, z = P[:, 1], P[:, 2]
        d = raise_(d, inter(sd_box2(y - py(742), z - pz(662), (0.075, 0.11), 0.03), 0.155 - 0.03 - np.abs(P[:, 0])),
                   0.018)                                                    # magazine release
        return d
    add("lower", "steel", lower_receiver, box_of(lower, 0.155))
    trig = [(812, 598), (834, 598), (830, 632), (820, 662), (810, 664), (816, 632)]
    add("trigger", "gun_casing", profile(trig, 0.028, 0.008), box_of(trig, 0.03))

    # charging knob on both sides, with a slot
    def knob(P):
        L = np.stack([P[:, 1] - py(850), P[:, 2] - pz(534), np.abs(P[:, 0])], 1)
        d = sd_tube(L, HALF - 0.03, HALF + 0.04, 0.105, round_=0.012)
        a = (L[:, 0] + L[:, 1]) * 0.7071
        return cut(d, inter(np.abs(a) - 0.012, L[:, 2] - HALF - 0.02), 0.02)
    add("knob", "steel", knob, ((-HALF - 0.1, py(805), pz(580)), (HALF + 0.1, py(895), pz(488))))

    # ---- sickle magazine: curved, two channels down each side, ribbed base plate ----------------
    sweep = lambda y: ((y - 648) / 310) ** 1.6                                # noqa: E731
    left = curve(lambda y: 558 - 64 * sweep(y), 648, 958, 9)
    right = curve(lambda y: 700 - 74 * sweep(y), 648, 958, 9)
    mag = left + right[::-1]
    mg = profile(mag, 0.12, 0.026)
    L_ = px(*left)
    R_ = px(*right)

    def magazine(P):
        d = mg(P)
        y, z = P[:, 1], P[:, 2]
        yl = np.interp(-z, -L_[:, 1], L_[:, 0])
        yr = np.interp(-z, -R_[:, 1], R_[:, 0])
        u = (y - yl) / (yr - yl + 1e-6)
        along = slab(z, pz(935), pz(670))
        for u0, u1 in ((0.22, 0.33), (0.6, 0.71)):
            d = cut(d, inter(np.abs(u - (u0 + u1) / 2) * (yr - yl) - (u1 - u0) / 2 * (yr - yl), along,
                             0.12 - 0.03 - np.abs(P[:, 0])), 0.016)
        return d
    add("magazine", "steel", magazine, box_of(mag, 0.12))
    base = [(478, 950), (640, 950), (640, 992), (478, 992)]
    bp = profile(base, 0.14, 0.015)
    add("mag_base", "steel",
        lambda P: cut(bp(P), inter(np.abs(rep(P[:, 1] - py(500), 0.11)) - 0.02, P[:, 2] - pz(980)), 0.03),
        box_of(base, 0.14))

    # ---- pistol grip (rubber) with finger grooves, steel cap -------------------------------------
    front = curve(lambda y: 872 + 0.17 * (y - 600) + 11 * np.sin((y - 628) / 78 * np.pi) * (y > 628), 600, 880, 16)
    back = curve(lambda y: 988 + 0.22 * (y - 588) + 9 * np.sin(np.clip((y - 588) / 300, 0, 1) * np.pi), 588, 884, 10)
    grip = [(866, 588)] + back + [(925, 900)] + front[::-1]
    gp = profile(grip, 0.13, 0.05)
    inner = px(*[(x + 18, y) for x, y in front[2:-1]] + [(x - 18, y) for x, y in back[1:-1][::-1]])

    def pistol_grip(P):
        d = gp(P)
        y, z, ax = P[:, 1], P[:, 2], np.abs(P[:, 0])
        side = 0.13 - 0.045 - ax
        panel = sd_poly(y, z, inner)
        d = cut(d, inter(np.abs(panel) - 0.006, side), 0.01)                   # the panel's outline
        ry, rz = rep(y, 0.034), rep(z + 0.017 * np.round(y / 0.034) % 0.034, 0.034)
        dots = np.sqrt(ry * ry + rz * rz) - 0.009                             # stippling on the panel
        return cut(d, inter(dots, panel + 0.012, side), 0.006)
    add("grip", "joint", pistol_grip, box_of(grip, 0.13), budget=1.3)
    cap = [(914, 884), (1050, 868), (1064, 934), (934, 950)]
    add("grip_cap", "steel", profile(cap, 0.145, 0.03), box_of(cap, 0.145))

    # ---- stock block (steel): an inset panel, a seam --------------------------------------------
    stock = [(975, 384), (1098, 384), (1150, 470), (1150, 562), (1118, 600), (986, 600)]
    sk = profile(stock, 0.165, 0.038)

    def stock_block(P):
        d = sk(P)
        y, z = P[:, 1], P[:, 2]
        side = 0.165 - 0.04 - np.abs(P[:, 0])
        d = cut(d, inter(sd_box2(y - py(1010), z - pz(462), (0.075, 0.17), 0.02), side), 0.016)
        d = cut(d, inter(np.abs(y - py(1060)) - 0.006, side), 0.01)
        return d
    add("stock", "steel", stock_block, box_of(stock, 0.165))
    return parts


def locators():
    """Muzzle (front of the muzzle's bore) and cartridge ejection (the slot, right side), game
    coordinates (x, up, forward z)."""
    muzzle = (0.0, pz(508), py(40))
    cartridge = (-HALF - 0.02, pz(426), py(676))
    return muzzle, cartridge
