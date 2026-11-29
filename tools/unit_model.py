"""Convert a downloaded 3D model (glTF/GLB or OBJ) into a HOI4 unit model.

    python3 tools/unit_model.py <model.gltf|.glb|.obj> <mod folder> <name> [options]

Writes, inside <mod folder>:
    gfx/models/units/goys40k/<name>.mesh            static mesh (shader PdxMeshAdvanced, like the
                                                    base game's unit and weapon meshes)
    gfx/models/units/goys40k/<name>_diffuse.dds     colour texture (with mipmaps)
    gfx/models/units/goys40k/<name>_normal.dds      flat normal map (the game's layout: Y in green,
                                                    X in alpha)
    gfx/models/units/goys40k/<name>_specular.dds    low, even specular
and returns the mesh path.  The entity files that use it are written by the caller.

The model is reduced to about --faces triangles with MeshLab's texture-preserving quadric
decimation (pip package pymeshlab), stood on y = 0, centred, scaled to --height (the base
game's infantry are about 7.4 units tall) and turned to face -Z (the direction the game's own
infantry face: the back of their skeleton, mid_back_node, is at +Z).  A miniature's round base can be cut off with --cut-base.

Coordinates: glTF and OBJ are right-handed, the game is left-handed (see io_pdx_mesh), so a
point (x, y, z) becomes (x, y, -z) after --yaw (a model facing +Z, the glTF convention, then
faces -Z with its left side still at +X, like the game's skeletons), and every triangle's winding is
reversed.
"""

import argparse
import base64
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pdx_mesh  # noqa: E402

MODEL_DIR = "gfx/models/units/goys40k"


# ---- loading ----------------------------------------------------------------------------------

def _node_matrices(gl):
    """World matrix of every node."""
    mats = {}

    def local(n):
        if "matrix" in n:
            return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        t = np.eye(4)
        t[:3, 3] = n.get("translation", [0, 0, 0])
        x, y, z, w = n.get("rotation", [0, 0, 0, 1])
        r = np.eye(4)
        r[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        s = np.diag(list(n.get("scale", [1, 1, 1])) + [1])
        return t @ r @ s

    def walk(i, parent):
        m = parent @ local(gl["nodes"][i])
        mats[i] = m
        for c in gl["nodes"][i].get("children", []):
            walk(c, m)

    scene = gl["scenes"][gl.get("scene", 0)] if "scenes" in gl else {"nodes": list(range(len(gl["nodes"])))}
    for i in scene["nodes"]:
        walk(i, np.eye(4))
    return mats


def load_gltf(path):
    """[(positions N x 3, uvs N x 2, faces M x 3, texture image or None)] in model space."""
    folder = os.path.dirname(path)
    raw = open(path, "rb").read()
    bin_chunk = None
    if raw[:4] == b"glTF":
        length = struct.unpack_from("<I", raw, 12)[0]
        gl = json.loads(raw[20:20 + length])
        off = 20 + length
        if off < len(raw):
            blen = struct.unpack_from("<I", raw, off)[0]
            bin_chunk = raw[off + 8:off + 8 + blen]
    else:
        gl = json.loads(raw)

    buffers = []
    for b in gl.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bin_chunk)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append(open(os.path.join(folder, uri), "rb").read())

    ctypes = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    sizes = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def accessor(i):
        a = gl["accessors"][i]
        bv = gl["bufferViews"][a["bufferView"]]
        dt = np.dtype(ctypes[a["componentType"]])
        n, k = a["count"], sizes[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * k
        buf = buffers[bv["buffer"]]
        arr = np.ndarray((n, k), dtype=dt, buffer=buf, offset=start, strides=(stride, dt.itemsize)).copy()
        if a.get("normalized") and dt != np.float32:
            arr = arr.astype(np.float32) / np.iinfo(dt).max
        return arr.astype(np.float64) if dt == np.float32 else arr

    def image(tex_index):
        tex = gl["textures"][tex_index]
        img = gl["images"][tex["source"]]
        if "uri" in img:
            if img["uri"].startswith("data:"):
                data = base64.b64decode(img["uri"].split(",", 1)[1])
            else:
                data = open(os.path.join(folder, img["uri"]), "rb").read()
        else:
            bv = gl["bufferViews"][img["bufferView"]]
            buf = buffers[bv["buffer"]]
            data = buf[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        import io
        return Image.open(io.BytesIO(data)).convert("RGBA")

    parts = []
    for ni, m in _node_matrices(gl).items():
        node = gl["nodes"][ni]
        if "mesh" not in node:
            continue
        for prim in gl["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            p = accessor(prim["attributes"]["POSITION"])
            p = (np.c_[p, np.ones(len(p))] @ m.T)[:, :3]
            uv = accessor(prim["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in prim["attributes"] else np.zeros((len(p), 2))
            f = accessor(prim["indices"]).reshape(-1, 3) if "indices" in prim else np.arange(len(p)).reshape(-1, 3)
            tex, colour = None, (200, 200, 200, 255)
            if "material" in prim:
                pbr = gl["materials"][prim["material"]].get("pbrMetallicRoughness", {})
                if "baseColorTexture" in pbr:
                    tex = image(pbr["baseColorTexture"]["index"])
                colour = tuple(int(c * 255) for c in pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1]))
            if tex is None:
                tex = Image.new("RGBA", (8, 8), colour)
            parts.append((p, uv, f.astype(np.int64), tex))
    return parts


def load_obj(path):
    """OBJ (positions, uvs, faces); one grey texture."""
    vs, vts, faces = [], [], []
    for line in open(path, encoding="latin-1"):
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            vs.append([float(x) for x in t[1:4]])
        elif t[0] == "vt":
            vts.append([float(x) for x in t[1:3]])
        elif t[0] == "f":
            idx = [w.split("/") for w in t[1:]]
            for k in range(1, len(idx) - 1):   # fan triangulation
                faces.append([idx[0], idx[k], idx[k + 1]])
    # one vertex per (v, vt) pair
    key, p, uv, f = {}, [], [], []
    for tri in faces:
        out = []
        for w in tri:
            vi = int(w[0]) - 1
            ti = int(w[1]) - 1 if len(w) > 1 and w[1] else -1
            if (vi, ti) not in key:
                key[(vi, ti)] = len(p)
                p.append(vs[vi])
                uv.append(vts[ti] if ti >= 0 else [0, 0])
            out.append(key[(vi, ti)])
        f.append(out)
    tex = Image.new("RGBA", (8, 8), (200, 200, 200, 255))
    return [(np.array(p, float), np.array(uv, float), np.array(f, np.int64), tex)]


def merge_parts(parts, atlas_size=2048):
    """One mesh with one texture: textures of several parts are packed into a grid atlas."""
    n = len(parts)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    cell_w, cell_h = atlas_size // cols, atlas_size // rows
    atlas = Image.new("RGBA", (cell_w * cols, cell_h * rows), (128, 128, 128, 255))
    P, UV, F = [], [], []
    base = 0
    for k, (p, uv, f, tex) in enumerate(parts):
        c, r = k % cols, k // cols
        atlas.paste(tex.resize((cell_w, cell_h), Image.Resampling.LANCZOS), (c * cell_w, r * cell_h))
        u = (np.mod(uv[:, 0], 1.0) + c) / cols
        v = (np.mod(uv[:, 1], 1.0) + r) / rows   # glTF/OBJ v: down from the top (glTF) - see to_game
        P.append(p)
        UV.append(np.c_[u, v])
        F.append(f + base)
        base += len(p)
    return np.vstack(P), np.vstack(UV), np.vstack(F), atlas


# ---- processing --------------------------------------------------------------------------------

def decimate(p, uv, f, faces):
    """Quadric edge collapse keeping the texture coordinates (MeshLab)."""
    import pymeshlab
    if len(f) <= faces:
        return p, uv, f
    m = pymeshlab.Mesh(vertex_matrix=p, face_matrix=f.astype(np.int32), v_tex_coords_matrix=uv)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(m)
    ms.compute_texcoord_transfer_vertex_to_wedge()
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_decimation_quadric_edge_collapse_with_texture(targetfacenum=int(faces), qualitythr=0.6,
                                                             preserveboundary=True, optimalplacement=True)
    out = ms.current_mesh()
    vp = out.vertex_matrix()
    vf = out.face_matrix()
    wuv = out.wedge_tex_coord_matrix().reshape(-1, 3, 2)
    # split vertices per distinct (vertex, uv)
    key, P, UV, F = {}, [], [], []
    for fi, tri in enumerate(vf):
        o = []
        for c in range(3):
            k = (int(tri[c]), round(float(wuv[fi, c, 0]), 5), round(float(wuv[fi, c, 1]), 5))
            if k not in key:
                key[k] = len(P)
                P.append(vp[tri[c]])
                UV.append(wuv[fi, c])
            o.append(key[k])
        F.append(o)
    return np.array(P), np.array(UV), np.array(F, np.int64)


def cut_base(p, f, fraction):
    """Remove the faces of a miniature's base: everything below `fraction` of the height (auto if 0:
    the first height slice where the model gets much narrower than at the bottom)."""
    y = p[:, 1]
    lo, hi = y.min(), y.max()
    if fraction == 0:
        r = np.hypot(p[:, 0] - p[:, 0].mean(), p[:, 2] - p[:, 2].mean())
        bottom = r[y < lo + 0.02 * (hi - lo)].max()
        fraction = 0.0
        for t in np.arange(0.01, 0.3, 0.005):
            band = (y > lo + (t - 0.005) * (hi - lo)) & (y <= lo + t * (hi - lo))
            if band.any() and r[band].max() < 0.6 * bottom:
                fraction = t
                break
    cut = lo + fraction * (hi - lo)
    keep = ~(p[f][:, :, 1] < cut).all(axis=1)
    return f[keep], fraction


def to_game(p, uv, f, height, yaw_deg, flip_v):
    """Stand the model on y=0, centre it, scale it and convert to the game's coordinates."""
    used = np.unique(f)
    a = math.radians(yaw_deg)
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    q = p @ rot.T
    lo, hi = q[used].min(axis=0), q[used].max(axis=0)
    s = height / (hi[1] - lo[1])
    q = (q - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) * s
    q[:, 2] = -q[:, 2]                       # right-handed -> left-handed, front +Z -> -Z
    f = f[:, [0, 2, 1]]                      # so the winding is reversed
    uv = uv.copy()
    if flip_v:
        uv[:, 1] = 1 - uv[:, 1]
    # drop unused vertices
    remap = -np.ones(len(q), np.int64)
    remap[used] = np.arange(len(used))
    return q[used], uv[used], remap[f]


def normals_tangents(p, uv, f):
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n = np.zeros_like(p)
    for c in range(3):
        np.add.at(n, f[:, c], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # tangents from the uv gradients
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    d1, d2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    ft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    t = np.zeros_like(p)
    for c in range(3):
        np.add.at(t, f[:, c], ft)
    t -= n * (t * n).sum(axis=1, keepdims=True)
    bad = np.linalg.norm(t, axis=1) < 1e-9
    t[bad] = np.cross(n[bad], [0, 1, 0.001])
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return n, t


# ---- writing -------------------------------------------------------------------------------------

def save_dds_mips(img, path):
    """Uncompressed 32-bit DDS with a full mipmap chain."""
    img = img.convert("RGBA")
    w, h = img.size
    levels = [img]
    while levels[-1].width > 1 or levels[-1].height > 1:
        lw, lh = max(1, levels[-1].width // 2), max(1, levels[-1].height // 2)
        levels.append(levels[-1].resize((lw, lh), Image.Resampling.BOX))
    flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000   # caps height width pitch pixelformat mipmapcount
    caps = 0x1000 | 0x8 | 0x400000                     # texture complex mipmap
    header = struct.pack("<4s7I44s8I5I", b"DDS ", 124, flags, h, w, w * 4, 0, len(levels), b"\x00" * 44,
                         32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000, caps, 0, 0, 0, 0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(header)
        for lv in levels:
            r, g, b, a = lv.split()
            fh.write(Image.merge("RGBA", (b, g, r, a)).tobytes())


def write_unit_mesh(mod_root, name, p, uv, f, diffuse, tint=None, texture_size=1024):
    n, t = normals_tangents(p, uv, f)
    folder = os.path.join(mod_root, MODEL_DIR)
    os.makedirs(folder, exist_ok=True)
    tex = diffuse.convert("RGBA")
    tex.thumbnail((texture_size, texture_size), Image.Resampling.LANCZOS)
    if tint:
        a = np.asarray(tex).astype(np.float32)
        a[..., :3] = a[..., :3] * np.array(tint[:3]) / 255
        tex = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    tex.putalpha(255)
    save_dds_mips(tex, os.path.join(folder, f"{name}_diffuse.dds"))
    save_dds_mips(Image.new("RGBA", (64, 64), (128, 128, 0, 128)), os.path.join(folder, f"{name}_normal.dds"))
    save_dds_mips(Image.new("RGBA", (64, 64), (0, 40, 0, 30)), os.path.join(folder, f"{name}_specular.dds"))
    ta = np.c_[t, np.ones(len(t))]
    mesh = ("mesh", {"p": p.astype(np.float32).ravel().tolist(), "n": n.astype(np.float32).ravel().tolist(),
                     "ta": ta.astype(np.float32).ravel().tolist(), "u0": uv.astype(np.float32).ravel().tolist(),
                     "tri": [int(x) for x in f.ravel()]},
            [("aabb", {"min": p.min(axis=0).astype(float).tolist(), "max": p.max(axis=0).astype(float).tolist()}, []),
             ("material", {"shader": ["PdxMeshAdvanced"], "diff": [f"{name}_diffuse.dds"],
                           "n": [f"{name}_normal.dds"], "spec": [f"{name}_specular.dds"]}, [])])
    root = ("File", {"pdxasset": [1, 0]}, [("object", {}, [(f"{name}:MeshShape", {}, [mesh])])])
    path = os.path.join(folder, f"{name}.mesh")
    pdx_mesh.write(path, root)
    # check it reads back the same
    back = pdx_mesh.read(path)
    assert len(back[2][0][2][0][2][0][1]["tri"]) == f.size
    return path


# ---- preview ----------------------------------------------------------------------------------------

def render(p, uv, f, tex, yaw_deg=0, size=320):
    """Software render (orthographic, z-buffer, textured, lit) for checking the conversion.
    The model's front is -Z in game space; flipping z back to right-handed space puts it at +Z, and
    the camera looks along -Z at it, so a correct model faces the viewer."""
    a = math.radians(yaw_deg)
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    q = p @ rot.T
    # game space is left-handed and the front is -Z: flip z to look at the front
    q = q * [1, 1, -1]
    lo, hi = q.min(axis=0), q.max(axis=0)
    s = (size - 20) / max(hi[0] - lo[0], hi[1] - lo[1])
    sx = (q[:, 0] - (lo[0] + hi[0]) / 2) * s + size / 2
    sy = size - 10 - (q[:, 1] - lo[1]) * s
    img = np.zeros((size, size, 3), np.float32) + 40
    zb = np.full((size, size), -1e9)
    texa = np.asarray(tex.convert("RGB")).astype(np.float32)
    th, tw = texa.shape[:2]
    light = np.array([0.4, 0.6, 0.7])
    light /= np.linalg.norm(light)
    for tri in f[:, [0, 2, 1]]:   # back to right-handed winding for the cross product below
        x, y, z = sx[tri], sy[tri], q[tri, 2]
        nrm = np.cross(q[tri[1]] - q[tri[0]], q[tri[2]] - q[tri[0]])
        if nrm[2] <= 0:
            continue
        shade = 0.35 + 0.65 * max(0.0, float(np.dot(nrm / (np.linalg.norm(nrm) + 1e-12), light)))
        x0, x1 = int(max(0, x.min())), int(min(size - 1, x.max() + 1))
        y0, y1 = int(max(0, y.min())), int(min(size - 1, y.max() + 1))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(d) < 1e-9:
            continue
        w0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
        w1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        win = inside & (zz > sub)
        if not win.any():
            continue
        u = w0 * uv[tri[0], 0] + w1 * uv[tri[1], 0] + w2 * uv[tri[2], 0]
        v = w0 * uv[tri[0], 1] + w1 * uv[tri[1], 1] + w2 * uv[tri[2], 1]
        tx = np.clip((np.mod(u, 1) * tw).astype(int), 0, tw - 1)
        ty = np.clip((np.mod(v, 1) * th).astype(int), 0, th - 1)
        col = texa[ty, tx] * shade
        sub[win] = zz[win]
        img[y0:y1 + 1, x0:x1 + 1][win] = col[win]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def convert(src, mod_root, name, height=8.5, faces=6000, yaw=0.0, cut=None, tint=None, preview=None):
    parts = load_obj(src) if src.lower().endswith(".obj") else load_gltf(src)
    p, uv, f, atlas = merge_parts(parts) if len(parts) > 1 else (parts[0][0], parts[0][1], parts[0][2], parts[0][3])
    if cut is not None:
        f, used = cut_base(p, f, cut)
        print(f"  cut the base below {used:.1%} of the height")
    p, uv, f = decimate(p, uv, f, faces)
    # glTF and OBJ-from-glTF have v going down from the top; OBJ's v goes up
    p, uv, f = to_game(p, uv, f, height, yaw, flip_v=src.lower().endswith(".obj"))
    path = write_unit_mesh(mod_root, name, p, uv, f, atlas, tint)
    if preview:
        sheet = Image.new("RGB", (4 * 320, 320))
        for k, view in enumerate((0, 90, 180, 270)):
            sheet.paste(render(p, uv, f, atlas, view), (k * 320, 0))
        sheet.save(preview)
    print(f"  {name}: {len(f)} triangles, {len(p)} vertices -> {os.path.relpath(path, mod_root)}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("mod_root")
    ap.add_argument("name")
    ap.add_argument("--height", type=float, default=8.5)
    ap.add_argument("--faces", type=int, default=6000)
    ap.add_argument("--yaw", type=float, default=0.0, help="degrees about the vertical, before conversion")
    ap.add_argument("--cut-base", type=float, default=None, help="cut below this height fraction (0 = auto)")
    ap.add_argument("--preview", help="PNG with front/side/back/side renders")
    a = ap.parse_args()
    convert(a.model, a.mod_root, a.name, a.height, a.faces, a.yaw, a.cut_base, preview=a.preview)
