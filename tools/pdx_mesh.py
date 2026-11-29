"""Reader/writer for Paradox's binary 3D asset format (.mesh), used by tools/build_marine_model.py.

Layout: the magic b"@@b@", then a flat stream of
  objects     "[" * depth + name + b"\\0"          (depth 1 = top level)
  properties  "!" + len(name) byte + name + type + count (uint32) + values
              type "i": int32 values, "f": float32 values,
              "s": per string a uint32 byte length (with the closing NUL) and the bytes
A property belongs to the object opened last.  read() returns a tree of Node; write(read(x))
reproduces x byte for byte (checked on the base game meshes).
"""

import struct


class Node:
    def __init__(self, name, depth):
        self.name, self.depth = name, depth
        self.props = []      # [(name, type, values)]
        self.children = []

    def prop(self, name):
        for n, _, v in self.props:
            if n == name:
                return v
        return None

    def child(self, name):
        return next((c for c in self.children if c.name == name), None)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


def read(data):
    assert data[:4] == b"@@b@", "not a binary PDX asset"
    root = Node("", 0)
    stack = [root]
    pos = 4
    while pos < len(data):
        c = data[pos]
        if c == ord("!"):
            n = data[pos + 1]
            name = data[pos + 2:pos + 2 + n].decode("latin-1")
            pos += 2 + n
            t = chr(data[pos])
            count = struct.unpack_from("<I", data, pos + 1)[0]
            pos += 5
            if t == "i":
                vals = list(struct.unpack_from(f"<{count}i", data, pos))
                pos += 4 * count
            elif t == "f":
                vals = list(struct.unpack_from(f"<{count}f", data, pos))
                pos += 4 * count
            elif t == "s":
                vals = []
                for _ in range(count):
                    ln = struct.unpack_from("<I", data, pos)[0]
                    vals.append(data[pos + 4:pos + 4 + ln].rstrip(b"\0").decode("latin-1"))
                    pos += 4 + ln
            else:
                raise ValueError(f"unknown property type {t!r} at {pos}")
            stack[-1].props.append((name, t, vals))
        elif c == ord("["):
            depth = 0
            while data[pos] == ord("["):
                depth += 1
                pos += 1
            end = data.index(b"\0", pos)
            node = Node(data[pos:end].decode("latin-1"), depth)
            pos = end + 1
            while stack[-1].depth >= depth:
                stack.pop()
            stack[-1].children.append(node)
            stack.append(node)
        else:
            raise ValueError(f"unexpected byte {c} at {pos}")
    return root


def _write_node(node, out):
    if node.depth:
        out += b"[" * node.depth + node.name.encode("latin-1") + b"\0"
    for name, t, vals in node.props:
        nb = name.encode("latin-1")
        out += b"!" + bytes([len(nb)]) + nb + t.encode() + struct.pack("<I", len(vals))
        if t == "i":
            out += struct.pack(f"<{len(vals)}i", *vals)
        elif t == "f":
            out += struct.pack(f"<{len(vals)}f", *vals)
        else:
            for v in vals:
                b = v.encode("latin-1") + b"\0"
                out += struct.pack("<I", len(b)) + b
    for c in node.children:
        _write_node(c, out)


def write(root):
    out = bytearray(b"@@b@")
    _write_node(root, out)
    return bytes(out)


def dump(root, max_vals=6):
    lines = []
    for n in root.walk():
        if n.depth:
            lines.append("  " * (n.depth - 1) + f"[{n.name}]")
        for name, t, vals in n.props:
            v = vals if len(vals) <= max_vals else vals[:max_vals] + ["..."]
            lines.append("  " * n.depth + f"!{name}:{t}[{len(vals)}] {v}")
    return "\n".join(lines)
