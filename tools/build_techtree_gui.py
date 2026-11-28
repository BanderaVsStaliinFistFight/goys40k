#!/usr/bin/env python3
"""Build interface/countrytechtreeview.gui with the Adeptus Astartes research tab.

HOI4 only shows a research folder if the folder's window and tab button live
inside the base game's "countrytechtreeview" window, so a mod that adds a
folder has to ship a full copy of that file.  The base game changes this file
in most updates, so instead of hand-editing a copy, this script takes the
file from YOUR game install and adds two things:

  * the "astartes_folder" window (tools/techtree_patch/astartes_folder.gui),
    inserted right before the "folder_tabs" window, and
  * the "astartes_folder_tab" button (tools/techtree_patch/astartes_folder_tab.gui),
    appended to "folder_tabs" one slot to the right of the last vanilla tab.

Usage:
    python3 tools/build_techtree_gui.py                      # auto-detect game folder
    python3 tools/build_techtree_gui.py "C:/Program Files (x86)/Steam/steamapps/common/Hearts of Iron IV"
    python3 tools/build_techtree_gui.py path/to/countrytechtreeview.gui

Players never need to run this: the mod ships the built file.  Mod maintainers
run it when a game update changes the base file.  Standard library only.
"""

import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "goys40k")  # the mod folder players install
PATCH_DIR = os.path.join(REPO, "tools", "techtree_patch")
OUT = os.path.join(ROOT, "interface", "countrytechtreeview.gui")
REL = os.path.join("interface", "countrytechtreeview.gui")

CANDIDATE_GAME_DIRS = [
    r"C:\Program Files (x86)\Steam\steamapps\common\Hearts of Iron IV",
    r"C:\Program Files\Steam\steamapps\common\Hearts of Iron IV",
    r"D:\SteamLibrary\steamapps\common\Hearts of Iron IV",
    r"E:\SteamLibrary\steamapps\common\Hearts of Iron IV",
    "~/.steam/steam/steamapps/common/Hearts of Iron IV",
    "~/.local/share/Steam/steamapps/common/Hearts of Iron IV",
    "~/Library/Application Support/Steam/steamapps/common/Hearts of Iron IV",
]

BEGIN_RE = re.compile(r"[ \t]*### GOYS40K BEGIN (\w+) ###.*?### GOYS40K END \1 ###[^\n]*\n?", re.S)


def find_source(arg):
    candidates = [arg] if arg else CANDIDATE_GAME_DIRS
    for c in candidates:
        c = os.path.expanduser(c)
        if os.path.isfile(c):
            return c
        f = os.path.join(c, REL)
        if os.path.isfile(f):
            return f
    if arg:
        sys.exit(f"Could not find countrytechtreeview.gui at or under: {arg}")
    sys.exit("Could not find your Hearts of Iron IV install.  Pass the game folder:\n"
             '  python3 tools/build_techtree_gui.py "<path to Hearts of Iron IV>"')


def code_mask(text):
    """Return a copy of text where comments and quoted strings are blanked out,
    so brace matching only sees real script structure (same length as text)."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "#":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif c == '"':
            out[i] = " "
            i += 1
            while i < n and text[i] != '"' and text[i] != "\n":
                out[i] = " "
                i += 1
            if i < n and text[i] == '"':
                out[i] = " "
                i += 1
        else:
            i += 1
    return "".join(out)


def window_span(text, mask, name, start=0, end=None):
    """Find containerWindowType = { name = "<name>" ... } and return
    (line_start, open_brace, close_brace) indices."""
    end = len(text) if end is None else end
    pat = re.compile(r'name\s*=\s*"?' + re.escape(name) + r'"?\s')
    for m in pat.finditer(text, start, end):
        if mask[m.start()] == " ":  # inside a comment
            continue
        # walk back to the opening brace of the enclosing block
        depth, j = 0, m.start() - 1
        while j >= start:
            ch = mask[j]
            if ch == "}":
                depth += 1
            elif ch == "{":
                if depth == 0:
                    break
                depth -= 1
            j -= 1
        if j < start:
            continue
        head = mask[max(0, j - 60):j]
        if not re.search(r"containerWindowType\s*=\s*$", head, re.I):
            continue
        depth, k = 0, j
        while k < end:
            ch = mask[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        line_start = text.rfind("\n", 0, j) + 1
        return line_start, j, k
    return None


def main():
    src = find_source(sys.argv[1] if len(sys.argv) > 1 else None)
    raw = open(src, "rb").read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig", errors="surrogateescape")
    newline = "\r\n" if "\r\n" in text else "\n"
    text = text.replace("\r\n", "\n")

    # Running on a file that was already patched: drop the old Astartes blocks.
    text = BEGIN_RE.sub("", text)
    text = re.sub(r"\A# (?:Generated by tools/build_techtree_gui\.py|Goys40K: the base game).*\n(?:#.*\n){3}", "", text)
    mask = code_mask(text)

    view = window_span(text, mask, "countrytechtreeview")
    if not view:
        sys.exit("countrytechtreeview window not found - is this the right file?")
    tabs = window_span(text, mask, "folder_tabs", view[1], view[2])
    if not tabs:
        sys.exit('"folder_tabs" window not found inside countrytechtreeview.')

    # Next tab position: one step right of the right-most vanilla tab button.
    tab_block = mask[tabs[1] + 1:tabs[2]]
    parts = re.split(r"(?i)\b(buttonType|iconType|containerWindowType)\s*=\s*\{", tab_block)
    xs = set()
    for kind, body in zip(parts[1::2], parts[2::2]):
        pos = re.search(r"position\s*=\s*\{\s*x\s*=\s*(-?\d+)", body)
        if kind.lower() == "buttontype" and pos:
            xs.add(int(pos.group(1)))
    xs = sorted(xs)
    steps = [b - a for a, b in zip(xs, xs[1:]) if b - a > 20]
    step = min(steps) if steps else 89
    tab_x = (xs[-1] + step) if xs else 22

    folder = open(os.path.join(PATCH_DIR, "astartes_folder.gui"), encoding="utf-8").read()
    tab = open(os.path.join(PATCH_DIR, "astartes_folder_tab.gui"), encoding="utf-8").read()
    tab = tab.replace("@TAB_X@", str(tab_x))
    if "100%%" not in text:  # some versions write percentages with a single %
        folder = folder.replace("%%", "%")

    # Insert the tab button before folder_tabs' closing brace, then the folder
    # window before folder_tabs itself (back to front so indices stay valid).
    close_line = text.rfind("\n", 0, tabs[2]) + 1
    text = text[:close_line] + tab + text[close_line:]
    text = text[:tabs[0]] + folder + text[tabs[0]:]

    header = ("# Goys40K: the base game's interface/countrytechtreeview.gui with the\n"
              "# Adeptus Astartes research tab added between the GOYS40K BEGIN/END markers.\n"
              "# Built by tools/build_techtree_gui.py (only needed when updating the mod\n"
              "# for a new game version - players don't need to run anything).\n")
    out = (header + text).replace("\n", newline)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        if bom:
            f.write(b"\xef\xbb\xbf")
        f.write(out.encode("utf-8", errors="surrogateescape"))
    print(f"Read   {src}")
    print(f"Wrote  {OUT}")
    print(f"Astartes tab placed at x = {tab_x} (vanilla tabs at {xs})")


if __name__ == "__main__":
    main()
