# Goys40K: Adeptus Astartes

A Hearts of Iron IV mod that adds **Space Marines**:

- **Space Marines battalion** (`space_marine`): an elite infantry battalion of 100 gene-forged warriors. It uses very little manpower but needs expensive wargear, trains slowly and eats a lot of supply. It can be dropped by air ("drop pods"), and it gets terrain bonuses everywhere.
- **Customisable wargear in the equipment designer**: "Astartes Wargear" is a designable equipment type that opens in the No Step Back designer. You choose:
  | Slot | Options |
  |---|---|
  | Primary weapon | Boltgun, Godwyn-De'az Boltgun, Storm Bolter, Bolt Rifle, Sniper Rifle, Flamer, Meltagun, Plasma Gun, Heavy Bolter, Missile Launcher, Lascannon, Multi-Melta, Assault Cannon |
  | Melee weapon | Combat Knife, Chainsword, Power Sword, Power Fist, Lightning Claws, Thunder Hammer |
  | Armour | Mk VI Corvus, Mk VII Aquila, Mk VIII Errant, Mk X Tacticus, Mk X Gravis, Tactical Dreadnought (Terminator), Scout Armour |
  | Backpack | Power Pack, Jump Pack |
  | Sidearm (optional) | Bolt Pistol, Hand Flamer, Plasma Pistol, Inferno Pistol |
  | Wargear ×4 (optional) | Frag/Krak Grenades, Auspex, Vox-Caster, Purity Seals, Narthecium, Servo-Arm, Teleport Homer, Storm Shield, Kraken/Vengeance/Hellfire bolts |

  Every module changes the design's stats and cost. Some combinations are blocked: jump packs can't be used with heavy weapons or Terminator armour, and storm shields can't be used with heavy weapons. You can fit only one shield and one type of special ammunition. The blueprint in the designer changes with your choices: the body changes with the armour, and the primary weapon, backpack, sidearm and shield are drawn on the figure.
- **Adeptus Astartes research tab**: 18 technologies in their own research folder.

  ```
        Power Armour  │ Ranged               │ Close Combat   │ Chapter             │ Scouts & Specialists
  1936  Gene-Seed Implantation (root: unlocks the battalion and Crusade wargear)
  1938  Mk VII Aquila │ Bolt Weapon Patterns │ Chain Weapons  │ Codex Astartes      │ 10th Company
  1940  Terminator    │ Promethium & Melta   │ Power Weapons  │ Jump Packs          │ Apothecarion
  1942  Mk VIII       │ Plasma Weaponry      │ Relic Weapons  │ Drop Pod Assault    │ Armorium
  1944  Primaris      │ Heavy Ordnance       │                │                     │
  ```
  Most techs unlock wargear modules. Gene-Seed, Codex Astartes and Primaris also unlock the three wargear patterns (base designs). Codex, Drop Pod Assault, Apothecarion, Armorium and Primaris also give stat bonuses to the Space Marine battalion.

## Example designs

Per set of wargear (a battalion needs 100 sets), before technology and doctrine bonuses:

| Design | Soft | Hard | Pierce | Defense | Breakthrough | Armor | Hardness | Speed | IC / set |
|---|---|---|---|---|---|---|---|---|---|
| Crusade Tactical (default) | 20 | 2 | 16 | 27 | 20 | 25 | 30% | 5.0 | 2.99 |
| Codex Tactical | 26 | 6 | 35 | 40 | 29 | 30 | 35% | 5.5 | 3.67 |
| Assault (jump pack + flamer) | 31 | 4 | 23 | 35 | 38 | 30 | 35% | 7.5 | 3.95 |
| Devastator (lascannon) | 9 | 23 | 120 | 44 | 25 | 36 | 38% | 4.7 | 4.54 |
| Terminator | 24 | 9 | 47 | 59 | 41 | 65 | 65% | 3.8 | 6.22 |
| Primaris Intercessor | 28 | 7 | 41 | 52 | 34 | 40 | 40% | 6.5 | 4.67 |

For comparison, 1936 infantry equipment has 6 soft attack, 22 defense and 3 breakthrough, and costs 0.5 IC.

## Installation

1. Put this repository in your HOI4 mod folder as `goys40k`:
   - Windows: `Documents\Paradox Interactive\Hearts of Iron IV\mod\goys40k`
   - Linux: `~/.local/share/Paradox Interactive/Hearts of Iron IV/mod/goys40k`
   - macOS: `~/Documents/Paradox Interactive/Hearts of Iron IV/mod/goys40k`
2. Copy `goys40k.mod` from the repository into the `mod` folder next to it, so you have `mod/goys40k.mod` and `mod/goys40k/`.
3. **Recommended: build the research-tab GUI for your exact game version** (needs Python 3):
   ```bash
   python3 tools/build_techtree_gui.py "C:/Program Files (x86)/Steam/steamapps/common/Hearts of Iron IV"
   ```
   With no argument, the script tries the usual Steam install paths. Run it again after every game update. See [Research tab compatibility](#research-tab-compatibility) for why.
4. Enable "Goys40K: Adeptus Astartes" in your playset in the launcher.

The equipment designer needs the **No Step Back** DLC. Without it, you can still research and build Space Marines, but you can only produce the three default designs.

## How to play

1. Open research and go to the **Adeptus Astartes** tab. Research **Gene-Seed Implantation**.
2. Open the production screen. Under the armour/tank equipment, create a new design using the **Astartes Wargear** pattern and fit armour, weapons and wargear. This uses army experience like tank design does.
3. Add **Space Marines** battalions to a division template and produce your design.

## Research tab compatibility

HOI4 only shows a research folder if its window is inside the base game's `interface/countrytechtreeview.gui`, so this mod has to override that file. It doesn't hand-edit a copy. Instead, `tools/build_techtree_gui.py` takes the base game's file and inserts two blocks:

- the `astartes_folder` window from `tools/techtree_patch/astartes_folder.gui`;
- the tab button from `tools/techtree_patch/astartes_folder_tab.gui`, placed to the right of the last vanilla tab.

The copy shipped in `interface/countrytechtreeview.gui` was built from a reconstructed base-game file. That file is the newest unmodified vanilla copy I could find, plus the infantry folder's Rangers row from 1.19/1.20. It should work, but **run the script against your own install** so the other research tabs exactly match your game version.

If you also use another mod that overrides `countrytechtreeview.gui`, point the script at that mod's file to make a combined version:

```bash
python3 tools/build_techtree_gui.py "path/to/other_mod/interface/countrytechtreeview.gui"
```

## Files

| Path | What it is |
|---|---|
| `common/units/goys40k_space_marines.txt` | Space Marine battalion |
| `common/units/equipment/goys40k_astartes_wargear.txt` | Designable wargear: slots, defaults, limits, the three patterns |
| `common/units/equipment/modules/goys40k_astartes_modules.txt` | All 44 wargear modules and their stats |
| `common/technologies/goys40k_astartes.txt` | The 18 technologies |
| `common/technology_tags/goys40k_technology_tags.txt` | Research folder and category |
| `interface/goys40k_astartes_techtree.gui` | Research item templates for the new tab |
| `interface/countrytechtreeview.gui` | Generated: vanilla research screen + Astartes tab |
| `interface/equipmentdesigner/tanks/goys40k_astartes_wargear.gui` | Generated: equipment designer blueprint layout |
| `interface/goys40k_astartes.gfx`, `gfx/interface/goys40k/` | Generated: sprites and textures |
| `localisation/english/goys40k_astartes_l_english.yml` | English text |

## Tools

All tools need only Python 3; `generate_art.py` also needs Pillow (`pip install pillow`).

- `python3 tools/validate.py` parses every file and cross-checks all references: slots and categories, tech unlocks, tech layout, localisation, sprites and textures. Run it after any change.
- `python3 tools/generate_art.py` redraws all icons, the research tab, the equipment pictures, the designer blueprint and `thumbnail.png`. It writes `interface/goys40k_astartes.gfx` and the designer `.gui`. Run it after adding a module or a tech, and add a glyph for it in `MODULE_GLYPHS` / `TECH_GLYPHS`.
- `python3 tools/build_techtree_gui.py [game folder or .gui file]` rebuilds the research screen GUI (see above).

## Adding a new module

1. Add it to `goys40k_astartes_modules.txt` with a `category` that one of the slots allows.
2. Unlock it in a tech's `enable_equipment_modules`.
3. Add `<module>` and `<module>_desc` to the localisation file.
4. Add an icon mapping in `tools/generate_art.py`, run it, then run `tools/validate.py`.

## Status

The mod has not been loaded in the game yet. All files pass `tools/validate.py`, and the syntax follows the base game's own files (NSB tank chassis/modules, research GUI, equipment designer documentation). If something looks off in-game, check `Documents/Paradox Interactive/Hearts of Iron IV/logs/error.log` for lines mentioning `astartes`.
