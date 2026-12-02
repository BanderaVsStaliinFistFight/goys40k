#!/usr/bin/env python3
"""Personal build of Goys40K with official Warhammer 40,000 artwork.

The public repository ships its own generated art.  This script builds a
second copy of the mod that uses official artwork from the Warhammer 40k
Fandom wiki (warhammer40k.fandom.com) instead:

  * downloads the images listed in ART_SOURCES into art_cache/ (gitignored),
  * copies goys40k/ to build/goys40k/ (gitignored) and replaces the module,
    technology, equipment, special-project, research-tab and Imperial Cult
    textures (window, national spirits, news picture, flag),
  * replaces the equipment designer with a loadout view that shows the
    artwork of every fitted module (armour, weapons, backpack, wargear),
  * uses the Space Marine unit model made from the Space Marine 2 model by
    tools/build_sm2_marine.py (art_cache/sm2_marine/), if it has been built,
  * uses art_cache/user/imperium_flag.png, if there, as the Imperium's flag,
  * gives the Necron Dynasty official art: Imotekh's portrait, the news event, the national
    spirits and the Sautekh sigil on its flag,
  * writes build/Goys40K-install.zip (goys40k.mod + goys40k/).

The artwork is (c) Games Workshop.  It is for a personal, non-distributed
build only: never commit build/ or art_cache/, and don't upload the ZIP.

    python3 tools/build_official_art.py

Needs Pillow and numpy.
"""

import json
import os
import shutil
import struct
import sys
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cult_art  # noqa: E402
import designer_layout  # noqa: E402
import sp_icons  # noqa: E402
import unit_icons  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD_SRC = os.path.join(REPO, "goys40k")
CACHE = os.path.join(REPO, "art_cache")
BUILD = os.path.join(REPO, "build")
MOD_OUT = os.path.join(BUILD, "goys40k")
WIKI_API = "https://warhammer40k.fandom.com/api.php"
UA = {"User-Agent": "goys40k-personal-mod-build/1.0"}

# key -> file name on warhammer40k.fandom.com
ART_SOURCES = {
    "bolter_mk4": "Mk IV Ultra Bolter 2.jpg",
    "bolter_godwyn": "Godwyn Ultima Pattern Bolter of the Exorcists Chapter.jpg",
    "storm_bolter": "StormBolter.jpg",
    "bolt_rifle": "BoltRifleRender.jpg",
    "sniper_rifle": "Astartes Sniper Rifle.jpg",
    "flamer": "Flamer.jpg",
    "meltagun": "Melta Gun.jpg",
    "plasma_gun": "Plasmagun8.jpg",
    "heavy_bolter": "Accatran Pattern.jpg",
    "missile_launcher": "Soundstrike Pattern Raptors.png",
    "lascannon": "SW Lascannon.png",
    "multi_melta": "MultiMeltaArt.jpg",
    "assault_cannon": "Astartes Mk II Absinia Pattern BA.jpg",
    "combat_knife": "Sol Pattern Combat Knife.jpg",
    "chainsword": "Astartes Chainsword 2.jpg",
    "power_sword": "Ingelldina-Pattern BA.jpg",
    "power_fist": "Powerfist.jpg",
    "lightning_claw": "Talon of Horus.png",
    "thunder_hammer": "Thunder Weapon.jpg",
    "bolt_pistol": "Godwyn-Ultima Bolt Pistol Minotaurs.jpg",
    "hand_flamer": "Phaestos Pattern Flamer WB.jpg",
    "plasma_pistol": "Cato 4.png",
    "inferno_pistol": "Inferno Pistol 'Melta' Pattern.jpg",
    "mk6": "UM Mk6power armor.jpg",
    "mk7": "UM Mk7powerarmor.jpg",
    "mk8": "UM Mk8power armor.jpg",
    "mk10": "MarkXTacticusArmour.png",
    "gravis": "An Inceptor of the Ultramarines Chapter unleashes the wrath of the Emperor.png",
    "terminator": "Standardterminator.JPG",
    "assault_terminator": "UltramarinesAssaultTerminator.jpg",
    "scout": "Raptors Scout Marine.jpg",
    "power_armour_schematic": "Power Armour Schematic.jpg",
    "jump_pack": "WE Assault Vet Mk II.jpg",
    "grenade_harness": "GrenadeHarness.jpg",
    "krak": "Krak Grenade2.jpg",
    "auspex": "Astartes Auspex Type 18.png",
    "vox": "Vox Servo-Skull.png",
    "purity_seals": "Purity Seals variants.jpg",
    "narthecium": "NartheciumPrimaris.png",
    "techmarine": "UM Techmarine.jpg",
    "teleport_homer": "Teleport Homer.png",
    "bolter_ammo": "SpecialIssueBolterAmmunition.png",
    "gene_seed": "Space Marine Implants chart.jpg",
    "crux": "CruxTerminatus8thEdition.png",
    "devastator": "DevastatorSquadAtavian.PNG",
    "power_weapons": "Cato Fall of Damnos-1-.jpg",
    "ultramarines_pad": "Ultramarines Livery.jpg",
    "assault_marine": "AssaultMarineRender.jpg",
    "drop_pod": "DropPod03.png",
    "primaris": "Black Dragons Primaris Intercessor.jpg",
    "tactical_battle": "UM Tactical Squad.png",
    "legion_tactical": "Laertes Tactical Squad.jpg",
    "aquila_gold": "AquilaBlack.jpg",
    # Dreadnoughts
    "dread_mk5_plate": "MarkVDreadnought001.png",
    "dread_mk5_painting": "MarkVUltramarinesDreadnought.jpg",
    "dread_ironclad": "IroncladDreadnought03.jpg",
    "dread_redemptor": "RedemptorDreadnought2.png",
    "dread_venerable": "Avenging Sons Mk IV Venerable Dreadnought.png",
    "plasma_cannon": "Mk XII 'Comet' Pattern Novamarines.jpg",
    "onslaught_gatling": "HeavyOnslaughtGatlingCannon.jpg",
    "dread_power_fist": "ContemptorPowerfist00.png",
    "heavy_flamer": "Heavy Flamer.jpg",
    "chainfist": "DA Chainfist.jpg",
    "hunter_killer": "Hunterkillers1.jpg",
    "grenade_launchers": "GrenadeLaunchersRogueTrader.png",
    "searchlight": "Searchlight.jpg",
    "dread_exploded": "Exploded View Ancient Dreadnought.jpg",
    # Vehicles
    "rhino_painting": "RhinoUltramarinesStrikeForce.png",
    "razorback": "AoF MK VI Razorback.jpg",
    "land_raider_painting": "Land Raider2.png",
    "land_raider_crusader": "LandRaiderCrusader00.png",
    "land_raider_plate": "LandRaiderPhobos0000.png",
    "bike_painting": "SpaceMarineBiker.jpg",
    "attack_bike": "AttackBike05.png",
    "raider_bike_schematic": "RaiderPatternCombatBikeSchematic.png",
    # Imperial Cult
    "golden_throne": "Golden Throne.jpg",
    "imperial_palace": "Imperial Palace Terra2.jpg",
    "emperor_upon_throne": "Emperor Upon Throne.jpg",
    "emperor_master": "Emperor Master of Mankind.jpg",
    "emperor_crusade": "Emperor Great Crusade.jpg",
    "emperor_armour": "The Emperor of Mankind.jpg",
    "missionary_preaching": "Imperial Missionary Preaching.png",
    "missionary": "Imperial Missionary.png",
    "sororitas_icon": "Adeptus Sororitas Icon.jpg",
    "canoness": "Adepta Sororitas Canoness.jpg",
    "saint_celestine": "Saint Celestine.jpg",
    "administratum_icon": "Administratum Icon.png",
    "administratum_medal": "9. Administratum Medal.png",
    "inquisition_logo": "Inquisition Logo.jpg",
    "inquisitor": "Inquisitor-Ordo Xenos.jpg",
    "holy_terra": "Holy Terra.png",
    "adeptus_terra_icon": "Adeptus Terra Icon.png",
    "cathedral": "Imperial Cathedral.jpg",
    "cardinal": "Imperial Cardinal and retinue.jpg",
    "ecclesiarchy_priest": "Ecclesiarchy Priest Cadians.jpg",
    "chaplain_halo": "UM Chaplain Iron Halo.jpg",
    "wolves_crusade": "Great Crusade Wolves.jpg",
    "da_crusade": "Dark Angels - Great Crusade.jpg",
    # Age of the Imperium, Chapter Command, High Lords
    "imperial_commander": "RT-Reporting To The Imperial Commander.jpg",
    "if_banner": "Company Banner of the Imperial Fists 3rd Company.png",
    "chapter_master": "Chapter Master.jpg",
    "librarian": "UM Librarian.png",
    "apothecary": "Primaris Apothecary.jpg",
    "fabricator_general": "Fabricator-General of Mars.png",
    "karamazov": "Karamazov on the Throne of Judgement.jpg",
    "lord_militant": "Lord Militant General Hector Dravere.jpg",
    "scribe": "Scribe.jpg",
    # Chapter symbols
    "ch_ultramarines": "Ultramarines Symbol.png",
    "ch_blood_angels": "Blood Angels Legion Icon.png",
    "ch_space_wolves": "Space-wolves-pad.png",
    "ch_dark_angels": "Dark Angels Chapter Icon.png",
    "ch_imperial_fists": "Imperial Fists Icon.png",
    "ch_white_scars": "White Scars Lightning Icon.png",
    "ch_raven_guard": "Raven Guard Badge.png",
    # Adeptus Mechanicus
    "mars_icon": "Mars Forge World.png",
    "knight_paladin": "Knight Paladin.png",
    "knight_errant": "Knight Errant.jpg",
    "knight_crusader": "Knight Crusader.jpg",
    "knight_castellan": "Knight Castellan Updated.jpg",
    "titan_warhound": "Warhound Scout Titan.jpg",
    "titan_reaver": "Imperial Reaver Titan.jpg",
    "titan_warlord": "Legio Honorum Warlord Titan.png",
    # Primarchs and Chapter battalions
    "u_sanguinary_guard": "Sanguinary Guard.jpg",
    "u_death_company": "Art-death-company.jpg",
    "u_wolf_guard": "Wolf Guard.jpg",
    "u_thunderwolf": "Thunderwolf Cavalry.jpg",
    "u_deathwing": "Deathwing Terminator.jpg",
    "u_ravenwing": "Ravenwing.jpg",
    "u_centurion": "IF Assault Centurion.png",
    "u_fist_veteran": "Imperial Fists Veteran Brother.jpg",
    "u_ws_bikes": "Bike Squadron White Scars.jpg",
    "u_land_speeder": "Land Speeder.jpg",
    "u_rg_assault": "RavenGuardAssaultMarine.jpg",
    # the Necron Dynasty
    # Imperial Laws tabs
    "guard_cadians": "Cadian Shock Troopers combat2.jpg",
    "telepathica_icon": "Adeptus Astra Telepathica Symbol.jpg",
    "arbites_icon": "Arbites Icon.jpg",
    "necron_imotekh": "Imotekh the Stormlord.jpg",
    "necron_damnos": "Fall of Damnos Warriors.jpg",
    "necron_sautekh": "Sautekh.jpg",
    "necron_warrior": "Necron Warrior army.jpg",
    "necron_legion": "Necron Warriors Enmasse2.jpg",
}

# art spec: (source key, options).  Options:
#   crop=(x0,y0,x1,y1) as fractions of the source image
#   bg="white"|"black"  remove the flat background touching the border
#   fit="contain"|"cover"
W = dict(bg="white", fit="contain")
MODULE_ART = {
    "astartes_boltgun": ("bolter_mk4", W),
    "astartes_boltgun_2": ("bolter_godwyn", W),
    "astartes_storm_bolter": ("storm_bolter", W),
    "astartes_bolt_rifle": ("bolt_rifle", dict(W, crop=(0, 0, 1, 0.9))),
    "astartes_sniper_rifle": ("sniper_rifle", W),
    "astartes_flamer": ("flamer", W),
    "astartes_meltagun": ("meltagun", W),
    "astartes_plasma_gun": ("plasma_gun", dict(W, crop=(0.0, 0.19, 1.0, 0.66))),
    "astartes_heavy_bolter": ("heavy_bolter", W),
    "astartes_missile_launcher": ("missile_launcher", W),
    "astartes_lascannon": ("lascannon", W),
    "astartes_multi_melta": ("multi_melta", W),
    "astartes_assault_cannon": ("assault_cannon", W),
    "astartes_combat_knife": ("combat_knife", W),
    "astartes_chainsword": ("chainsword", W),
    "astartes_power_sword": ("power_sword", W),
    "astartes_power_fist": ("power_fist", dict(fit="cover")),
    "astartes_lightning_claws": ("lightning_claw", dict(W, crop=(0.25, 0.18, 0.78, 0.92))),
    "astartes_thunder_hammer": ("thunder_hammer", W),
    "astartes_bolt_pistol": ("bolt_pistol", W),
    "astartes_hand_flamer": ("hand_flamer", W),
    "astartes_plasma_pistol": ("plasma_pistol", dict(W, crop=(0.0, 0.25, 1.0, 0.72))),
    "astartes_inferno_pistol": ("inferno_pistol", W),
    "astartes_mk6_corvus_armour": ("mk6", W),
    "astartes_mk7_aquila_armour": ("mk7", W),
    "astartes_mk8_errant_armour": ("mk8", W),
    "astartes_mk10_tacticus_armour": ("mk10", W),
    "astartes_gravis_armour": ("gravis", dict(fit="cover", crop=(0.25, 0.0, 0.85, 0.85))),
    "astartes_terminator_armour": ("terminator", W),
    "astartes_scout_armour": ("scout", W),
    "astartes_standard_power_pack": ("power_armour_schematic", dict(W, crop=(0.2, 0.2, 0.43, 0.37))),
    "astartes_jump_pack": ("jump_pack", W),
    "astartes_frag_grenades": ("grenade_harness", W),
    "astartes_krak_grenades": ("krak", W),
    "astartes_auspex": ("auspex", W),
    "astartes_vox_caster": ("vox", W),
    "astartes_purity_seals": ("purity_seals", W),
    "astartes_narthecium": ("narthecium", dict(fit="cover")),
    "astartes_servo_arm": ("techmarine", W),
    "astartes_teleport_homer": ("teleport_homer", W),
    "astartes_storm_shield": ("assault_terminator", dict(bg="black", fit="contain")),
    "astartes_kraken_rounds": ("bolter_ammo", dict(W, crop=(0.0, 0.0, 0.27, 1.0))),
    "astartes_vengeance_rounds": ("bolter_ammo", dict(W, crop=(0.24, 0.0, 0.51, 1.0))),
    "astartes_hellfire_rounds": ("bolter_ammo", dict(W, crop=(0.49, 0.0, 0.76, 1.0))),
    # Dreadnought
    "astartes_dread_assault_cannon": ("onslaught_gatling", dict(W, tol=200)),
    "astartes_dread_twin_lascannon": ("lascannon", W),
    "astartes_dread_multi_melta": ("multi_melta", W),
    "astartes_dread_missile_launcher": ("missile_launcher", W),
    "astartes_dread_heavy_plasma_cannon": ("plasma_cannon", W),
    "astartes_dread_macro_plasma_incinerator": ("plasma_gun", dict(W, crop=(0.0, 0.19, 1.0, 0.66))),
    "astartes_dread_heavy_onslaught_gatling": ("onslaught_gatling", dict(W, tol=200, crop=(0.3, 0.0, 1.0, 1.0))),
    "astartes_dread_ccw_storm_bolter": ("dread_power_fist", W),
    "astartes_dread_ccw_heavy_flamer": ("heavy_flamer", dict(fit="cover")),
    "astartes_dread_seismic_hammer": ("dread_ironclad", W),
    "astartes_dread_chainfist": ("chainfist", W),
    "astartes_dread_redemptor_fist": ("dread_power_fist", dict(W, crop=(0.0, 0.3, 1.0, 1.0))),
    "astartes_dread_adamantium_plating": ("dread_exploded", dict(fit="cover", crop=(0.0, 0.08, 0.55, 1.0))),
    "astartes_dread_ironclad_plating": ("dread_ironclad", dict(W, crop=(0.25, 0.0, 0.8, 0.55))),
    "astartes_dread_pilot_battle_brother": ("dread_mk5_plate", dict(W, crop=(0.33, 0.06, 0.67, 0.62))),
    "astartes_dread_pilot_venerable": ("dread_venerable", W),
    "astartes_dread_hunter_killer_missile": ("hunter_killer", W),
    "astartes_dread_ironclad_assault_launchers": ("grenade_launchers", dict(fit="cover", crop=(0.0, 0.0, 0.5, 0.5))),
    "astartes_dread_smoke_launchers": ("grenade_launchers", dict(fit="cover", crop=(0.5, 0.5, 1.0, 1.0))),
    "astartes_dread_searchlight": ("searchlight", dict(fit="cover")),
    "astartes_dread_extra_armour": ("dread_exploded", dict(fit="cover", crop=(0.55, 0.08, 1.0, 1.0))),
    "astartes_dread_machine_spirit": ("techmarine", W),
}

TECH_ART = {
    "astartes_gene_seed": ("gene_seed", dict(fit="cover", crop=(0.15, 0.08, 0.85, 0.62))),
    "astartes_mk7_aquila": ("mk7", dict(W, crop=(0.1, 0.0, 0.9, 0.55))),
    "astartes_tactical_dreadnought": ("crux", W),
    "astartes_mk8_errant": ("mk8", dict(W, crop=(0.1, 0.0, 0.9, 0.55))),
    "astartes_primaris_project": ("primaris", dict(W, crop=(0.1, 0.0, 0.9, 0.6))),
    "astartes_bolt_patterns": ("bolter_godwyn", W),
    "astartes_promethium_and_melta": ("meltagun", W),
    "astartes_plasma_weaponry": ("plasma_gun", dict(W, crop=(0.0, 0.19, 1.0, 0.66))),
    "astartes_heavy_ordnance": ("lascannon", W),
    "astartes_chain_weapons": ("chainsword", W),
    "astartes_power_weapons": ("power_weapons", dict(fit="cover", crop=(0.2, 0.0, 0.8, 0.6))),
    "astartes_relic_weapons": ("thunder_hammer", W),
    "astartes_codex_astartes": ("ultramarines_pad", dict(fit="cover")),
    "astartes_jump_packs": ("assault_marine", W),
    "astartes_drop_pod_assault": ("drop_pod", W),
    "astartes_scout_company": ("scout", dict(W, crop=(0.0, 0.0, 1.0, 0.55))),
    "astartes_apothecarion": ("narthecium", dict(fit="cover")),
    "astartes_armorium": ("techmarine", dict(W, crop=(0.0, 0.0, 1.0, 0.6))),
    "astartes_dreadnoughts": ("dread_mk5_plate", W),
    "astartes_dreadnought_armoury": ("dread_power_fist", W),
    "astartes_ironclad_dreadnought": ("dread_ironclad", W),
    "astartes_redemptor_dreadnought": ("dread_redemptor", dict(fit="cover", crop=(0.1, 0.05, 0.9, 0.75))),
    "astartes_rhino_chassis": ("rhino_painting", dict(fit="cover", crop=(0.3, 0.15, 0.95, 0.9))),
    "astartes_razorback": ("razorback", W),
    "astartes_land_raider_pattern": ("land_raider_painting", dict(fit="cover", crop=(0.2, 0.1, 0.9, 0.9))),
    "astartes_land_raider_crusader": ("land_raider_crusader", dict(fit="cover", crop=(0.15, 0.2, 0.85, 0.9))),
    "astartes_bike_squadrons": ("bike_painting", dict(fit="cover", crop=(0.15, 0.1, 0.85, 0.9))),
    "astartes_attack_bikes": ("attack_bike", dict(fit="cover", crop=(0.1, 0.0, 0.8, 1.0))),
    "astartes_outriders": ("raider_bike_schematic", dict(bg="white", tol=200, fit="contain")),
    "mechanicus_pact_of_mars": ("mars_icon", dict(bg="ink", tint=(214, 60, 44), crop=(0.05, 0.0, 0.95, 0.7))),
    "mechanicus_questoris_knights": ("knight_paladin", dict(fit="cover", crop=(0.25, 0.05, 0.75, 0.75))),
    "mechanicus_knight_patterns": ("knight_crusader", dict(fit="cover", crop=(0.3, 0.05, 0.75, 0.8))),
    "mechanicus_dominus_knights": ("knight_castellan", W),
    "mechanicus_warhound_titan": ("titan_warhound", W),
    "mechanicus_reaver_titan": ("titan_reaver", W),
    "mechanicus_warlord_titan": ("titan_warlord", W),
}

UNIT_ART = {  # unit -> (key, opts): transparent picture for the unit counters
    "space_marine": ("mk7", dict(W, crop=(0.0, 0.0, 1.0, 0.55))),
    "space_marine_mechanized": ("razorback", W),
    "space_marine_bikers": ("raider_bike_schematic", dict(bg="white", tol=200)),
    "astartes_dreadnought_battalion": ("dread_mk5_plate", W),
    "astartes_land_raider_battalion": ("land_raider_plate", W),
    "imperial_knight_battalion": ("knight_castellan", W),
    "titan_battalion": ("titan_reaver", W),
    # Chapter battalions
    "goys40k_victrix_guard": ("mk8", dict(W, crop=(0.0, 0.0, 1.0, 0.6))),
    "goys40k_codex_company": ("razorback", W),
    "goys40k_sanguinary_guard": ("u_sanguinary_guard", dict(W, crop=(0.0, 0.0, 1.0, 0.6))),
    "goys40k_death_company": ("assault_marine", W),
    "goys40k_wolf_guard": ("mk7", dict(W, crop=(0.0, 0.0, 1.0, 0.55))),
    "goys40k_thunderwolf_cavalry": ("raider_bike_schematic", dict(bg="white", tol=200)),
    "goys40k_deathwing": ("u_deathwing", dict(W, crop=(0.0, 0.0, 1.0, 0.6))),
    "goys40k_ravenwing": ("raider_bike_schematic", dict(bg="white", tol=200)),
    "goys40k_fist_veterans": ("u_fist_veteran", dict(W, crop=(0.1, 0.0, 1.0, 0.6))),
    "goys40k_centurion_siege": ("u_centurion", dict(W, crop=(0.17, 0.12, 0.83, 1.0))),
    "goys40k_khans_hunters": ("u_ws_bikes", dict(W, crop=(0.0, 0.0, 0.36, 1.0))),
    "goys40k_stormspeeders": ("u_land_speeder", W),
    "goys40k_shadowstalkers": ("scout", dict(W, crop=(0.0, 0.0, 1.0, 0.55))),
    "goys40k_raptor_squad": ("u_rg_assault", dict(W, crop=(0.0, 0.0, 1.0, 0.6))),
}

CHASSIS_ART = {  # Dreadnought variant -> picture in the designer's centre panel
    "astartes_dreadnought_1": ("dread_mk5_plate", W),
    "astartes_dreadnought_2": ("dread_ironclad", W),
    "astartes_dreadnought_3": ("dread_redemptor", dict(fit="cover", crop=(0.05, 0.0, 0.95, 1.0))),
}

EQUIPMENT_ART = {  # sprite -> (key, opts), 120x64
    "GFX_archetype_astartes_wargear_medium": ("tactical_battle", dict(fit="cover", crop=(0.05, 0.05, 0.95, 0.5))),
    "GFX_astartes_wargear_1_medium": ("legion_tactical", dict(fit="cover", crop=(0.0, 0.08, 1.0, 0.55))),
    "GFX_astartes_wargear_2_medium": ("tactical_battle", dict(fit="cover", crop=(0.05, 0.05, 0.95, 0.5))),
    "GFX_astartes_wargear_3_medium": ("gravis", dict(fit="cover", crop=(0.25, 0.05, 0.9, 0.45))),
    "GFX_archetype_astartes_dreadnought_medium": ("dread_mk5_painting", dict(fit="cover", crop=(0.0, 0.2, 1.0, 0.75))),
    "GFX_astartes_dreadnought_1_medium": ("dread_mk5_painting", dict(fit="cover", crop=(0.0, 0.2, 1.0, 0.75))),
    "GFX_astartes_dreadnought_2_medium": ("dread_ironclad", W),
    "GFX_astartes_dreadnought_3_medium": ("dread_redemptor", dict(fit="cover", crop=(0.0, 0.15, 1.0, 0.65))),
    "GFX_archetype_astartes_rhino_medium": ("rhino_painting", dict(fit="cover", crop=(0.0, 0.2, 1.0, 0.85))),
    "GFX_astartes_rhino_1_medium": ("rhino_painting", dict(fit="cover", crop=(0.0, 0.2, 1.0, 0.85))),
    "GFX_astartes_rhino_2_medium": ("razorback", W),
    "GFX_archetype_astartes_land_raider_medium": ("land_raider_painting", dict(fit="cover", crop=(0.0, 0.15, 1.0, 0.85))),
    "GFX_astartes_land_raider_1_medium": ("land_raider_painting", dict(fit="cover", crop=(0.0, 0.15, 1.0, 0.85))),
    "GFX_astartes_land_raider_2_medium": ("land_raider_crusader", dict(fit="cover", crop=(0.0, 0.2, 1.0, 0.85))),
    "GFX_archetype_astartes_bike_medium": ("bike_painting", dict(fit="cover", crop=(0.0, 0.15, 1.0, 0.85))),
    "GFX_astartes_bike_1_medium": ("bike_painting", dict(fit="cover", crop=(0.0, 0.15, 1.0, 0.85))),
    "GFX_astartes_bike_2_medium": ("attack_bike", dict(fit="cover")),
    "GFX_astartes_bike_3_medium": ("raider_bike_schematic", dict(bg="white", tol=200, fit="contain")),
    "GFX_archetype_mechanicus_knight_medium": ("knight_paladin", dict(fit="cover", crop=(0.0, 0.1, 1.0, 0.75))),
    "GFX_mechanicus_knight_1_medium": ("knight_paladin", dict(fit="cover", crop=(0.0, 0.1, 1.0, 0.75))),
    "GFX_mechanicus_knight_2_medium": ("knight_errant", dict(fit="cover", crop=(0.0, 0.1, 1.0, 0.5))),
    "GFX_mechanicus_knight_3_medium": ("knight_crusader", dict(fit="cover")),
    "GFX_mechanicus_knight_4_medium": ("knight_castellan", W),
    "GFX_archetype_mechanicus_titan_medium": ("titan_warhound", W),
    "GFX_mechanicus_titan_1_medium": ("titan_warhound", W),
    "GFX_mechanicus_titan_2_medium": ("titan_reaver", W),
    "GFX_mechanicus_titan_3_medium": ("titan_warlord", W),
}

PROJECT_ART = {  # sprite -> (key, opts), 161x98
    "GFX_sp_astartes_project_astartes": ("gene_seed", dict(fit="cover", crop=(0.0, 0.05, 1.0, 0.65))),
    "GFX_sp_astartes_primaris_project": ("gravis", dict(fit="cover", crop=(0.1, 0.0, 0.95, 0.6))),
    "GFX_sp_astartes_dreadnought_sarcophagus": ("dread_mk5_painting", dict(fit="cover", crop=(0.0, 0.15, 1.0, 0.7))),
    "GFX_sp_astartes_tactical_dreadnought": ("assault_terminator", dict(fit="cover", crop=(0.1, 0.05, 0.9, 0.6))),
    "GFX_sp_astartes_land_raider_stc": ("land_raider_painting", dict(fit="cover", crop=(0.0, 0.1, 1.0, 0.8))),
    "GFX_sp_mechanicus_questor_imperialis": ("knight_paladin", dict(fit="cover", crop=(0.0, 0.05, 1.0, 0.7))),
    "GFX_sp_mechanicus_dominus_pattern": ("knight_castellan", W),
    "GFX_sp_mechanicus_legio_titanicus": ("titan_warhound", W),
    "GFX_sp_mechanicus_reaver_pattern": ("titan_reaver", W),
    "GFX_sp_mechanicus_warlord_pattern": ("titan_warlord", W),
}

# Imperial Cult window pictures: purpose (see tools/cult_art.py) -> (key, opts).
# bg="ink" turns a dark emblem on white into a silhouette coloured `tint`.
C = lambda *box: dict(fit="cover", crop=box)  # noqa: E731

# The Necron Dynasty (optional pictures of tools/cult_art.py): Imotekh the Stormlord, the warriors at
# Damnos, the Sautekh dynasty's sigil on the flag.
NECRON_ART = {
    "necron_leader": ("necron_imotekh", C(0.02, 0.1, 0.58, 0.6)),
    "necron_news": ("necron_damnos", C(0.0, 0.12, 1.0, 0.72)),
    "necron_reanimation": ("necron_warrior", C(0.18, 0.0, 0.88, 0.55)),
    "necron_legions": ("necron_legion", C(0.0, 0.05, 0.75, 0.95)),
    "necron_flag": ("necron_sautekh", dict(bg="luma", tint=(70, 240, 130), fit="contain",
                                           keep=((0.35, 0.1), (0.64, 0.1), (0.85, 0.35), (0.66, 0.92),
                                                 (0.33, 0.92), (0.14, 0.35)))),
}
INK_GOLD = dict(bg="ink", tint=(232, 190, 92))
CULT_ART = {
    "m_a1": ("missionary_preaching", C(0.28, 0.08, 0.78, 0.75)),
    "m_a2": ("missionary", dict(bg="white")),
    "m_a3": ("sororitas_icon", dict(bg="white")),
    "m_a4": ("emperor_upon_throne", C(0.12, 0.0, 0.88, 0.62)),
    "m_b1": ("da_crusade", C(0.02, 0.0, 0.45, 1.0)),
    "m_b2": ("tactical_battle", C(0.2, 0.0, 0.8, 0.75)),
    "m_b3": ("wolves_crusade", C(0.2, 0.05, 0.8, 0.7)),
    "m_b4": ("emperor_crusade", C(0.3, 0.0, 0.82, 0.78)),
    "m_c1": ("emperor_master", C(0.15, 0.0, 0.85, 0.75)),
    "m_c2": ("administratum_icon", INK_GOLD),
    "m_c3": ("inquisition_logo", C(0.08, 0.08, 0.92, 0.92)),
    "m_c4": ("holy_terra", C(0.3, 0.0, 0.72, 0.95)),
    "d_found": ("adeptus_terra_icon", INK_GOLD),
    "d_shrines": ("cathedral", C(0.42, 0.15, 0.78, 0.85)),
    "d_proclaim": ("emperor_armour", C(0.3, 0.0, 0.8, 0.62)),
    "d_missionaries": ("missionary_preaching", C(0.35, 0.08, 0.72, 0.55)),
    "d_bless": ("chaplain_halo", C(0.15, 0.05, 0.85, 0.85)),
    "d_tithe": ("administratum_medal", dict(bg="white", crop=(0.0, 0.48, 1.0, 1.0))),
    "d_ecclesiarchy": ("cardinal", C(0.2, 0.12, 0.8, 0.6)),
    "d_triumph": ("saint_celestine", C(0.3, 0.0, 0.7, 0.8)),
    "d_purge": ("inquisitor", dict(bg="white")),
    # Imperial Laws tabs
    "law_faith": ("cardinal", C(0.2, 0.0, 0.8, 0.6)),
    "law_tithe": ("administratum_icon", INK_GOLD),
    "law_militarum": ("guard_cadians", C(0.12, 0.0, 0.88, 0.55)),
    "law_astartes": ("chapter_master", C(0.15, 0.0, 0.85, 0.6)),
    "law_mechanicus": ("mars_icon", INK_GOLD),
    "law_inquisition": ("inquisition_logo", C(0.08, 0.08, 0.92, 0.92)),
    "law_telepathica": ("telepathica_icon", INK_GOLD),
    "law_arbites": ("arbites_icon", INK_GOLD),
    "declare": ("adeptus_terra_icon", INK_GOLD),
    "idea_cult": ("ecclesiarchy_priest", C(0.36, 0.18, 0.7, 0.52)),
    "idea_sororitas": ("canoness", C(0.15, 0.0, 0.85, 0.55)),
    "idea_imperium": ("golden_throne", C(0.3, 0.0, 0.7, 1.0)),
    "banner": ("imperial_palace", C(0.0, 0.30, 1.0, 0.62)),
    "category": ("golden_throne", C(0.1, 0.25, 0.9, 0.75)),
    "news": ("emperor_crusade", C(0.0, 0.05, 1.0, 0.62)),
    "project": ("cathedral", dict(fit="cover")),
    # Age of the Imperium
    "m_d1": ("imperial_palace", C(0.3, 0.2, 0.7, 0.8)),
    "m_d2": ("if_banner", dict(bg="white")),
    "m_d3": ("imperial_commander", C(0.1, 0.05, 0.9, 0.6)),
    "m_d4": ("golden_throne", C(0.25, 0.0, 0.75, 1.0)),
    "d_banner": ("if_banner", C(0.1, 0.0, 0.9, 0.5)),
    "d_palace": ("imperial_palace", C(0.35, 0.15, 0.65, 0.85)),
    "idea_eternal": ("golden_throne", C(0.35, 0.1, 0.65, 0.9)),
    "fealty": ("imperial_commander", C(0.0, 0.05, 1.0, 0.7)),
    # Chapters
    "ch_ultramarines": ("ch_ultramarines", C(0.18, 0.0, 0.82, 1.0)),
    "ch_blood_angels": ("ch_blood_angels", dict(bg="white")),
    "ch_space_wolves": ("ch_space_wolves", dict(bg="white")),
    "ch_dark_angels": ("ch_dark_angels", dict(fit="contain")),
    "ch_imperial_fists": ("ch_imperial_fists", dict(fit="contain")),
    "ch_white_scars": ("ch_white_scars", dict(bg="white")),
    "ch_raven_guard": ("ch_raven_guard", dict(bg="white")),
    # Chapter Command
    "command_banner": ("tactical_battle", C(0.0, 0.2, 1.0, 0.55)),
    "idea_command": ("chapter_master", C(0.25, 0.02, 0.75, 0.4)),
    "role_chapter_master": ("chapter_master", C(0.2, 0.0, 0.8, 0.5)),
    "role_chaplain": ("chaplain_halo", C(0.15, 0.05, 0.85, 0.85)),
    "role_librarian": ("librarian", C(0.2, 0.05, 0.8, 0.5)),
    "role_techmarine": ("techmarine", C(0.0, 0.0, 1.0, 0.6)),
    "role_apothecary": ("apothecary", dict(bg="white", crop=(0.15, 0.0, 0.85, 0.65))),
    # High Lords of Terra (portraits: cover, the face is taken from the upper middle)
    "hl_ecclesiarch": ("cardinal", C(0.2, 0.05, 0.8, 0.75)),
    "hl_administratum": ("scribe", C(0.1, 0.0, 0.9, 0.8)),
    "hl_fabricator": ("fabricator_general", C(0.05, 0.0, 0.95, 0.8)),
    "hl_militant": ("lord_militant", C(0.1, 0.05, 0.9, 0.85)),
    "hl_inquisitor": ("karamazov", C(0.15, 0.0, 0.85, 0.7)),
    # Primarchs, Chapter battalions, Chapter Traditions
    "primarch": ("da_crusade", C(0.02, 0.0, 0.45, 1.0)),
    "primarch_banner": ("da_crusade", C(0.0, 0.3, 1.0, 0.55)),
    "idea_traditions": ("if_banner", dict(bg="white")),
    "unit_goys40k_victrix_guard": ("chapter_master", C(0.2, 0.0, 0.8, 0.5)),
    "unit_goys40k_codex_company": ("rhino_painting", C(0.3, 0.15, 0.95, 0.9)),
    "unit_goys40k_sanguinary_guard": ("u_sanguinary_guard", dict(W, crop=(0.0, 0.0, 1.0, 0.7))),
    "unit_goys40k_death_company": ("u_death_company", C(0.3, 0.0, 0.95, 0.65)),
    "unit_goys40k_wolf_guard": ("u_wolf_guard", C(0.2, 0.1, 0.7, 0.9)),
    "unit_goys40k_thunderwolf_cavalry": ("u_thunderwolf", C(0.05, 0.2, 0.55, 0.95)),
    "unit_goys40k_deathwing": ("u_deathwing", W),
    "unit_goys40k_ravenwing": ("u_ravenwing", C(0.45, 0.3, 0.95, 1.0)),
    "unit_goys40k_fist_veterans": ("u_fist_veteran", W),
    "unit_goys40k_centurion_siege": ("u_centurion", dict(W, crop=(0.17, 0.12, 0.83, 1.0))),
    "unit_goys40k_khans_hunters": ("u_ws_bikes", dict(W, crop=(0.0, 0.0, 0.36, 1.0))),
    "unit_goys40k_stormspeeders": ("u_land_speeder", W),
    "unit_goys40k_shadowstalkers": ("scout", W),
    "unit_goys40k_raptor_squad": ("u_rg_assault", W),
}
# the Primarchs' hero battalions: the Chapter symbol on their counters
UNIT_ART.update({f"goys40k_hero_{k[3:]}": v for k, v in CULT_ART.items() if k.startswith("ch_")})

GOLD = (214, 170, 72, 255)
PLATE_BG = (22, 26, 34, 255)

# --------------------------------------------------------------------------

def api(params):
    url = WIKI_API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))


def fetch(key):
    os.makedirs(CACHE, exist_ok=True)
    index_path = os.path.join(CACHE, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    for f in os.listdir(CACHE):
        if os.path.splitext(f)[0] == key:
            if index.get(key) == ART_SOURCES[key]:
                return os.path.join(CACHE, f)
            os.remove(os.path.join(CACHE, f))  # source changed: fetch again
    title = "File:" + ART_SOURCES[key]
    d = api({"action": "query", "titles": title, "prop": "imageinfo", "iiprop": "url"})
    page = list(d["query"]["pages"].values())[0]
    if "imageinfo" not in page:
        sys.exit(f"Image not found on the wiki: {title}")
    url = page["imageinfo"][0]["url"]
    ext = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower() or ".jpg"
    data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
    path = os.path.join(CACHE, key + ext)
    with open(path, "wb") as f:
        f.write(data)
    index[key] = ART_SOURCES[key]
    with open(index_path, "w") as f:
        json.dump(index, f, indent=1)
    time.sleep(0.2)
    print(f"  downloaded {title}")
    return path


def remove_background(img, mode, tol=228):
    """Make the flat white/black background that touches the border transparent."""
    a = np.asarray(img.convert("RGBA")).astype(np.int16)
    rgb = a[..., :3]
    if mode == "white":
        cand = rgb.min(axis=2) >= tol
    else:
        cand = rgb.max(axis=2) <= 255 - tol
    h, w = cand.shape
    seen = np.zeros_like(cand)
    stack = [(y, x) for x in range(w) for y in (0, h - 1) if cand[y, x]]
    stack += [(y, x) for y in range(h) for x in (0, w - 1) if cand[y, x]]
    while stack:
        y, x = stack.pop()
        if seen[y, x] or not cand[y, x]:
            continue
        seen[y, x] = True
        if y > 0:
            stack.append((y - 1, x))
        if y < h - 1:
            stack.append((y + 1, x))
        if x > 0:
            stack.append((y, x - 1))
        if x < w - 1:
            stack.append((y, x + 1))
    alpha = np.where(seen, 0, a[..., 3]).astype(np.uint8)
    out = Image.fromarray(a.astype(np.uint8), "RGBA")
    mask = Image.fromarray(alpha, "L").filter(ImageFilter.GaussianBlur(0.6))
    out.putalpha(mask)
    return out


_loaded = {}


def art(key, opts, max_side=900):
    cache_key = (key, tuple(sorted((k, str(v)) for k, v in opts.items())))
    if cache_key in _loaded:
        return _loaded[cache_key]
    img = Image.open(fetch(key)).convert("RGBA")
    crop = opts.get("crop")
    if crop:
        x0, y0, x1, y1 = crop
        img = img.crop((int(x0 * img.width), int(y0 * img.height),
                        int(x1 * img.width), int(y1 * img.height)))
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.Resampling.LANCZOS)
    if opts.get("bg") == "ink":
        # dark emblem on a light background -> silhouette in the tint colour
        a = np.asarray(img).astype(np.float32)
        lum = a[..., :3].mean(axis=2)
        alpha = np.clip((215.0 - lum) * 1.6, 0, 255) * (a[..., 3] / 255.0)
        out = np.zeros_like(a)
        out[..., :3] = opts.get("tint", (0, 0, 0))
        out[..., 3] = alpha
        img = Image.fromarray(out.astype(np.uint8), "RGBA")
        bbox = img.getchannel("A").point(lambda v: 255 if v > 10 else 0).getbbox()
        if bbox:
            img = img.crop(bbox)
    elif opts.get("bg") == "luma":
        # alpha from brightness: keeps bright artwork (e.g. a gold emblem)
        # and drops a dark, textured background
        a = np.asarray(img).astype(np.float32)
        lum = a[..., :3].max(axis=2)
        a[..., 3] = np.clip((lum - 70.0) * 2.2, 0, 255) * (a[..., 3] / 255.0)
        if opts.get("tint"):                        # the bright lines in one colour (e.g. a glowing sigil)
            a[..., :3] = opts["tint"]
        if opts.get("keep"):                        # only inside this polygon (fractions of the image)
            mask = Image.new("L", img.size, 0)
            ImageDraw.Draw(mask).polygon([(x * img.width, y * img.height) for x, y in opts["keep"]], fill=255)
            a[..., 3] *= np.asarray(mask).astype(np.float32) / 255
        img = Image.fromarray(a.astype(np.uint8), "RGBA")
    elif opts.get("bg"):
        img = remove_background(img, opts["bg"], opts.get("tol", 228))
        bbox = img.getchannel("A").point(lambda v: 255 if v > 10 else 0).getbbox()
        if bbox:
            img = img.crop(bbox)
    _loaded[cache_key] = img
    return img


def fit(img, w, h, mode="contain", pad=0):
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bw, bh = w - 2 * pad, h - 2 * pad
    if mode == "cover":
        s = max(bw / img.width, bh / img.height)
        r = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                       Image.Resampling.LANCZOS)
        x, y = (r.width - bw) // 2, (r.height - bh) // 2
        r = r.crop((x, y, x + bw, y + bh))
        out.alpha_composite(r, (pad, pad))
    else:
        s = min(bw / img.width, bh / img.height)
        r = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                       Image.Resampling.LANCZOS)
        out.alpha_composite(r, (pad + (bw - r.width) // 2, pad + (bh - r.height) // 2))
    return out


def framed(img, w, h, mode, radius=None, border=GOLD, bg=PLATE_BG, pad=None):
    """Artwork on a dark plate with a gold rim (the game's icon frame style)."""
    radius = radius if radius is not None else max(3, min(w, h) // 8)
    pad = pad if pad is not None else max(2, min(w, h) // 14)
    plate = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(plate)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=bg)
    inner = fit(img, w - 2, h - 2, mode, pad=0 if mode == "cover" else pad)
    mask = Image.new("L", (w - 2, h - 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 3, h - 3], radius=max(1, radius - 1), fill=255)
    inner.putalpha(ImageChopsMultiply(inner.getchannel("A"), mask))  # clip to the rounded plate
    plate.alpha_composite(inner, (1, 1))
    ImageDraw.Draw(plate).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, outline=border,
                                            width=max(1, min(w, h) // 30))
    return plate


def ImageChopsMultiply(a, b):
    from PIL import ImageChops
    return ImageChops.multiply(a, b)


def save_dds(img, path):
    img = img.convert("RGBA")
    w, h = img.size
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = struct.pack("<4s7I44s8I5I", b"DDS ", 124, 0x100F, h, w, w * 4, 0, 0, b"\x00" * 44,
                         32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000,
                         0x1000, 0, 0, 0, 0)
    r, g, b, a = img.split()
    with open(path, "wb") as f:
        f.write(header)
        f.write(Image.merge("RGBA", (b, g, r, a)).tobytes())


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
              "C:/Windows/Fonts/timesbd.ttf", "/Library/Fonts/Times New Roman Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# --------------------------------------------------------------------------

def sprite_textures():
    """sprite name -> texture path, from the mod's generated .gfx file."""
    import re
    text = open(os.path.join(MOD_SRC, "interface", "goys40k_astartes.gfx"), encoding="utf-8").read()
    return dict(re.findall(r'name = "([^"]+)"\s*textureFile = "([^"]+)"', text))


def build_textures(tex):
    def out(sprite, img):
        save_dds(img, os.path.join(MOD_OUT, tex[sprite]))

    for module, (key, opts) in MODULE_ART.items():
        out(f"GFX_EMI_{module}", framed(art(key, opts), 68, 42, opts.get("fit", "contain")))
    for t, (key, opts) in TECH_ART.items():
        out(f"GFX_{t}_medium", framed(art(key, opts), 64, 64, opts.get("fit", "contain")))
    for sprite, (key, opts) in EQUIPMENT_ART.items():
        out(sprite, framed(art(key, opts), 120, 64, opts.get("fit", "contain"), radius=5))
    for sprite, (key, opts) in PROJECT_ART.items():
        out(sprite, framed(art(key, opts), 161, 98, opts.get("fit", "contain"), radius=6))

    # Unit counters: official art for the pictorial frame, NATO symbol frame.
    for unit, (key, opts) in UNIT_ART.items():
        picture = art(key, opts)
        if unit in unit_icons.HERO_UNITS:   # the Primarch: the Chapter symbol in a laurel wreath
            picture = cult_art.laurel_emblem((picture, opts.get("fit", "contain")))
        medium, small = unit_icons.counters(unit, picture)
        out(f"GFX_unit_{unit}_icon_medium", medium)
        out(f"GFX_unit_{unit}_icon_medium_white", small)

    # Adeptus Astartes specialization sprites from the Imperial Aquila.
    sp_icon, sp_pins, sp_tag = sp_icons.specialization_sprites(
        art("aquila_gold", dict(bg="luma", crop=(0.15, 0.1, 0.85, 0.9))))
    out("GFX_specialization_astartes", sp_icon)
    out("GFX_mapicon_facility_specialization_astartes", sp_pins)
    out("GFX_technology_specialization_astartes", sp_tag)

    # Adeptus Mechanicus specialization sprites from the cog-skull of Mars.
    sp_icon, sp_pins, sp_tag = sp_icons.specialization_sprites(
        art("mars_icon", dict(bg="ink", tint=(214, 60, 44), crop=(0.05, 0.0, 0.95, 0.7))))
    out("GFX_specialization_mechanicus", sp_icon)
    out("GFX_mapicon_facility_specialization_mechanicus", sp_pins)
    out("GFX_technology_specialization_mechanicus", sp_tag)

    # Research tab: the Imperial Aquila, two frames (selected / normal).
    eagle = art("aquila_gold", dict(bg="luma", crop=(0.15, 0.1, 0.85, 0.9)))
    frames = Image.new("RGBA", (182, 61), (0, 0, 0, 0))
    for i, (inset, bright) in enumerate(((2, 1.0), (5, 0.75))):
        f = Image.new("RGBA", (91, 61), (0, 0, 0, 0))
        d = ImageDraw.Draw(f)
        d.rounded_rectangle([inset, inset, 90 - inset, 60 - 2], radius=6, fill=(14, 15, 19, 255),
                            outline=(110, 92, 48, 255) if i == 0 else (70, 70, 74, 255), width=2)
        e = fit(eagle, 91 - 2 * inset - 12, 61 - inset - 14)
        if bright < 1:
            e = Image.fromarray((np.asarray(e).astype(np.float32) * [bright, bright, bright, 1]).astype(np.uint8))
        f.alpha_composite(e, (inset + 6, inset + 6))
        frames.alpha_composite(f, (i * 91, 0))
    out("GFX_astartes_folder_tab", frames)

    # Research tab watermark: faint Aquila.
    wm = fit(eagle, 540, 324)
    a = np.asarray(wm).astype(np.float32)
    a[..., 3] *= 0.10
    out("GFX_astartes_techtree_watermark", Image.fromarray(a.astype(np.uint8)))


def build_cult():
    """Imperial Cult window, national spirits, news picture and flags with official art."""
    pictures = {p: (art(key, opts), opts.get("fit", "contain")) for p, (key, opts) in CULT_ART.items()}
    for purpose, (key, opts) in NECRON_ART.items():                # the Necron Dynasty
        pictures[purpose] = (art(key, opts), opts.get("fit", "contain"))
    flag = os.path.join(CACHE, "user", "imperium_flag.png")      # a picture of the Imperium's flag, if given
    if os.path.exists(flag):
        pictures["flag_image"] = (Image.open(flag).convert("RGBA"), "cover")
    cult_art.build(MOD_OUT, pictures)


def build_thumbnail():
    size = 256
    img = framed(art("tactical_battle", dict(fit="cover", crop=(0.0, 0.0, 1.0, 0.7))), size, size,
                 "cover", radius=0, border=(0, 0, 0, 0))
    eagle = art("aquila_gold", dict(bg="luma", crop=(0.15, 0.1, 0.85, 0.9)))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 204, size, size], fill=(8, 8, 12, 230))
    img.alpha_composite(fit(eagle, 70, 34), (93, 206))
    d.text((size // 2, 247), "ADEPTUS ASTARTES", font=font(19), fill=(240, 205, 120, 255),
           anchor="ms", stroke_width=1, stroke_fill=(0, 0, 0, 255))
    img.convert("RGB").save(os.path.join(MOD_OUT, "thumbnail.png"))


def build_designers():
    """Loadout views (shared layouts in designer_layout.py) with the fitted modules' artwork."""
    sprites = []
    eq_dir = os.path.join(MOD_SRC, "common", "units", "equipment")
    module_cat = {}
    for f in sorted(os.listdir(os.path.join(eq_dir, "modules"))):
        if f.startswith("goys40k_"):
            module_cat.update(designer_layout.read_module_categories(
                open(os.path.join(eq_dir, "modules", f), encoding="utf-8").read()))
    eagle = art("aquila_gold", dict(bg="luma", crop=(0.15, 0.1, 0.85, 0.9)))

    def frames(panels):
        base = Image.new("RGBA", (designer_layout.W, designer_layout.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(base)
        for x0, y0, x1, y1 in panels.values():
            d.rounded_rectangle([x0, y0, x1, y1], radius=5, fill=(8, 11, 18, 165),
                                outline=(170, 136, 60, 200), width=1)
        wm = np.asarray(fit(eagle, 150, 80)).astype(np.float32)
        wm[..., 3] *= 0.18
        base.alpha_composite(Image.fromarray(wm.astype(np.uint8)), (179, 84))

        def hl(w, h):
            g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(g).rounded_rectangle([1, 1, w - 2, h - 2], radius=6,
                                                outline=(255, 214, 110, 255), width=3)
            return Image.alpha_composite(g.filter(ImageFilter.GaussianBlur(2)), g)
        return base, hl

    def panel_art(key, opts, w, h):
        img = fit(art(key, opts), w, h, opts.get("fit", "contain"), pad=0)
        if opts.get("fit") == "cover":
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=4, fill=255)
            img.putalpha(ImageChopsMultiply(img.getchannel("A"), mask))
        return img

    def sprite(name, img):
        rel = f"gfx/interface/goys40k/designer_art/{name[4:].lower()}.dds"
        save_dds(img, os.path.join(MOD_OUT, rel))
        sprites.append((name, rel))
        return name

    for archetype, eq_file, variants in (
            ("astartes_wargear", "goys40k_astartes_wargear.txt", []),
            ("astartes_dreadnought", "goys40k_astartes_dreadnought.txt", list(CHASSIS_ART))):
        slot_cats = designer_layout.read_slots(open(os.path.join(eq_dir, eq_file), encoding="utf-8").read(),
                                               archetype)
        gui = designer_layout.build(
            archetype, variants, slot_cats, module_cat,
            lambda m, w, h: panel_art(*MODULE_ART[m], w, h),
            lambda v, w, h: panel_art(*CHASSIS_ART[v], w, h),
            frames, sprite)
        with open(os.path.join(MOD_OUT, "interface", "equipmentdesigner", "tanks", f"goys40k_{archetype}.gui"),
                  "w", encoding="utf-8", newline="\n") as f:
            f.write(gui)

    gfx = ["# Generated by tools/build_official_art.py (personal build).", "", "spriteTypes = {"]
    for name, rel in sprites:
        gfx += ["\tspriteType = {", f'\t\tname = "{name}"', f'\t\ttextureFile = "{rel}"',
                "\t\tlegacy_lazy_load = no", "\t}"]
    gfx.append("}")
    with open(os.path.join(MOD_OUT, "interface", "goys40k_astartes_designer_art.gfx"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write("\n".join(gfx) + "\n")
    # The generated designer art of the public build is not used here.
    import re
    for d in ("designer", "designer_dreadnought"):
        shutil.rmtree(os.path.join(MOD_OUT, "gfx", "interface", "goys40k", d), ignore_errors=True)
    gfx_main = os.path.join(MOD_OUT, "interface", "goys40k_astartes.gfx")
    text = open(gfx_main, encoding="utf-8").read()
    text = re.sub(r'\tspriteType = \{\n\t\tname = "(GFX_astartes_bp_|GFX_astartes_dreadnought_ld_|GFX_astartes_dreadnought_\d_ld_)[^"]*"\n[^}]*\}\n',
                  "", text)
    with open(gfx_main, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def use_sm2_model():
    """The Space Marine unit model converted from the Space Marine 2 model (tools/build_sm2_marine.py)
    replaces the mod's own."""
    src = os.path.join(CACHE, "sm2_marine")
    names = ["space_marine.mesh"] + [f"space_marine_{k}.dds" for k in ("diffuse", "normal", "specular")]
    if not all(os.path.exists(os.path.join(src, n)) for n in names):
        print("  (no art_cache/sm2_marine: keeping the mod's own Space Marine model)")
        return
    dst = os.path.join(MOD_OUT, "gfx", "models", "units", "goys40k")
    for n in names:
        shutil.copy2(os.path.join(src, n), os.path.join(dst, n))
    print("  Space Marine unit model: the Space Marine 2 model")


def write_credits():
    lines = ["Goys40K personal build - artwork credits", "",
             "Warhammer 40,000 artwork (c) Games Workshop Limited, taken from the",
             "Warhammer 40k Fandom wiki (https://warhammer40k.fandom.com). Included",
             "for personal, non-commercial use only. Do not redistribute this build.", ""]
    if os.path.exists(os.path.join(CACHE, "sm2_marine", "space_marine.mesh")):
        lines += ["Space Marine unit model: made from the Space Marine 2 battle-brother model",
                  "(c) Saber Interactive / Focus Entertainment / Games Workshop.", ""]
    for key, name in sorted(ART_SOURCES.items()):
        lines.append(f"{key:24s} https://warhammer40k.fandom.com/wiki/File:{urllib.parse.quote(name.replace(' ', '_'))}")
    with open(os.path.join(MOD_OUT, "ART_CREDITS.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    print("Fetching artwork...")
    for key in ART_SOURCES:
        fetch(key)
    shutil.rmtree(MOD_OUT, ignore_errors=True)
    shutil.copytree(MOD_SRC, MOD_OUT)
    tex = sprite_textures()
    print("Rendering textures...")
    build_textures(tex)
    build_cult()
    build_thumbnail()
    print("Building equipment designer loadout views...")
    build_designers()
    use_sm2_model()
    write_credits()
    zpath = os.path.join(BUILD, "Goys40K-install.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(REPO, "goys40k.mod"), "goys40k.mod")
        for d, _, files in os.walk(MOD_OUT):
            for f in sorted(files):
                p = os.path.join(d, f)
                z.write(p, os.path.relpath(p, BUILD).replace(os.sep, "/"))
    print(f"Wrote {MOD_OUT}")
    print(f"Wrote {zpath}")


if __name__ == "__main__":
    main()
