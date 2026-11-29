"""Content of the seven Space Marine Chapters, used by tools/build_imperial_cult.py.

Per Chapter:
  units     two special battalions, unlocked by the Chapter's missions
  primarch  the Primarch (Primarch screen): a general elevated as Primarch leaves the general staff and
            fights as a hero at the head of his own division.  skills: added to the general's skills,
            which scale the hero battalion; modifier: national bonus while he is in the field;
            hero: the hero battalion (base, stats as in a battalion, picture glyph)
  missions  six Chapter missions (Chapter tab, once the Chapter is chosen):

      col 0           col 1              col 2
      1 first unit    3 doctrine         5 the Primarch
      2 honours       4 second unit      6 capstone
      (4 also needs 1; 6 needs 2, 4 and 5)

Requirements are (trigger, text) pairs; rewards are tuples turned into script
and text by the generator:
  ("unit", unit_id)                     unlock the battalion
  ("unit_bonus", unit_id, {stat: v})    permanent bonus to that battalion
  ("trad", {modifier: v})               Chapter traditions national modifier
  ("primarch_skill", n)                 hero battalion: +25% x n soft attack, hard attack and defense
  ("xp", n) / ("war_support", v) / ("stability", v)
Texts may use $key$ for other localisation keys: the generator writes the text in.
"""

# ---- requirement helpers ----------------------------------------------------------------------

def tech(t):
    return (f"has_tech = {t}", f"Researched §Y${t}$§!")


def xp(n):
    return (f"has_army_experience > {n - 1}", f"At least §Y{n}§! £army_experience Army Experience")


def battalions(unit, n):
    return (f"check_variable = {{ num_battalions_with_type@{unit} > {n - 0.01:g} }}",
            f"At least §Y{n}§! battalions of §Y${unit}$§! in our divisions")


def divisions(n):
    return (f"has_army_size = {{ size > {n - 1} }}", f"At least §Y{n}§! divisions")


def states(n):
    return (f"num_of_controlled_states > {n - 1}", f"Control at least §Y{n}§! states")


def stability(p):
    return (f"has_stability > {p / 100 - 0.001:g}", f"At least §Y{p}%§! Stability")


def war_support(p):
    return (f"has_war_support > {p / 100 - 0.001:g}", f"At least §Y{p}%§! War Support")


PRIMARCH = ("has_country_flag = goys40k_primarch_elevated", "Our Primarch has returned (§YPrimarch§! screen)")
AT_WAR_OR_XP = ("OR = { has_war = yes has_army_experience > 74 }", "At war, or at least §Y75§! £army_experience Army Experience")
BASTION = ("any_owned_state = { goys40k_bastion > 0 }", "Built a §YBastion-Fortress§!")


# ---- battalion templates ------------------------------------------------------------------------
# base: infantry | jump | terminator | bike | mechanized

UNIT_BASES = {
    "infantry": dict(type="infantry", group="infantry", sprite="goys40k_space_marine", kind="infantry",
                     categories=["category_front_line", "category_all_infantry", "category_army"],
                     strength=40, org=80, manpower=100, training=180, weight=0.6, supply=0.12, suppression=2,
                     parachute=True),
    "jump": dict(type="infantry", group="infantry", sprite="goys40k_space_marine", kind="infantry",
                 categories=["category_front_line", "category_all_infantry", "category_army"],
                 strength=36, org=80, manpower=80, training=190, weight=0.6, supply=0.13, suppression=2,
                 parachute=True),
    "terminator": dict(type="infantry", group="infantry", sprite="goys40k_space_marine", kind="infantry",
                       categories=["category_front_line", "category_all_infantry", "category_army"],
                       strength=55, org=70, manpower=60, training=220, weight=0.9, supply=0.16, suppression=2.5,
                       parachute=False),
    "bike": dict(type="motorized", group="mobile", sprite="motorized", kind="motorized", transport="astartes_bike",
                 categories=["category_front_line", "category_all_infantry", "category_army",
                             "category_vehicle_infantry", "category_mobile_and_mobile_combat_sup"],
                 strength=30, org=70, manpower=60, training=200, weight=0.8, supply=0.14, suppression=3,
                 parachute=False),
    "mechanized": dict(type="mechanized", group="mobile", sprite="mechanized", kind="mechanized",
                       transport="astartes_rhino",
                       categories=["category_front_line", "category_all_infantry", "category_army",
                                   "category_vehicle_infantry", "category_mobile_and_mobile_combat_sup"],
                       strength=42, org=80, manpower=100, training=200, weight=1, supply=0.18, suppression=2.5,
                       parachute=False),
}
# glyph of the counter picture and the mission icon, per base
BASE_GLYPH = {"infantry": "helmet", "jump": "jump_pack", "terminator": "crux", "bike": "bike", "mechanized": "rhino"}


def unit(uid, abbr, name, base, need, desc, stats=None, terrain=None, glyph=None):
    return dict(id=uid, abbr=abbr, name=name, base=base, need=need, desc=desc, stats=stats or {},
                terrain=terrain or {}, glyph=glyph or BASE_GLYPH[base])


# ---- the Chapters -------------------------------------------------------------------------------

CHAPTER_CONTENT = {
    "ultramarines": dict(
        primarch=dict(name="Primarch Roboute Guilliman",
                      desc="Hailed as the returned Avenging Son, master of the Codex Astartes.",
                      skills={"planning_skill": 2, "logistics_skill": 2, "defense_skill": 1},
                      modifier={"army_org_factor": 0.10, "planning_speed": 0.15},
                      hero=dict(base="infantry", stats={"defense": 3.5, "soft_attack": 3.0, "hard_attack": 2.5, "breakthrough": 2.5})),
        units=[
            unit("goys40k_victrix_guard", "VHG", "Victrix Honour Guard", "infantry", {"astartes_wargear": 60},
                 "The finest veterans of the Ultramarines, sworn to guard the Chapter Master.",
                 stats={"soft_attack": 0.15, "defense": 0.15}),
            unit("goys40k_codex_company", "CBC", "Codex Battle Company", "mechanized",
                 {"astartes_wargear": 100, "astartes_rhino": 10},
                 "A full battle company organised to the letter of the Codex Astartes.",
                 stats={"soft_attack": 0.10, "defense": 0.10, "breakthrough": 0.10}),
        ],
        missions=[
            dict(name="The Honour Guard of Macragge",
                 desc="Only veterans of a hundred battles may guard the Chapter Master.",
                 reqs=[tech("astartes_codex_astartes"), xp(25)],
                 rewards=[("unit", "goys40k_victrix_guard")]),
            dict(name="Victrix Honours", desc="The Honour Guard earns its laurels on the field of battle.",
                 reqs=[battalions("goys40k_victrix_guard", 3)],
                 rewards=[("unit_bonus", "goys40k_victrix_guard", {"soft_attack": 0.10, "defense": 0.10})]),
            dict(name="The Realm of Ultramar", desc="Order, prosperity and faith, as Guilliman intended.",
                 reqs=[states(12), stability(60)],
                 rewards=[("trad", {"army_org_factor": 0.05, "planning_speed": 0.10})]),
            dict(name="The Codex Battle Companies", desc="Every company organised as the Codex decrees.",
                 reqs=[tech("astartes_rhino_chassis"), divisions(24)],
                 rewards=[("unit", "goys40k_codex_company")]),
            dict(name="The Avenging Son", desc="Our Primarch takes his place at the head of his sons.",
                 reqs=[PRIMARCH],
                 rewards=[("primarch_skill", 1), ("xp", 50)]),
            dict(name="The Codex Perfected", desc="The Ultramarines are the model every Chapter follows.",
                 reqs=[battalions("goys40k_codex_company", 4), divisions(40)],
                 rewards=[("trad", {"special_forces_cap_flat": 6, "army_attack_factor": 0.05,
                                    "army_defence_factor": 0.05}),
                          ("unit_bonus", "goys40k_codex_company", {"soft_attack": 0.10, "breakthrough": 0.10})]),
        ]),
    "blood_angels": dict(
        primarch=dict(name="Primarch Sanguinius", desc="The Great Angel, returned on golden wings.",
                      skills={"attack_skill": 3},
                      modifier={"breakthrough_factor": 0.15, "army_attack_factor": 0.10},
                      hero=dict(base="jump", stats={"soft_attack": 3.5, "hard_attack": 3.0, "breakthrough": 3.5, "defense": 2.0})),
        units=[
            unit("goys40k_sanguinary_guard", "SGU", "Sanguinary Guard", "jump", {"astartes_wargear": 50},
                 "Golden-armoured warriors who fall upon the enemy from the skies.",
                 stats={"breakthrough": 0.25, "soft_attack": 0.15}),
            unit("goys40k_death_company", "DCO", "Death Company", "jump", {"astartes_wargear": 60},
                 "Brothers lost to the Black Rage, who seek only a glorious death in battle.",
                 stats={"soft_attack": 0.35, "hard_attack": 0.20, "defense": -0.20}),
        ],
        missions=[
            dict(name="The Sanguinary Guard", desc="The finest warriors of Baal take up the golden armour.",
                 reqs=[tech("astartes_jump_packs"), xp(25)],
                 rewards=[("unit", "goys40k_sanguinary_guard")]),
            dict(name="Angels of the Blood", desc="Death from above, in the image of the Angel.",
                 reqs=[battalions("goys40k_sanguinary_guard", 3)],
                 rewards=[("unit_bonus", "goys40k_sanguinary_guard", {"soft_attack": 0.10, "breakthrough": 0.10})]),
            dict(name="The Red Thirst", desc="The curse of the Blood Angels is also their fury.",
                 reqs=[war_support(50), AT_WAR_OR_XP],
                 rewards=[("trad", {"army_attack_factor": 0.05, "breakthrough_factor": 0.05})]),
            dict(name="The Death Company", desc="Let the doomed brothers die as heroes.",
                 reqs=[tech("astartes_power_weapons")],
                 rewards=[("unit", "goys40k_death_company")]),
            dict(name="The Angel Returns", desc="Our Primarch walks among his sons, an angel of war.",
                 reqs=[PRIMARCH],
                 rewards=[("primarch_skill", 1), ("war_support", 0.05)]),
            dict(name="The Host of Baal", desc="The whole Chapter takes to the skies.",
                 reqs=[battalions("goys40k_death_company", 3), divisions(30)],
                 rewards=[("trad", {"special_forces_cap_flat": 6, "army_attack_factor": 0.05}),
                          ("unit_bonus", "goys40k_death_company", {"soft_attack": 0.10, "defense": 0.10})]),
        ]),
    "space_wolves": dict(
        primarch=dict(name="Primarch Leman Russ", desc="The Wolf King, returned from his Great Hunt.",
                      skills={"attack_skill": 2, "defense_skill": 1},
                      modifier={"army_morale_factor": 0.15, "army_attack_factor": 0.05},
                      hero=dict(base="infantry", stats={"soft_attack": 3.5, "breakthrough": 3.0, "hard_attack": 2.5, "defense": 2.5},
                          terrain={"forest": {"attack": 0.2}, "mountain": {"attack": 0.2}})),
        units=[
            unit("goys40k_wolf_guard", "WGU", "Wolf Guard", "infantry", {"astartes_wargear": 60},
                 "The bodyguard of the Wolf Lords, the mightiest warriors of Fenris.",
                 stats={"soft_attack": 0.20, "breakthrough": 0.15}),
            unit("goys40k_thunderwolf_cavalry", "TWC", "Thunderwolf Cavalry", "bike",
                 {"astartes_wargear": 40, "astartes_bike": 40},
                 "Space Wolves riding the giant wolves of Fenris into the enemy lines.",
                 stats={"breakthrough": 0.30, "soft_attack": 0.15}),
        ],
        missions=[
            dict(name="The Wolf Guard", desc="Only the bravest of the Grey Hunters join the Wolf Guard.",
                 reqs=[tech("astartes_chain_weapons"), xp(25)],
                 rewards=[("unit", "goys40k_wolf_guard")]),
            dict(name="Sagas of Fenris", desc="The skalds sing of the Wolf Guard's deeds.",
                 reqs=[battalions("goys40k_wolf_guard", 3)],
                 rewards=[("unit_bonus", "goys40k_wolf_guard", {"soft_attack": 0.10, "defense": 0.10})]),
            dict(name="The Great Hunt", desc="The pack hunts as one, in any weather.",
                 reqs=[xp(50), divisions(24)],
                 rewards=[("trad", {"army_morale_factor": 0.10, "acclimatization_cold_climate_gain_factor": 0.5})]),
            dict(name="Thunderwolf Cavalry", desc="Tame the beasts of Fenris and ride them to war.",
                 reqs=[tech("astartes_bike_squadrons")],
                 rewards=[("unit", "goys40k_thunderwolf_cavalry")]),
            dict(name="The Wolf King", desc="Our Primarch leads the Great Companies on the hunt.",
                 reqs=[PRIMARCH],
                 rewards=[("primarch_skill", 1), ("xp", 50)]),
            dict(name="The Thirteenth Company", desc="The lost company returns from the Eye of Terror.",
                 reqs=[battalions("goys40k_thunderwolf_cavalry", 3), divisions(30)],
                 rewards=[("trad", {"special_forces_cap_flat": 6, "army_attack_factor": 0.05}),
                          ("unit_bonus", "goys40k_thunderwolf_cavalry", {"breakthrough": 0.10, "soft_attack": 0.10})]),
        ]),
    "dark_angels": dict(
        primarch=dict(name="Primarch Lion El'Jonson", desc="The Lion of Caliban, awake once more.",
                      skills={"defense_skill": 2, "attack_skill": 1, "planning_skill": 1},
                      modifier={"army_defence_factor": 0.15},
                      hero=dict(base="infantry", stats={"defense": 3.5, "hard_attack": 3.0, "soft_attack": 2.5, "breakthrough": 2.5})),
        units=[
            unit("goys40k_deathwing", "DWT", "Deathwing", "terminator", {"astartes_wargear": 60},
                 "The bone-white Terminators of the Dark Angels' First Company.",
                 stats={"defense": 0.30, "hard_attack": 0.15}),
            unit("goys40k_ravenwing", "RWG", "Ravenwing", "bike", {"astartes_wargear": 50, "astartes_bike": 50},
                 "The swift bikers of the Second Company, hunters of the Fallen.",
                 stats={"breakthrough": 0.20, "soft_attack": 0.10}),
        ],
        missions=[
            dict(name="The Deathwing", desc="The First Company takes up the Terminator armour of the Legion.",
                 reqs=[tech("astartes_tactical_dreadnought"), xp(25)],
                 rewards=[("unit", "goys40k_deathwing")]),
            dict(name="The Inner Circle", desc="Only the Deathwing knows the Chapter's secret.",
                 reqs=[battalions("goys40k_deathwing", 3)],
                 rewards=[("unit_bonus", "goys40k_deathwing", {"defense": 0.10, "soft_attack": 0.10})]),
            dict(name="The Hunt for the Fallen", desc="The Unforgiven never stop hunting.",
                 reqs=[xp(50), stability(50)],
                 rewards=[("trad", {"army_defence_factor": 0.05, "experience_gain_army_factor": 0.10})]),
            dict(name="The Ravenwing", desc="The Second Company rides out on jetbike and bike.",
                 reqs=[tech("astartes_bike_squadrons")],
                 rewards=[("unit", "goys40k_ravenwing")]),
            dict(name="The Lion Awakens", desc="Our Primarch rises to lead the Unforgiven.",
                 reqs=[PRIMARCH],
                 rewards=[("primarch_skill", 1), ("stability", 0.05)]),
            dict(name="The Unforgiven", desc="The First Legion stands reborn.",
                 reqs=[battalions("goys40k_ravenwing", 3), divisions(30)],
                 rewards=[("trad", {"special_forces_cap_flat": 6, "army_defence_factor": 0.05}),
                          ("unit_bonus", "goys40k_ravenwing", {"breakthrough": 0.10, "soft_attack": 0.10})]),
        ]),
    "imperial_fists": dict(
        primarch=dict(name="Primarch Rogal Dorn", desc="The Praetorian of Terra, master of every wall.",
                      skills={"defense_skill": 3},
                      modifier={"army_defence_factor": 0.10, "dig_in_speed_factor": 0.25},
                      hero=dict(base="infantry", stats={"defense": 4.0, "hard_attack": 2.5, "soft_attack": 2.5, "breakthrough": 2.0},
                          terrain={"fort": {"attack": 0.4}, "urban": {"defence": 0.3}})),
        units=[
            unit("goys40k_fist_veterans", "IFV", "Imperial Fists Veterans", "infantry", {"astartes_wargear": 60},
                 "Unbreakable veterans who have held a hundred breaches.",
                 stats={"defense": 0.25, "soft_attack": 0.05}),
            unit("goys40k_centurion_siege", "CSC", "Centurion Siege Company", "terminator", {"astartes_wargear": 60},
                 "Space Marines in Centurion warsuits, built to tear down fortresses.",
                 stats={"hard_attack": 0.30, "soft_attack": 0.20}, terrain={"fort": {"attack": 0.4}}),
        ],
        missions=[
            dict(name="The Siege Veterans", desc="The Fists hold the line where others break.",
                 reqs=[tech("astartes_armorium"), xp(25)],
                 rewards=[("unit", "goys40k_fist_veterans")]),
            dict(name="The Phalanx", desc="The veterans take their oath aboard the fortress-monastery.",
                 reqs=[battalions("goys40k_fist_veterans", 3)],
                 rewards=[("unit_bonus", "goys40k_fist_veterans", {"defense": 0.10, "soft_attack": 0.10})]),
            dict(name="Walls of Terra", desc="Every wall built in the image of the Imperial Palace.",
                 reqs=[BASTION],
                 rewards=[("trad", {"max_dig_in": 2, "dig_in_speed_factor": 0.25})]),
            dict(name="The Centurion Company", desc="Siege warsuits for the Chapter's assault troops.",
                 reqs=[tech("astartes_heavy_ordnance")],
                 rewards=[("unit", "goys40k_centurion_siege")]),
            dict(name="The Praetorian", desc="Our Primarch stands upon the walls.",
                 reqs=[PRIMARCH],
                 rewards=[("primarch_skill", 1), ("stability", 0.05)]),
            dict(name="The Last Wall", desc="No wall the Fists defend will ever fall.",
                 reqs=[battalions("goys40k_centurion_siege", 3), divisions(30)],
                 rewards=[("trad", {"special_forces_cap_flat": 6, "army_defence_factor": 0.05}),
                          ("unit_bonus", "goys40k_centurion_siege", {"hard_attack": 0.10, "defense": 0.10})]),
        ]),
    "white_scars": dict(
        primarch=dict(name="Primarch Jaghatai Khan", desc="The Warhawk of Chogoris, fastest of the Primarchs.",
                      skills={"attack_skill": 1, "logistics_skill": 1, "planning_skill": 1},
                      modifier={"army_speed_factor": 0.15, "breakthrough_factor": 0.10},
                      hero=dict(base="bike", stats={"breakthrough": 3.5, "soft_attack": 3.0, "hard_attack": 2.5, "defense": 2.0})),
        units=[
            unit("goys40k_khans_hunters", "KHU", "Khan's Hunters", "bike", {"astartes_wargear": 50, "astartes_bike": 50},
                 "Bike-mounted brotherhoods who strike before the enemy can react.",
                 stats={"breakthrough": 0.25, "soft_attack": 0.15}),
            unit("goys40k_stormspeeders", "SSQ", "Stormspeeder Squadron", "mechanized",
                 {"astartes_wargear": 60, "astartes_rhino": 15},
                 "Fast attack skimmers that hunt the enemy's armour.",
                 stats={"soft_attack": 0.20, "hard_attack": 0.15, "breakthrough": 0.20}, glyph="rhino"),
        ],
        missions=[
            dict(name="Khan's Hunters", desc="The brotherhoods ride to war across the steppe.",
                 reqs=[tech("astartes_bike_squadrons"), xp(25)],
                 rewards=[("unit", "goys40k_khans_hunters")]),
            dict(name="The Brotherhoods of Chogoris", desc="Each brotherhood earns its scars in battle.",
                 reqs=[battalions("goys40k_khans_hunters", 3)],
                 rewards=[("unit_bonus", "goys40k_khans_hunters", {"breakthrough": 0.10, "soft_attack": 0.10})]),
            dict(name="The Endless Hunt", desc="Strike fast, strike everywhere.",
                 reqs=[xp(50), divisions(20)],
                 rewards=[("trad", {"army_speed_factor": 0.10})]),
            dict(name="The Stormspeeders", desc="Skimmers to outrun anything on the battlefield.",
                 reqs=[tech("astartes_razorback")],
                 rewards=[("unit", "goys40k_stormspeeders")]),
            dict(name="The Warhawk", desc="Our Primarch rides at the head of the Chapter.",
                 reqs=[PRIMARCH],
                 rewards=[("primarch_skill", 1), ("xp", 50)]),
            dict(name="The Great Khan's Horde", desc="A storm of bikes and speeders that no line can hold.",
                 reqs=[battalions("goys40k_stormspeeders", 3), divisions(30)],
                 rewards=[("trad", {"special_forces_cap_flat": 6, "breakthrough_factor": 0.05}),
                          ("unit_bonus", "goys40k_stormspeeders", {"soft_attack": 0.10, "breakthrough": 0.10})]),
        ]),
    "raven_guard": dict(
        primarch=dict(name="Primarch Corvus Corax", desc="The Raven Lord, who strikes from the shadows.",
                      skills={"planning_skill": 2, "attack_skill": 1},
                      modifier={"recon_factor": 0.30, "army_attack_factor": 0.05},
                      hero=dict(base="jump", stats={"breakthrough": 3.5, "soft_attack": 3.0, "hard_attack": 2.5, "defense": 2.0},
                          terrain={"forest": {"attack": 0.2}, "jungle": {"attack": 0.2}})),
        units=[
            unit("goys40k_shadowstalkers", "SHS", "Shadowstalkers", "infantry", {"astartes_wargear": 40},
                 "Infiltrators who move unseen behind the enemy lines.",
                 stats={"breakthrough": 0.15, "soft_attack": 0.10},
                 terrain={"forest": {"attack": 0.2, "movement": 0.1}, "jungle": {"attack": 0.2, "movement": 0.1}},
                 glyph="scout"),
            unit("goys40k_raptor_squad", "RAP", "Raptor Squad", "jump", {"astartes_wargear": 50},
                 "Jump-pack assault troops who fall on the enemy like birds of prey.",
                 stats={"breakthrough": 0.25, "soft_attack": 0.20}),
        ],
        missions=[
            dict(name="The Shadowstalkers", desc="Teach the scouts the arts of the Raven.",
                 reqs=[tech("astartes_scout_company"), xp(25)],
                 rewards=[("unit", "goys40k_shadowstalkers")]),
            dict(name="Masters of Shadow", desc="Unseen, unheard, unstoppable.",
                 reqs=[battalions("goys40k_shadowstalkers", 3)],
                 rewards=[("unit_bonus", "goys40k_shadowstalkers", {"breakthrough": 0.10, "soft_attack": 0.10})]),
            dict(name="Deliverance", desc="Strike where the enemy is weakest, then vanish.",
                 reqs=[xp(50)],
                 rewards=[("trad", {"recon_factor": 0.25, "land_night_attack": 0.10})]),
            dict(name="The Raptors", desc="Assault squads trained in the old ways of the Legion.",
                 reqs=[tech("astartes_jump_packs")],
                 rewards=[("unit", "goys40k_raptor_squad")]),
            dict(name="The Raven Lord", desc="Our Primarch strikes from the darkness.",
                 reqs=[PRIMARCH],
                 rewards=[("primarch_skill", 1), ("xp", 50)]),
            dict(name="Strike from the Shadows", desc="The whole Chapter becomes a blade in the dark.",
                 reqs=[battalions("goys40k_raptor_squad", 3), divisions(30)],
                 rewards=[("trad", {"special_forces_cap_flat": 6, "breakthrough_factor": 0.05}),
                          ("unit_bonus", "goys40k_raptor_squad", {"soft_attack": 0.10, "breakthrough": 0.10})]),
        ]),
}

# Chapter mission layout: (column, row) of missions 1-6, and their prerequisites
MISSION_SLOTS = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
MISSION_PREREQS = {1: [], 2: [1], 3: [], 4: [3, 1], 5: [], 6: [2, 4, 5]}

# label of each traditions modifier in reward texts (the value is formatted by the generator)
TRADITION_LABELS = {
    "army_org_factor": "Division Organisation", "planning_speed": "Planning Speed",
    "army_attack_factor": "Division Attack", "army_defence_factor": "Division Defense",
    "breakthrough_factor": "Breakthrough", "army_morale_factor": "Division Recovery Rate",
    "acclimatization_cold_climate_gain_factor": "Cold Climate Acclimatization",
    "experience_gain_army_factor": "Army Experience Gain", "max_dig_in": "Max Entrenchment",
    "dig_in_speed_factor": "Entrenchment Speed", "army_speed_factor": "Division Speed",
    "recon_factor": "Recon", "land_night_attack": "Night Attack",
    "special_forces_cap_flat": "Space Marine battalions (special forces cap)",
}
BASE_LABELS = {"infantry": "Infantry", "jump": "Jump infantry (drop pods)", "terminator": "Terminators",
               "bike": "Bikes", "mechanized": "Mechanized"}
# skills and modifiers of the Primarch traits
SKILL_LABELS = {"attack_skill": "Attack", "defense_skill": "Defense", "planning_skill": "Planning",
                "logistics_skill": "Logistics"}
LEADER_LABELS = dict(TRADITION_LABELS)
UNIT_STAT_LABELS = {"soft_attack": "Soft Attack", "hard_attack": "Hard Attack", "defense": "Defense",
                    "breakthrough": "Breakthrough"}
