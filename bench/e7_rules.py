"""E7 line rules: the ten MVTec 3D-AD categories, their display names and the rules that map (category, defective) to
an action unit. Kept free of MuJoCo so the recorder also runs on a GPU machine (sim/mixed.py imports it)."""
from __future__ import annotations

CATEGORIES = ["bagel", "cable_gland", "carrot", "cookie", "dowel", "foam", "peach", "potato", "rope", "tire"]
FOOD = {"bagel", "carrot", "cookie", "peach", "potato"}
NAMES = {"bagel": "bagel", "cable_gland": "cable gland", "carrot": "carrot", "cookie": "cookie", "dowel": "wooden dowel",
         "foam": "foam block", "peach": "peach", "potato": "potato", "rope": "rope", "tire": "tire"}
# rule -> (category, defective) -> action, and the instruction the VLM gets
RULES = {
    "R1": (lambda c, d: "pick" if c in ("cable_gland", "dowel") else "sweep" if c in FOOD and d else "ignore",
           "Pick every cable gland and every wooden dowel into the parts bin. Sweep defective food items (bagels, "
           "carrots, cookies, peaches, potatoes) into the reject bin. Let everything else pass: good food, foam "
           "blocks, ropes and tires."),
    # R2 swaps the roles of R1: the parts are now judged by their condition and two foods by their kind
    "R2": (lambda c, d: "pick" if c in ("cable_gland", "dowel") and d else "sweep" if c in ("bagel", "cookie") else "ignore",
           "Pick defective cable glands and defective wooden dowels into the parts bin. Sweep every bagel and every "
           "cookie into the reject bin, good or not. Let everything else pass: good cable glands and dowels, carrots, "
           "peaches, potatoes, foam blocks, ropes and tires."),
}
