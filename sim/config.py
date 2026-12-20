"""Shared geometry, names and timing for the MuJoCo conveyor scene. All modules import from here.

World frame: x along the belt (objects move toward +x), y across the belt (+y = far side from the
robot), z up. Units: meters, seconds, radians.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = Path(os.environ.get("MENAGERIE_DIR", ROOT / "third_party" / "mujoco_menagerie"))  # git clone google-deepmind/mujoco_menagerie
PANDA_XML = MENAGERIE / "franka_emika_panda" / "panda.xml"

# --- physics ------------------------------------------------------------------------------
TIMESTEP = 0.002          # MuJoCo integration step (s)
CONTROL_DT = 0.02         # arm control / IK period (s)  -> 10 substeps per control tick
CAMERA_FPS = 30           # frame period used when the agent "waits for the next frame"

# --- belt -----------------------------------------------------------------------------------
BELT_TOP_Z = 0.20         # top surface of the belt
BELT_HALF_W = 0.15        # belt half-width (y)  -> belt spans y in [-0.15, 0.15]
BELT_HALF_L = 2.5         # belt body half-length (x); the body slides so it must be long
BELT_X0 = 0.3             # belt body centre x at reset
BELT_JOINT = "belt_slide"
BELT_ACT = "belt_v"       # velocity servo: ctrl = belt speed (m/s)

# --- camera view / workspace (what the VLM sees and where the arm can act) --------------------
VIEW_X0, VIEW_X1 = 0.0, 0.8     # camera footprint along the belt
VIEW_Y0, VIEW_Y1 = -0.2, 0.2    # camera footprint across the belt
WS_X0, WS_X1 = 0.25, 0.70        # arm workspace along the belt (reachable, ≥ 80 mm from belt ends)
SPAWN_X = -0.10                  # first object centre x at reset (just outside the view)
PASS_X = VIEW_X1 + 0.05          # an object with x beyond this has passed
IMG_W, IMG_H = 1024, 512         # VLM camera image (2:1 like the view footprint)
CAM_TOP = "top"                  # top-down camera over the view footprint
CAM_DEMO = "demo"                # 3/4 view for videos
CAM_TOP_FOVY_DEG = 20.0
# camera height: vertical half-extent 0.2 m at fovy 20° -> z = BELT_TOP_Z + 0.2 / tan(10°)
CAM_TOP_POS = (0.4, 0.0, BELT_TOP_Z + 0.2 / 0.17632698)

# --- objects --------------------------------------------------------------------------------
OBJ_HALF = 0.025          # 5 cm cubes / cylinders (Panda fingers open to 8 cm)
OBJ_HEIGHT_HALF = 0.025
OBJ_MASS = 0.10
COLORS = {"red": (0.85, 0.15, 0.15, 1), "blue": (0.15, 0.3, 0.85, 1),
          "green": (0.15, 0.65, 0.3, 1), "yellow": (0.9, 0.75, 0.15, 1)}
SHAPES = ("box", "cylinder")
DAMAGE_RGBA = (0.08, 0.08, 0.08, 1)   # dark "crack" bar on top of a damaged object
OBJ_PREFIX = "obj"        # bodies are named obj0, obj1, ...; geoms objN_geom, objN_crack

# --- robot ----------------------------------------------------------------------------------
PANDA_PREFIX = "panda/"
PANDA_BASE_POS = (0.45, -0.55, 0.0)    # on the floor, beside the belt (robot side = -y)
TCP_SITE = PANDA_PREFIX + "tcp"        # added to the hand body at (0, 0, 0.1034)
TCP_OFFSET = 0.1034
GRIPPER_ACT = PANDA_PREFIX + "actuator8"   # ctrl 255 = open (0.04 per finger), 0 = closed
ARM_ACTS = [f"{PANDA_PREFIX}actuator{i}" for i in range(1, 8)]
ARM_JOINTS = [f"{PANDA_PREFIX}joint{i}" for i in range(1, 8)]
FINGER_JOINTS = [PANDA_PREFIX + "finger_joint1", PANDA_PREFIX + "finger_joint2"]
HOME_QPOS = (0.418, -1.112, 0.584, -2.278, 0.540, 1.286, 1.655)   # arm only; FK puts the TCP at HOME_TCP
HOME_TCP = (0.45, -0.25, BELT_TOP_Z + 0.30)            # nominal rest pose of the TCP
TCP_SPEED = 0.5           # max TCP speed during moves (m/s)
HOVER_Z = BELT_TOP_Z + 0.15        # approach height above the belt
GRASP_Z = BELT_TOP_Z + OBJ_HEIGHT_HALF + 0.005   # TCP height when grasping (fingers around the object)
SWEEP_Z = BELT_TOP_Z + OBJ_HEIGHT_HALF           # TCP height when pushing
SWEEP_PUSH = 0.25         # push distance in +y (object ends up beyond the far belt edge)

# --- bin ------------------------------------------------------------------------------------
BIN_POS = (0.80, -0.30, 0.0)        # downstream of the workspace, robot side
BIN_HALF = (0.09, 0.09, 0.08)       # inner half-extents; walls are 1 cm thick
BIN_DROP_Z = BELT_TOP_Z + 0.20      # TCP height when releasing over the bin

# --- outcomes -------------------------------------------------------------------------------
# picked  : object centre inside the bin volume
# swept   : object off the belt (|y| > BELT_HALF_W + OBJ_HALF, or z < BELT_TOP_Z - 0.05) and not in the bin
# passed  : still on the belt with x > PASS_X
# dropped : fell off the belt on the robot side / elsewhere (counts as wrong)
WANT = {"pick": "picked", "sweep": "swept", "ignore": "passed"}

# --- instructions: name -> (text, rule(color, shape, damaged) -> action) --------------------
INSTRUCTIONS = {
    "color": ("Pick the red objects, sweep the blue objects, ignore everything else.",
              lambda c, s, d: {"red": "pick", "blue": "sweep"}.get(c, "ignore")),
    "shape": ("Pick every box, ignore cylinders.",
              lambda c, s, d: "pick" if s == "box" else "ignore"),
    "damage": ("Sweep damaged products off the belt, pick the intact boxes, ignore the rest.",
               lambda c, s, d: "sweep" if d else ("pick" if s == "box" else "ignore")),
    # MVTec 3D-AD potatoes (sim/anomaly.py): defective ones go to the reject bin, good ones pass
    "anomaly": ("Sweep defective potatoes into the reject bin, let good potatoes pass.",
                lambda c, s, d: "sweep" if d else "ignore"),
}
