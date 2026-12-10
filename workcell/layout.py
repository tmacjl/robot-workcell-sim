"""Scene coordinates use metres; positive X is right, positive Y is rear."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLE_Z = .82
BIN_X = .64
BIN_Y = (.135, -.125, -.385)
BIN_FLOOR_Z = .54
BIN_RIM_Z = .79
TCP_Z = .186
DT = .002
CONTROL_DT = .02
SIDES = ("L", "R")

# The six routing destinations come from the phase-II integration manual.
# Initial object positions, sizes, masses and workcell dimensions are estimates.
# Values are (Display label, arm, bin, shape, XY half extents, half-height, mass, XY).
ITEMS = {
    "cardboard_box": ("Paper box", "L", 1, "box", (.038, .031), .029, .060, (-.17, -.08)),
    "takeout_container": ("Food container", "R", 1, "box", (.043, .033), .027, .040, (.17, -.08)),
    "plastic_bottle": ("Plastic bottle", "L", 2, "cylinder", (.025, .025), .042, .042, (-.16, .12)),
    "fabric": ("Fabric", "R", 2, "box", (.038, .034), .026, .065, (.16, .12)),
    "waste_glass": ("Glass jar", "L", 3, "cylinder", (.029, .029), .037, .150, (-.16, -.28)),
    "beverage_can": ("Can", "R", 3, "cylinder", (.029, .029), .043, .054, (.16, -.28)),
    "plastic_bag": ("Plastic bag", "R", 1, "ellipsoid", (.039, .030), .025, .028, (.032, .02)),
    "other_plastic": ("Other plastic", "R", 1, "cylinder", (.030, .030), .035, .041, (.031, -.20)),
}

def sign(side):
    return -1 if side == "L" else 1

def bin_center(side, index):
    return (sign(side)*BIN_X, BIN_Y[index-1])

def park(side):
    return (sign(side)*.42, -.04, 1.08)
