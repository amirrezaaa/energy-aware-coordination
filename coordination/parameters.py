"""Vehicle data and settings used in the paper (Tables I and II)."""
import numpy as np

V_MAX = 2.0                 # speed limit [m/s]
A_MIN, A_MAX = -4.0, 4.0    # longitudinal acceleration limits [m/s^2]
CONFLICT_SIZE = 12.0        # diameter of the conflict region around a path crossing [m]
FOLLOWER_OFFSET = 18.0      # start of the second vehicle on a path, upstream of the first [m]
PATH_SAMPLES = 1000

AIR_DENSITY = 1.225         # [kg/m^3]

# One entry per path of the intersection.
MASS = np.array([
    1350, 1430, 1390, 1760, 1650, 1720, 1620, 1580, 1720, 1680,
    1500, 1100, 1580, 1650, 1700, 1690, 2150, 2300, 2350, 2600], dtype=float)
DRAG_COEFFICIENT = np.array([
    0.28, 0.29, 0.28, 0.30, 0.29, 0.30, 0.29, 0.29, 0.30, 0.30,
    0.28, 0.26, 0.29, 0.29, 0.30, 0.30, 0.32, 0.33, 0.34, 0.35])
FRONTAL_AREA = np.array([
    2.15, 2.18, 2.16, 2.32, 2.28, 2.32, 2.24, 2.22, 2.34, 2.30,
    2.20, 2.05, 2.22, 2.28, 2.32, 2.31, 2.55, 2.65, 2.70, 2.85])
KAPPA = 0.5 * AIR_DENSITY * DRAG_COEFFICIENT * FRONTAL_AREA   # [kg/m]

# PGGO weights, Table II.
PGGO_WEIGHTS = {
    "d": 1.00,       # diagonal blocking
    "g": 0.85,       # group clears first
    "v": 0.20,       # candidate clears first
    "xi": 0.35,      # late conflicts on the candidate path
    "m": 0.01,       # mass (tie-breaker)
    "f": 3.30,       # conflict pressure on the remaining vehicles
    "theta": 0.35,   # split between F and the centrality inside the f-term
    "l": 0.35,       # leafness
    "c": 0.40,       # coupling to the group
    "s": 0.10,       # centrality of the seed pair
}
