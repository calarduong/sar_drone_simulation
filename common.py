import math
import numpy as np

# settings for one mission, and the public rules every drone knows
# (map, Eq. 2, 9, 11 to 16 in the Problem Set Up)
default_settings = dict(
    # map: grid cells along x, cells along y (None means a square map), cell side in m
    grid=40,
    grid_y=None,
    cell=10.0,
    T=900,
    n_drones=4,
    n_humans=15,

    # camera and belief map
    fov=1,
    p_detect=0.90,
    p_false=0.05,
    b_low=0.05,
    b_high=0.50,
    tau_up=0.95,
    tau_low=0.003,

    # drone, battery and power
    mass=1.28,
    speed=10.0,
    battery_J=266e3,
    reserve=0.20,
    battery_start=(1.0, 0.8, 0.6, 0.9),
    P_comp=6.0,

    # delays
    d_det=0.2,
    d_comp=0.05,
    alive_timeout=2.0,

    # radio and message sizes
    n_path=2.0,
    sigma_dB=4.0,
    fixed_mcs=None,
    kin_rate=10,
    kin_bits=256,
    data_header=96,
    bits_per_cell=12,
    belief_bits=8,
    ack_bits=64,
    det_bits_per_cell=12,
    ground_station=(200.0, 0.0),

    # trajectory and objective
    planner="ours",
    T_cover=200,

    # ground station verification
    gs_verify=True,
    crop_bits=40000,
    gs_recall=0.982,
    gs_false=0.02,
    d_gs=0.05,

    handover=True,

    # communication policy
    policy="distributed",
    payload="value",
    period=5,
    lam=1.0,
    T_max=20,
    max_cells=200,

    # weights of the coordination cost J(t)
    rho_b=0.05, eps_det=1.0, kappa=1.0, d_safe=15.0, rho_aoi=0.01,

    seed=0,
)


# ---------------------------------------------------------------- map shape

def grid_shape(S):
    # get the number of cells along x and along y
    grid_x = S["grid"]
    grid_y = S["grid_y"] if S.get("grid_y") else S["grid"]
    return grid_x, grid_y


def map_size(S):
    # get the map width and height in m
    grid_x, grid_y = grid_shape(S)
    return np.array([grid_x * S["cell"], grid_y * S["cell"]])


def cell_index(x, y, grid_x):
    # turn a column x and row y into one cell number (row by row)
    return y * grid_x + x


# ---------------------------------------------------------------- power and energy

def flight_power(S, v):
    # get the power to hover plus the drag power at speed v, plus the onboard computer
    g, rho_air, A_rotor, eff = 9.81, 1.225, 0.2, 0.5
    p_hover = (S["mass"] * g) ** 1.5 / (eff * math.sqrt(2 * rho_air * A_rotor))
    p_drag = 0.5 * rho_air * 1.0 * 0.05 * v ** 3
    return p_hover + p_drag + S["P_comp"]


def energy_per_cell(S):
    # get the flight energy spent to look at one cell, with a 3-cell-wide camera swath
    swath = 2 * S["fov"] + 1
    seconds_per_cell_row = S["cell"] / S["speed"]
    return flight_power(S, S["speed"]) * seconds_per_cell_row / swath


# ---------------------------------------------------------------- prior belief map

def make_prior(S, rng):
    # build the house-density prior: 6 random house clusters, scaled between b_low and b_high
    grid_x, grid_y = grid_shape(S)
    yy, xx = np.mgrid[0:grid_y, 0:grid_x]
    houses = np.zeros((grid_y, grid_x))
    for _ in range(6):
        cx, cy = rng.uniform((4, 4), (grid_x - 4, grid_y - 4))
        spread = rng.uniform(1.5, 4.0)
        houses += rng.uniform(5, 20) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * spread ** 2))
    houses[houses < 0.5] = 0
    prior = (S["b_low"] + (S["b_high"] - S["b_low"]) * houses / houses.max()).ravel()
    # place each cell center in m, in the same row-by-row order as the cell numbers
    centers = (np.stack([xx.ravel(), yy.ravel()], 1) + 0.5) * S["cell"]
    return prior, centers


# ---------------------------------------------------------------- camera and belief

def cells_seen(S, pos):
    # list the cells inside the camera footprint (fov cells on each side of the drone)
    grid_x, grid_y = grid_shape(S)
    r = S["fov"]
    cx, cy = int(pos[0] // S["cell"]), int(pos[1] // S["cell"])
    xs = range(max(cx - r, 0), min(cx + r, grid_x - 1) + 1)
    ys = range(max(cy - r, 0), min(cy + r, grid_y - 1) + 1)
    return np.array([cell_index(x, y, grid_x) for y in ys for x in xs])


def bayes(S, b, z):
    # update the belief b of each cell with one camera result z (Eq. 2)
    pd, pf = S["p_detect"], S["p_false"]
    return np.where(z, pd * b / (pd * b + pf * (1 - b)),
                    (1 - pd) * b / ((1 - pd) * b + (1 - pf) * (1 - b)))


def resolved(S, b):
    # mark a cell as resolved once its belief is above tau_up or below tau_low
    return (b >= S["tau_up"]) | (b <= S["tau_low"])


# ---------------------------------------------------------------- regions

def voronoi(centers, pos, batt, alive):
    # give each cell to the drone with the lowest distance divided by battery (Eq. 9)
    d = np.linalg.norm(centers[:, None, :] - pos[None, :, :], axis=2)
    score = d / np.maximum(batt[None, :], 1e-6)
    score[:, ~alive] = np.inf
    return np.argmin(score, axis=1)


def shared_border(owner, grid_x, grid_y, N):
    # count the cell edges shared by each pair of drone regions
    layout = owner.reshape(grid_y, grid_x)
    border = np.zeros((N, N))
    for a, b in ((layout[:, :-1], layout[:, 1:]), (layout[:-1, :], layout[1:, :])):
        diff = a != b
        np.add.at(border, (a[diff], b[diff]), 1)
    return border + border.T


def grow(mask, grid_x, grid_y, steps):
    # widen a set of cells by one cell in each direction, steps times
    # (np.roll wraps around the map edge, kept as in v4 so results stay the same)
    m = mask.reshape(grid_y, grid_x).copy()
    for _ in range(steps):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m.ravel()


# ---------------------------------------------------------------- our trajectory

def planner_scores(S, pos, todo, belief, centers):
    # score each unresolved cell: chance of a person, divided by the distance to fly (Eq. 16)
    dist = np.hypot(centers[:, 0] - pos[0], centers[:, 1] - pos[1])
    return np.where(todo, (S["p_detect"] * belief + 0.2) / (1 + dist / S["cell"]), -np.inf)


def step_toward(S, pos, target, size):
    # move one second toward the target at most at full speed, staying inside the map
    step = target - pos
    n = np.linalg.norm(step)
    move = step if n <= S["speed"] else step / n * S["speed"]
    return np.clip(pos + move, 0, size - 1e-6), move


# ---------------------------------------------------------------- lawnmower baseline

def lawn_strips(S):
    # split the map into N equal vertical strips, one per drone
    grid_x, grid_y = grid_shape(S)
    N = S["n_drones"]
    xs = np.arange(grid_x * grid_y) % grid_x
    return np.minimum(xs * N // grid_x, N - 1)


def lawn_rows(S):
    # pick the sweep rows 2*fov + 1 cells apart so the camera covers every cell
    grid_x, grid_y = grid_shape(S)
    r = S["fov"]
    ys = list(range(r, grid_y, 2 * r + 1))
    if ys[-1] + r < grid_y - 1:
        ys.append(grid_y - 1 - r)
    return ys


def lawn_track(S, i, ys):
    # list the cells drone i flies over, back and forth along its strip
    grid_x, _ = grid_shape(S)
    N = S["n_drones"]
    cols = [x for x in range(grid_x) if min(x * N // grid_x, N - 1) == i]
    order = []
    for k, y in enumerate(ys):
        row = cols if k % 2 == 0 else cols[::-1]
        order += [cell_index(x, y, grid_x) for x in row]
    return order


def lawn_footprints(S, i, order, strip):
    # list, for each track point, the cells of drone i's strip that the camera sees there
    grid_x, grid_y = grid_shape(S)
    r = S["fov"]
    fp = np.full((len(order), (2 * r + 1) ** 2), -1, int)
    for a, c in enumerate(order):
        cx, cy = c % grid_x, c // grid_x
        cells = [cell_index(xx, yy, grid_x)
                 for yy in range(cy - r, cy + r + 1) for xx in range(cx - r, cx + r + 1)
                 if 0 <= xx < grid_x and 0 <= yy < grid_y and strip[cell_index(xx, yy, grid_x)] == i]
        fp[a, :len(cells)] = cells
    return fp


def lawn_plan(S):
    # build every drone's lawnmower track before take-off
    strip = lawn_strips(S)
    ys = lawn_rows(S)
    tracks, fps = [], []
    for i in range(S["n_drones"]):
        order = lawn_track(S, i, ys)
        tracks.append(np.array(order))
        fps.append(lawn_footprints(S, i, order, strip))
    return strip, tracks, fps


def lawn_target(S, pos, todo, i, plan, centers):
    # fly to the next track point that still sees an unresolved cell
    strip, tracks, fps = plan
    fp = fps[i]
    has = ((fp >= 0) & todo[np.maximum(fp, 0)]).any(axis=1)
    if has.any():
        return centers[tracks[i][int(np.argmax(has))]]
    # strip finished: help by flying to the nearest unresolved cell anywhere
    if todo.any():
        d = np.hypot(centers[:, 0] - pos[0], centers[:, 1] - pos[1])
        return centers[int(np.argmin(np.where(todo, d, np.inf)))]
    return None
