#!/usr/bin/env python3

import os
import yaml
import random
import numpy as np
import pinocchio as pin
import shutil
import argparse

from fr3_hocbf import REPO_ROOT
from fr3_hocbf.sim.geometry import closest_points_between_segments

# --- Configuration ---
N_OBSTACLE_VARIATIONS = 1000
N_PARAMETERS_VARIATIONS = 1
NUM_SCENARIOS = N_OBSTACLE_VARIATIONS * N_PARAMETERS_VARIATIONS * N_PARAMETERS_VARIATIONS # Total number of scenarios to generate

OUTPUT_DIR = "config/generated_scenarios"

RELEVANCE_DISTANCE_THRESHOLD = 0.2  # meters
MAX_TRIES_PER_OBSTACLE = 200

# --- Pinocchio Model Setup for Collision Checking ---
URDF_FILENAME = "fr3_robot.urdf"
# Paths are resolved from the repository root.
package_directory = str(REPO_ROOT)
URDF_PATH = os.path.join(package_directory, "include", "urdf", URDF_FILENAME)

# Define the robot's control links (must match HOCBF_v1.py)
LINKS_DEF = [
    {'name': 'link2_base', 'start_frame_name': 'fr3_link2_offset1', 'end_frame_name': 'fr3_link2_offset2', 'radius': 0.055},
    {'name': 'link2', 'start_frame_name': 'fr3_link2', 'end_frame_name': 'fr3_link3', 'radius': 0.06},
    {'name': 'joint4',   'start_frame_name': 'fr3_link4', 'end_frame_name': 'fr3_link5_offset1', 'radius': 0.065},
    {'name': 'forearm1',   'start_frame_name': 'fr3_link5_offset2', 'end_frame_name': 'fr3_link5_offset3', 'radius': 0.035},
    {'name': 'forearm2',   'start_frame_name': 'fr3_link5_offset3', 'end_frame_name': 'fr3_link5', 'radius': 0.05},
    {'name': 'wrist',     'start_frame_name': 'fr3_link7_offset1', 'end_frame_name': 'fr3_hand',  'radius': 0.055},
    {'name': 'hand',     'start_frame_name': 'fr3_hand_offset1', 'end_frame_name': 'fr3_hand_offset2',  'radius': 0.03},
    {'name': 'end_effector',      'start_frame_name': 'fr3_hand_tcp',  'end_frame_name': 'fr3_hand_tcp', 'radius': 0.03},
]

EE_FRAME_NAME = 'fr3_hand_tcp' # Make sure EE frame is included

# Set by _load_robot(), which main() calls first; used by the collision checks below.
model = None
data = None
Q_INITIAL = None
frame_ids = {}


def _load_robot():
    global model, data, Q_INITIAL
    try:
        model = pin.buildModelFromUrdf(URDF_PATH)
        data = model.createData()
        print("Pinocchio model loaded successfully for collision checking.")
    except Exception as e:
        print(f"Error: Could not load Pinocchio model from {URDF_PATH}. Cannot perform collision checks.")
        print(f"Details: {e}")
        raise SystemExit(1)

    # Define the robot's fixed initial joint configuration for checking start collisions
    Q_INITIAL = np.zeros(model.nq)
    Q_INITIAL[:7] = np.array([0.0, -np.pi/4, 0.0, -3*np.pi/4, 0.0, np.pi/2, np.pi/4])

    # Get frame IDs from the Pinocchio model for all unique frames
    unique_frame_names = set()
    for link_def in LINKS_DEF:
        unique_frame_names.add(link_def['start_frame_name'])
        unique_frame_names.add(link_def['end_frame_name'])
    unique_frame_names.add(EE_FRAME_NAME)

    for name in unique_frame_names:
        try:
            frame_ids[name] = model.getFrameId(name)
        except IndexError:
            print(f"FATAL: Frame '{name}' not found in URDF. Cannot proceed.")
            raise SystemExit(1)


# Define the bounds for randomization
# Keep these within the robot's reasonable workspace
X_RANGE = [-0.5, 0.7]
Y_RANGE = [-0.7, 0.7]
Z_RANGE = [0.0, 0.8]
RADIUS_RANGE = [0.05, 0.15]
NUM_OBSTACLES_RANGE = [2, 5] # Generate scenarios with 1 to 5 obstacles
MAX_CAPSULE_LENGTH = 0.4  # Maximum length for capsule obstacles

GOAL_X_RANGE = [-0.5, 0.7]
GOAL_Y_RANGE = [-0.6, 0.6] # Example: bias goals to one side
GOAL_Z_RANGE = [0.1, 0.7]

GAMMA_JS_RANGE = [0.5, 2, 5, 10, 15] # Range for gamma_js
BETA_JS_RANGE = [0.5, 3, 7.5, 15, 17.5] # Range for beta_js
def get_closest_point_on_segment(p1, p2, o):
    """Calculates the point on the line segment (p1, p2) that is closest to point o."""
    link_vec = p2 - p1
    link_len_sq = np.dot(link_vec, link_vec)
    if link_len_sq < 1e-9:
        return p1
    t = np.dot(o - p1, link_vec) / link_len_sq
    t_clamped = np.clip(t, 0.0, 1.0)
    return p1 + t_clamped * link_vec
def get_closest_points_between_segments(p1, p2, q1, q2):
    """Closest points between the segments (p1, p2) and (q1, q2), exact (sim geometry).

    Until 2026-11-30 this was a separate implementation that was not exact: off by more than 1 mm for ~18 % of
    random segment pairs (up to 0.45 m), and the parameter was not clamped for point segments. It let obstacles
    through that start inside a link, and made the relevance and goal checks inaccurate. The old generator is kept
    unchanged in generate_candidate_scenarios_legacy.py to regenerate the old pools."""
    c1, c2, _, _ = closest_points_between_segments(np.asarray(p1, dtype=float), np.asarray(p2, dtype=float),
                                                   np.asarray(q1, dtype=float), np.asarray(q2, dtype=float))
    return c1, c2

def check_capsule_capsule_collision(p1_A, p2_A, r_A, p1_B, p2_B, r_B):
    """Checks if two capsules collide."""
    c_A, c_B = get_closest_points_between_segments(p1_A, p2_A, p1_B, p2_B)
    dist_sq = np.sum((c_A - c_B)**2)
    min_safe_dist_sq = (r_A + r_B)**2 + 0.02
    return dist_sq < min_safe_dist_sq

def get_link_endpoint_positions(q):
    """Calculates the world position of all necessary link frames for a given joint configuration."""
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    positions = {}
    for name, frame_id in frame_ids.items():
        positions[name] = data.oMf[frame_id].translation
    return positions


# ---------------------------------------------------------------------------------------------
# Environment modes (opt-in, --env-mode != default). The default path in main() is untouched and
# draws no extra random numbers; these functions are only called in the non-default modes.
# ---------------------------------------------------------------------------------------------
MAX_OBSTACLES = 5  # fixed slot layout of the QP rows / NN input (sim/rollout.py)
WORKSPACE_LO = np.array([X_RANGE[0], Y_RANGE[0], Z_RANGE[0]])
WORKSPACE_HI = np.array([X_RANGE[1], Y_RANGE[1], Z_RANGE[1]])
# Unmodelled base: fr3_link0 + fr3_link1 are not in LINKS_DEF, so contact there is never detected.
# The URDF puts joint 1 / the first modelled capsule (link2_base) at z = 0.333 on the base axis; the
# collision meshes are not in the repo, so the radius is an assumption (FR3 base footprint ~0.2 m).
BASE_CAPSULE = (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.333]), 0.11)

ENV_DEFAULTS = {
    "bounds": dict(radius_range=RADIUS_RANGE, max_capsule_length=MAX_CAPSULE_LENGTH,
                   num_obstacles_range=NUM_OBSTACLES_RANGE, obstacle_dist="uniform"),
    "moving": dict(n_moving_range=[1, 2], speed_range=[0.05, 0.25], crossing_time_range=[1.0, 4.0]),
    "spawn": dict(spawn_time_range=[1.0, 4.0], spawn_moving=False, speed_range=[0.05, 0.25], spawn_candidates=20),
    # hard: n_big big static obstacles on the path, n_moving fast moving obstacles aimed at the arm, the rest
    # (to MAX_OBSTACLES) normal static ones. Keys = flag names (--hard-...).
    "hard": dict(hard_n_big=2, hard_n_moving=2, hard_big_radius=[0.15, 0.25], hard_big_max_length=0.5,
                 hard_speed_range=[0.05, 0.25], hard_aim=True, hard_aim_jitter=0.5, hard_motion="straight",
                 hard_nominal_ns_damping=20.0),
}
PATH_S_RANGE = [0.2, 0.8]       # bounds/path: obstacle centre on the EE start->goal segment
PATH_SIGMA = 0.10
MOVING_S_RANGE = [0.3, 0.8]     # moving: crossing point
GOAL_CLEARANCE = 0.10           # moving/spawn: goal to obstacle surface over the sweep
SWEEP_DT = 0.02
GOAL_SWEEP_S = 10.0
ROBOT_SWEEP_S = 1.0             # robot frozen at Q_INITIAL
ROBOT_SWEEP_CLEARANCE = 0.10
BASE_SWEEP_S = 60.0             # whole episode (max_sim_duration_s)
BASE_CLEARANCE = 0.05
HARD_GOAL_CLEARANCE = 0.10      # hard: goal to obstacle surface (big static; moving over the whole episode)
HARD_CROSSING_TIME_RANGE = [1.0, 4.0]  # hard with --no-hard-aim (as moving)
NOMINAL_DT = 0.02               # hard: obstacle-free nominal rollout for t_EE(s)
NOMINAL_MAX_S = 20.0


def _unit(v):
    return v / np.linalg.norm(v)


def _seg_dist(p1, p2, q1, q2):
    """Exact segment-segment distance."""
    c1, c2, _, _ = closest_points_between_segments(np.asarray(p1, float), np.asarray(p2, float),
                                                   np.asarray(q1, float), np.asarray(q2, float))
    return float(np.linalg.norm(c1 - c2))


def _capsules_collide(p1_A, p2_A, r_A, p1_B, p2_B, r_B):
    """Same rule as check_capsule_capsule_collision (dist^2 < (r_A + r_B)^2 + 0.02)."""
    return _seg_dist(p1_A, p2_A, p1_B, p2_B) ** 2 < (r_A + r_B) ** 2 + 0.02


def _in_box(*pts):
    return all(np.all(p >= WORKSPACE_LO) and np.all(p <= WORKSPACE_HI) for p in pts)


def _collides_initial_robot(p1, p2, radius, initial_endpoint_positions):
    for link_def in LINKS_DEF:
        a, b = initial_endpoint_positions[link_def['start_frame_name']], initial_endpoint_positions[link_def['end_frame_name']]
        if _capsules_collide(a, b, link_def['radius'], p1, p2, radius):
            return True
    return False


def _shape_around(centre, max_len):
    """Sphere (p1 = p2 = centre) or capsule of random length/orientation centred on centre (50/50)."""
    if random.random() < 0.5:
        return centre.copy(), centre.copy()
    half = 0.5 * random.uniform(0.1, max_len) * _unit(np.random.randn(3))
    return centre - half, centre + half


def _sweep_ok(p1, p2, radius, v, goal_pos, initial_endpoint_positions, goal_check=True, robot_check=True,
              goal_sweep_s=GOAL_SWEEP_S, goal_clearance=GOAL_CLEARANCE):
    """Swept checks of a constant-velocity obstacle (p1, p2 at t = 0)."""
    base_a, base_b, base_r = BASE_CAPSULE
    for t in np.arange(0.0, BASE_SWEEP_S + 1e-9, SWEEP_DT):
        a, b = p1 + v * t, p2 + v * t
        if _seg_dist(base_a, base_b, a, b) - base_r - radius < BASE_CLEARANCE:
            return False
        if goal_check and t <= goal_sweep_s + 1e-9 and _seg_dist(goal_pos, goal_pos, a, b) - radius < goal_clearance:
            return False
        if robot_check and t <= ROBOT_SWEEP_S + 1e-9:
            for link_def in LINKS_DEF:
                ra, rb = initial_endpoint_positions[link_def['start_frame_name']], initial_endpoint_positions[link_def['end_frame_name']]
                if _seg_dist(ra, rb, a, b) - link_def['radius'] - radius < ROBOT_SWEEP_CLEARANCE:
                    return False
        if np.all(v == 0):
            break  # static: one evaluation suffices
    return True


def _sample_static(goal_pos, prm, initial_endpoint_positions, initial_ee_pos):
    """One static obstacle as in the default generator; obstacle_dist 'path' samples the centre on the path."""
    rr, max_len = prm["radius_range"], prm["max_capsule_length"]
    for _ in range(MAX_TRIES_PER_OBSTACLE):
        if prm["obstacle_dist"] == "path":
            s = random.uniform(*PATH_S_RANGE)
            centre = initial_ee_pos + s * (goal_pos - initial_ee_pos) + np.random.randn(3) * PATH_SIGMA
            p1, p2 = _shape_around(centre, max_len)
            p1, p2 = np.clip(p1, WORKSPACE_LO, WORKSPACE_HI), np.clip(p2, WORKSPACE_LO, WORKSPACE_HI)
        else:
            is_sphere = random.random() < 0.5
            p1 = np.array([random.uniform(X_RANGE[0], X_RANGE[1]), random.uniform(Y_RANGE[0], Y_RANGE[1]), random.uniform(Z_RANGE[0], Z_RANGE[1])])
            p2 = p1 if is_sphere else p1 + random.uniform(0.1, max_len) * _unit(np.random.randn(3))
            p2 = np.clip(p2, WORKSPACE_LO, WORKSPACE_HI)
        radius = round(random.uniform(rr[0], rr[1]), 4)
        if _collides_initial_robot(p1, p2, radius, initial_endpoint_positions):
            continue
        if prm["obstacle_dist"] == "path":
            return p1, p2, radius  # relevant by construction
        for link_def in LINKS_DEF:
            a, b = initial_endpoint_positions[link_def['start_frame_name']], initial_endpoint_positions[link_def['end_frame_name']]
            if _seg_dist(a, b, p1, p2) < radius + RELEVANCE_DISTANCE_THRESHOLD:
                return p1, p2, radius
        if _seg_dist(initial_ee_pos, goal_pos, p1, p2) < radius:
            return p1, p2, radius
    return None


def _sample_crossing_velocity(goal_pos, initial_ee_pos, speed_range):
    u = _unit(goal_pos - initial_ee_pos)
    d = np.random.randn(3)
    d = _unit(d - np.dot(d, u) * u)  # crosses the path: no component along it
    return random.uniform(*speed_range) * d


def _sample_moving(goal_pos, prm, initial_endpoint_positions, initial_ee_pos):
    for _ in range(MAX_TRIES_PER_OBSTACLE):
        s = random.uniform(*MOVING_S_RANGE)
        t_c = random.uniform(*prm["crossing_time_range"])
        v = _sample_crossing_velocity(goal_pos, initial_ee_pos, prm["speed_range"])
        c1, c2 = _shape_around(initial_ee_pos + s * (goal_pos - initial_ee_pos), MAX_CAPSULE_LENGTH)
        radius = round(random.uniform(RADIUS_RANGE[0], RADIUS_RANGE[1]), 4)
        p1, p2 = c1 - v * t_c, c2 - v * t_c
        if not _in_box(p1, p2) or _collides_initial_robot(p1, p2, radius, initial_endpoint_positions):
            continue
        if _sweep_ok(p1, p2, radius, v, goal_pos, initial_endpoint_positions):
            return p1, p2, radius, v, {"crossing_s": s, "crossing_time_s": t_c}
    return None


def _sample_spawn(goal_pos, prm, initial_endpoint_positions, initial_ee_pos, t_spawn):
    """Spawned obstacle placed with the same rules as a static default obstacle (uniform in the workspace box,
    no collision with the robot at Q_INITIAL, relevance check, goal check; exact distances). This is its pose
    at the spawn time. The distance to the moving arm at spawn time is the runtime spawn guard (--spawn-min-dist)."""
    for _ in range(MAX_TRIES_PER_OBSTACLE):
        r = _sample_static(goal_pos, ENV_DEFAULTS["bounds"], initial_endpoint_positions, initial_ee_pos)
        if r is None:
            return None
        q1, q2, radius = r
        if _capsules_collide(goal_pos, goal_pos, 0.02, q1, q2, radius):  # default goal check
            continue
        if not prm["spawn_moving"]:
            return q1, q2, radius, np.zeros(3)
        # --spawn-moving: the pose above is the pose at t_spawn; it moves from t = 0 on (hidden until t_spawn)
        v = _sample_crossing_velocity(goal_pos, initial_ee_pos, prm["speed_range"])
        p1, p2 = q1 - v * t_spawn, q2 - v * t_spawn
        if _sweep_ok(p1, p2, radius, v, goal_pos, initial_endpoint_positions, robot_check=False):
            return p1, p2, radius, v
    return None


_NOMINAL_CTX = None


def _nominal_ee_path(goal_pos, ns_damping):
    """hard: obstacle-free nominal rollout from the default initial state (the controller's nominal with
    null-space damping ns_damping, ddq clipped to the QP box |ddq| <= 40, dt 0.02, at most 20 s).
    Returns times (s) and EE positions after each step."""
    global _NOMINAL_CTX
    from fr3_hocbf.sim.rollout import make_rollout_context, get_default_initial_state, ee_position, NUM_ARM_JOINTS
    from fr3_hocbf.sim.nominal_controller import nominal_controller_js_standalone
    from fr3_hocbf.sim.qp_data import get_joint_limits
    if _NOMINAL_CTX is None:
        ctx = make_rollout_context()
        _NOMINAL_CTX = (ctx["model"], ctx["model"].createData(), ctx["ee_frame_id"], get_joint_limits())
    m, d, ee_id, lim = _NOMINAL_CTX
    q, dq = get_default_initial_state(m)
    target = ee_position(m, d, ee_id, q, dq)
    ts, ps = [0.0], [target.copy()]
    for k in range(int(NOMINAL_MAX_S / NOMINAL_DT)):
        qa, dqa = q[:NUM_ARM_JOINTS].copy(), dq[:NUM_ARM_JOINTS].copy()
        u, target = nominal_controller_js_standalone(m, d, ee_id, qa, dqa, goal_pos, target, ns_damping=ns_damping)
        u = np.clip(u, lim["ddq_min_arm"], lim["ddq_max_arm"])
        q, dq = q.copy(), dq.copy()
        q[:NUM_ARM_JOINTS] = qa + dqa * NOMINAL_DT + 0.5 * u * NOMINAL_DT ** 2
        dq[:NUM_ARM_JOINTS] = dqa + u * NOMINAL_DT
        ts.append((k + 1) * NOMINAL_DT)
        ps.append(ee_position(m, d, ee_id, q, dq))
        if np.linalg.norm(ps[-1] - goal_pos) < 0.02 and ts[-1] > 1.0:
            break
    return np.array(ts), np.array(ps)


def _t_ee(nom, s, initial_ee_pos, goal_pos):
    """First time the nominal EE passes fraction s of the start->goal segment (projection), and its position then."""
    ts, ps = nom
    u = goal_pos - initial_ee_pos
    proj = (ps - initial_ee_pos) @ u / float(u @ u)
    idx = np.flatnonzero(proj >= s)
    if len(idx) == 0:
        return None, None
    return float(ts[idx[0]]), ps[idx[0]]


def _sample_moving_hard(goal_pos, prm, initial_endpoint_positions, initial_ee_pos, nom):
    """hard: straight constant-velocity crossing (direction perpendicular to the start->goal segment). With aim the
    crossing point is the nominal EE position when it passes s, at t_c = t_EE(s) + U(-jitter, jitter); without aim
    the crossing point is on the segment at t_c ~ U(1, 4) s (as moving). The start pose may lie outside the box."""
    for _ in range(MAX_TRIES_PER_OBSTACLE):
        s = random.uniform(*MOVING_S_RANGE)
        if prm["hard_aim"]:
            t_ee, centre = _t_ee(nom, s, initial_ee_pos, goal_pos)
            if t_ee is None:
                continue
            t_c = max(0.0, t_ee + random.uniform(-prm["hard_aim_jitter"], prm["hard_aim_jitter"]))
        else:
            t_ee, _ = _t_ee(nom, s, initial_ee_pos, goal_pos)
            centre = initial_ee_pos + s * (goal_pos - initial_ee_pos)
            t_c = random.uniform(*HARD_CROSSING_TIME_RANGE)
        v = _sample_crossing_velocity(goal_pos, initial_ee_pos, prm["hard_speed_range"])
        c1, c2 = _shape_around(centre, MAX_CAPSULE_LENGTH)
        radius = round(random.uniform(RADIUS_RANGE[0], RADIUS_RANGE[1]), 4)
        if not _in_box(c1, c2):
            continue
        p1, p2 = c1 - v * t_c, c2 - v * t_c
        if _collides_initial_robot(p1, p2, radius, initial_endpoint_positions):
            continue
        if _sweep_ok(p1, p2, radius, v, goal_pos, initial_endpoint_positions,
                     goal_sweep_s=BASE_SWEEP_S, goal_clearance=HARD_GOAL_CLEARANCE):
            info = {"kind": "moving", "s": s, "t_ee": t_ee if t_ee is not None else float("nan"), "t_c": t_c,
                    "speed": float(np.linalg.norm(v)), "radius": radius}
            return p1, p2, radius, v, info
    return None


def _sample_big_hard(goal_pos, prm, initial_endpoint_positions, initial_ee_pos):
    """hard: big static obstacle on the path (path dist), goal surface clearance >= HARD_GOAL_CLEARANCE."""
    sprm = {"radius_range": prm["hard_big_radius"], "max_capsule_length": prm["hard_big_max_length"],
            "obstacle_dist": "path"}
    for _ in range(MAX_TRIES_PER_OBSTACLE):
        r = _sample_static(goal_pos, sprm, initial_endpoint_positions, initial_ee_pos)
        if r is None:
            return None
        p1, p2, radius = r
        if _seg_dist(goal_pos, goal_pos, p1, p2) - radius >= HARD_GOAL_CLEARANCE:
            return p1, p2, radius
    return None


def _generate_hard_obstacles(goal_pos, prm, initial_endpoint_positions, initial_ee_pos):
    """hard: big static (on path), fast moving (aimed), normal static (uniform, default rules), in this order.
    Returns (obstacles, env_extra) or None."""
    nom = _nominal_ee_path(goal_pos, float(prm["hard_nominal_ns_damping"]))
    obstacles, info = [], []
    for _ in range(prm["hard_n_big"]):
        r = _sample_big_hard(goal_pos, prm, initial_endpoint_positions, initial_ee_pos)
        if r is None:
            return None
        obstacles.append(_obstacle_yaml(len(obstacles), *r))
        info.append({"kind": "big_static", "radius": r[2]})
    for _ in range(prm["hard_n_moving"]):
        r = _sample_moving_hard(goal_pos, prm, initial_endpoint_positions, initial_ee_pos, nom)
        if r is None:
            return None
        obstacles.append(_obstacle_yaml(len(obstacles), *r[:4]))
        info.append(r[4])
    for _ in range(MAX_OBSTACLES - prm["hard_n_big"] - prm["hard_n_moving"]):
        r = _sample_static(goal_pos, ENV_DEFAULTS["bounds"], initial_endpoint_positions, initial_ee_pos)
        if r is None or _capsules_collide(goal_pos, goal_pos, 0.02, *r):  # default goal check
            return None
        obstacles.append(_obstacle_yaml(len(obstacles), *r))
        info.append({"kind": "static", "radius": r[2]})
    ts, ps = nom
    s_grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    t_grid = [_t_ee(nom, s, initial_ee_pos, goal_pos)[0] for s in s_grid]
    extra = {
        "obstacles": [{"obstacle": j, **{k: (round(float(x), 4) if not isinstance(x, str) else x) for k, x in d.items()}}
                      for j, d in enumerate(info)],
        "nominal": {"t_end_s": round(float(ts[-1]), 4),
                    "final_dist": round(float(np.linalg.norm(ps[-1] - goal_pos)), 4),
                    "s": [float(x) for x in s_grid],
                    "t_ee_s": [None if t is None else round(t, 4) for t in t_grid]},
    }
    return obstacles, extra


def _obstacle_yaml(j, p1, p2, radius, v=None, spawn_time_s=None):
    d = {
        'name': f"obstacle_{j}",
        'pose_start': {'position': [round(x, 4) for x in np.asarray(p1).tolist()]},
        'pose_end': {'position': [round(x, 4) for x in np.asarray(p2).tolist()]},
        'size': {'radius': radius},
        'velocity': {'linear': [0.0, 0.0, 0.0] if v is None else [round(float(x), 5) for x in v]},
    }
    if spawn_time_s is not None:
        d['spawn_time_s'] = float(spawn_time_s)
    return d


def generate_env_mode(args, prm, full_output_dir, initial_endpoint_positions, initial_ee_pos):
    mode = args.env_mode
    static_prm = ENV_DEFAULTS["bounds"] | (prm if mode == "bounds" else {})
    nr = static_prm["num_obstacles_range"]
    generated_count = 0
    while generated_count < NUM_SCENARIOS:
        goal_pos = np.array([random.uniform(GOAL_X_RANGE[0], GOAL_X_RANGE[1]),
                             random.uniform(GOAL_Y_RANGE[0], GOAL_Y_RANGE[1]),
                             random.uniform(GOAL_Z_RANGE[0], GOAL_Z_RANGE[1])])
        # same EE-start / goal separation check as the default generator
        if check_capsule_capsule_collision(initial_ee_pos, initial_ee_pos, 0.03, goal_pos, goal_pos, 0.1):
            continue
        hard_extra = None
        if mode == "hard":
            r = _generate_hard_obstacles(goal_pos, prm, initial_endpoint_positions, initial_ee_pos)
            if r is None:
                continue
            hard_obstacles, hard_extra = r
        n_obs = random.randint(nr[0], nr[1]) if mode != "hard" else 0
        n_moving = random.randint(*prm["n_moving_range"]) if mode == "moving" else 0
        n_moving = min(n_moving, n_obs)
        n_static = n_obs - n_moving
        if mode == "spawn":
            n_static = min(n_obs, MAX_OBSTACLES - 1)
        obstacles, extra, ok = ([], [], True) if mode != "hard" else (hard_obstacles, [], True)
        for j in range(n_static):
            r = _sample_static(goal_pos, static_prm, initial_endpoint_positions, initial_ee_pos)
            if r is None:
                ok = False; break
            p1, p2, radius = r
            if _capsules_collide(goal_pos, goal_pos, 0.02, p1, p2, radius):  # default goal check
                ok = False; break
            obstacles.append(_obstacle_yaml(j, p1, p2, radius))
        for _ in range(n_moving if ok else 0):
            r = _sample_moving(goal_pos, prm, initial_endpoint_positions, initial_ee_pos)
            if r is None:
                ok = False; break
            p1, p2, radius, v, info = r
            obstacles.append(_obstacle_yaml(len(obstacles), p1, p2, radius, v))
            extra.append({"obstacle": len(obstacles) - 1, **{k: round(float(x), 4) for k, x in info.items()}})
        if ok and mode == "spawn":
            # K candidates, each placed by the static rules; at spawn time the runtime tries them in order and
            # reveals the first one that passes the spawn guard (validity depends on the arm state then).
            t_spawn = round(random.uniform(*prm["spawn_time_range"]), 4)
            cands = []
            for _ in range(int(prm["spawn_candidates"])):
                r = _sample_spawn(goal_pos, prm, initial_endpoint_positions, initial_ee_pos, t_spawn)
                if r is None:
                    ok = False; break
                cands.append(r)
            if ok:
                p1, p2, radius, v = cands[0]
                ob = _obstacle_yaml(len(obstacles), p1, p2, radius, v, t_spawn)
                ob['spawn_candidates'] = [
                    {'pose_start': [round(x, 4) for x in np.asarray(c[0]).tolist()],
                     'pose_end': [round(x, 4) for x in np.asarray(c[1]).tolist()],
                     'radius': c[2], 'velocity': [round(float(x), 5) for x in c[3]]}
                    for c in cands[1:]]
                obstacles.append(ob)
        if not ok:
            continue
        assert len(obstacles) <= MAX_OBSTACLES

        scenario_name = f"scenario_{generated_count:04d}"
        env = {"mode": mode, "seed": int(args.seed),
               "params": {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in
                          (static_prm if mode == "bounds" else prm).items()}}
        if extra:
            env["moving"] = extra
        if hard_extra is not None:
            env.update(hard_extra)
        scenario_data = {
            'hocbf_controller': {
                'ros__parameters': {
                    'goal_ee_pos': [round(x, 4) for x in goal_pos.tolist()],
                    'gamma_js': 2.0,
                    'beta_js': 3.0,
                    'd_margin': 0.0,
                    'output_data_basename': scenario_name,
                    'goal_maintolerance_m': 0.02,
                    'goal_settle_time_s': 1.5,
                    'max_sim_duration_s': 60.0
                }
            },
            'obstacles': obstacles,
            'env': env,
        }
        with open(os.path.join(full_output_dir, f"{scenario_name}.yaml"), 'w') as f:
            yaml.dump(scenario_data, f, default_flow_style=False, sort_keys=False)
        generated_count += 1
    print(f"Successfully generated {generated_count} scenario files (env mode {mode}).")


def _env_params(args, parser):
    """Mode parameters from the flags; flags of another mode (or any in default mode) are an error."""
    owner = {"radius_range": "bounds", "max_capsule_length": "bounds", "num_obstacles_range": "bounds",
             "obstacle_dist": "bounds", "n_moving_range": "moving", "spawn_time_range": "spawn",
             "spawn_moving": "spawn", "spawn_candidates": "spawn"}
    for key, mode in owner.items():
        val = getattr(args, key)
        if val not in (None, False) and args.env_mode != mode:
            parser.error(f"--{key.replace('_', '-')} needs --env-mode {mode}")
    hard_keys = [k for k in ENV_DEFAULTS["hard"]]
    for key in hard_keys:
        if getattr(args, key) is not None and args.env_mode != "hard":
            parser.error(f"--{key.replace('_', '-')} needs --env-mode hard")
    if args.env_mode == "default":
        return None
    if args.env_mode == "hard":
        prm = {k: (getattr(args, k) if getattr(args, k) is not None else v) for k, v in ENV_DEFAULTS["hard"].items()}
        if prm["hard_n_big"] < 0 or prm["hard_n_moving"] < 0 or prm["hard_n_big"] + prm["hard_n_moving"] > MAX_OBSTACLES:
            parser.error(f"--hard-n-big + --hard-n-moving must lie in [0, {MAX_OBSTACLES}]")
        return prm
    prm = dict(ENV_DEFAULTS[args.env_mode])
    for key in prm:
        val = getattr(args, key, None)
        if val not in (None, False):
            prm[key] = val
    if args.env_mode == "bounds":
        lo, hi = prm["num_obstacles_range"]
        if not 1 <= lo <= hi <= MAX_OBSTACLES:
            parser.error(f"--num-obstacles-range must lie in [1, {MAX_OBSTACLES}] (fixed slot layout; raising "
                         "MAX_OBSTACLES needs new feature stats and retraining)")
    return prm


def main():
    parser = argparse.ArgumentParser(
        description="Generate a fresh general candidate scenario pool for FR3 fullpool construction."
    )
    parser.add_argument(
        "--num-scenarios",
        type=int,
        default=1500,
        help="Number of fresh scenarios to generate. Default: 1500.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260520,
        help="Random seed for reproducible scenario generation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="config/generated_scenarios_fullpool_candidates",
        help="Output directory. Relative paths are resolved from the cbf_safety_filter package root.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow deleting an existing output directory before generation.",
    )
    parser.add_argument("--env-mode", choices=["default", "bounds", "moving", "spawn", "hard"], default="default",
                        help="Environment mode. default: unchanged generator (byte-identical YAMLs). The other modes "
                             "write a top-level env: block.")
    parser.add_argument("--radius-range", type=float, nargs=2, default=None, help="bounds: obstacle radius range (m).")
    parser.add_argument("--max-capsule-length", type=float, default=None, help="bounds: maximum capsule length (m).")
    parser.add_argument("--num-obstacles-range", type=int, nargs=2, default=None, help="bounds: obstacle count range (max 5).")
    parser.add_argument("--obstacle-dist", choices=["uniform", "path"], default=None,
                        help="bounds: uniform in the workspace box (default) or centred on the EE start->goal segment.")
    parser.add_argument("--n-moving-range", type=int, nargs=2, default=None, help="moving: number of moving obstacles.")
    parser.add_argument("--spawn-time-range", type=float, nargs=2, default=None, help="spawn: spawn time range (s).")
    parser.add_argument("--spawn-moving", action="store_true", help="spawn: the spawned obstacle moves (off by default).")
    parser.add_argument("--spawn-candidates", type=int, default=None,
                        help="spawn: number of random candidates (static rules) tried in order at spawn time (default 20).")
    parser.add_argument("--hard-n-big", type=int, default=None, help="hard: number of big static obstacles on the path (2).")
    parser.add_argument("--hard-n-moving", type=int, default=None, help="hard: number of fast moving obstacles (2).")
    parser.add_argument("--hard-big-radius", type=float, nargs=2, default=None, help="hard: big static radius range (0.15 0.25).")
    parser.add_argument("--hard-big-max-length", type=float, default=None, help="hard: big static max capsule length (0.5).")
    parser.add_argument("--hard-speed-range", type=float, nargs=2, default=None, help="hard: moving speed range (m/s).")
    parser.add_argument("--hard-aim", action=argparse.BooleanOptionalAction, default=None,
                        help="hard: aim the moving obstacles at the nominal EE (t_c = t_EE(s) + U(-j, j)); default on.")
    parser.add_argument("--hard-aim-jitter", type=float, default=None, help="hard: aim jitter j (s), default 0.5.")
    parser.add_argument("--hard-motion", choices=["straight"], default=None,
                        help="hard: motion profile of the moving obstacles (straight = one constant-velocity pass).")
    parser.add_argument("--hard-nominal-ns-damping", type=float, default=None,
                        help="hard: null-space damping of the obstacle-free nominal rollout for t_EE(s) (20, as the controller).")
    args = parser.parse_args()
    env_prm = _env_params(args, parser)
    _load_robot()

    global NUM_SCENARIOS, OUTPUT_DIR
    NUM_SCENARIOS = int(args.num_scenarios)
    OUTPUT_DIR = str(args.output_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)

    if os.path.isabs(OUTPUT_DIR):
        full_output_dir = OUTPUT_DIR
    else:
        full_output_dir = os.path.join(package_directory, OUTPUT_DIR)
    full_output_dir = os.path.abspath(full_output_dir)

    if os.path.exists(full_output_dir):
        if not args.overwrite:
            raise SystemExit(
                f"Output directory already exists: {full_output_dir}\n"
                "Refusing to overwrite it. Pass --overwrite only if you are sure."
            )
        shutil.rmtree(full_output_dir)

    os.makedirs(full_output_dir, exist_ok=True)

    print(f"Generating {NUM_SCENARIOS} scenarios in '{full_output_dir}'...")
    print(f"Seed: {args.seed}")
    
    gamma_list = GAMMA_JS_RANGE
    beta_list = BETA_JS_RANGE
    if N_PARAMETERS_VARIATIONS == 1:
        gamma_list = [2.0]
        beta_list = [3.0]

        initial_endpoint_positions = get_link_endpoint_positions(Q_INITIAL)
    initial_ee_pos = initial_endpoint_positions[EE_FRAME_NAME]
    if env_prm is not None:
        generate_env_mode(args, env_prm, full_output_dir, initial_endpoint_positions, initial_ee_pos)
        return
    
    generated_count = 0
    while generated_count < NUM_SCENARIOS:
        # --- Generate Goal ---
        goal_pos = np.array([random.uniform(GOAL_X_RANGE[0], GOAL_X_RANGE[1]),
                             random.uniform(GOAL_Y_RANGE[0], GOAL_Y_RANGE[1]),
                             random.uniform(GOAL_Z_RANGE[0], GOAL_Z_RANGE[1])])
        
        # --- Generate "Relevant" Obstacles ---
        num_obstacles = random.randint(NUM_OBSTACLES_RANGE[0], NUM_OBSTACLES_RANGE[1])
        obstacles = []
        generation_successful = True
        
        for j in range(num_obstacles):
            is_relevant_and_valid = False
            for _ in range(MAX_TRIES_PER_OBSTACLE):
                # 1. Generate a candidate obstacle
                is_sphere = random.random() < 0.5
                p1 = np.array([random.uniform(X_RANGE[0], X_RANGE[1]), random.uniform(Y_RANGE[0], Y_RANGE[1]), random.uniform(Z_RANGE[0], Z_RANGE[1])])
                p2 = p1 if is_sphere else p1 + random.uniform(0.1, MAX_CAPSULE_LENGTH) * (lambda v: v/np.linalg.norm(v))(np.random.randn(3))
                p2 = np.clip(p2, [X_RANGE[0], Y_RANGE[0], Z_RANGE[0]], [X_RANGE[1], Y_RANGE[1], Z_RANGE[1]])
                radius = round(random.uniform(RADIUS_RANGE[0], RADIUS_RANGE[1]), 4)
                
                # 2. Check for immediate collision with initial robot pose
                in_initial_collision = False
                for link_def in LINKS_DEF:
                    p1_robot, p2_robot = initial_endpoint_positions[link_def['start_frame_name']], initial_endpoint_positions[link_def['end_frame_name']]
                    if check_capsule_capsule_collision(p1_robot, p2_robot, link_def['radius'], p1, p2, radius):
                        in_initial_collision = True
                        break
                # Check for initial distance between goal position and end effector
                if check_capsule_capsule_collision(initial_ee_pos, initial_ee_pos, 0.03, goal_pos, goal_pos, 0.1):
                    in_initial_collision = True
                if in_initial_collision: continue # Try again

                # 3. Check for relevance
                is_relevant = False
                # Check proximity to any robot link
                for link_def in LINKS_DEF:
                    p1_robot, p2_robot = initial_endpoint_positions[link_def['start_frame_name']], initial_endpoint_positions[link_def['end_frame_name']]
                    c_robot, c_obs = get_closest_points_between_segments(p1_robot, p2_robot, p1, p2)
                    if np.linalg.norm(c_robot - c_obs) < (radius + RELEVANCE_DISTANCE_THRESHOLD):
                        is_relevant = True; break
                if is_relevant:
                    is_relevant_and_valid = True; break

                # Check proximity to trajectory line (EE start to goal)
                c_traj, c_obs = get_closest_points_between_segments(initial_ee_pos, goal_pos, p1, p2)
                if np.linalg.norm(c_traj - c_obs) < (radius):
                    is_relevant_and_valid = True; break

            if is_relevant_and_valid:
                obstacles.append({
                    'name': f"obstacle_{j}",
                    'pose_start': {'position': [round(x, 4) for x in p1.tolist()]},
                    'pose_end': {'position': [round(x, 4) for x in p2.tolist()]},
                    'size': {'radius': radius}, 'velocity': {'linear': [0.0, 0.0, 0.0]}
                })
            else:
                generation_successful = False
                # print(f"Warning: Could not place a relevant and valid obstacle {j+1}/{num_obstacles}. Retrying scenario.")
                break # Failed to place this obstacle, so restart the whole scenario generation

        if not generation_successful: continue

        # --- Final Validation Checks (Goal related) ---
        is_valid = True
        for obs in obstacles:
            p1_obs, p2_obs = np.array(obs['pose_start']['position']), np.array(obs['pose_end']['position'])
            if check_capsule_capsule_collision(goal_pos, goal_pos, 0.02, p1_obs, p2_obs, obs['size']['radius']):
                is_valid = False; break
        if not is_valid: continue

        # --- Assemble and Write Scenario File ---
        if generated_count >= NUM_SCENARIOS: break
        
        for gamma in gamma_list:
            for beta in beta_list:
                if generated_count >= NUM_SCENARIOS:
                    break
                
                scenario_name = f"scenario_{generated_count:04d}"
                scenario_data = {
                    'hocbf_controller': {
                        'ros__parameters': {
                            'goal_ee_pos': [round(x, 4) for x in goal_pos.tolist()],
                            'gamma_js': float(gamma),
                            'beta_js': float(beta),
                            'd_margin': 0.0,
                            'output_data_basename': scenario_name,
                            'goal_maintolerance_m': 0.02,
                            'goal_settle_time_s': 1.5,
                            'max_sim_duration_s': 60.0
                        }
                    },
                    'obstacles': obstacles
                }

                file_path = os.path.join(full_output_dir, f"{scenario_name}.yaml")
                with open(file_path, 'w') as f:
                    yaml.dump(scenario_data, f, default_flow_style=False, sort_keys=False)

                generated_count += 1
            if generated_count >= NUM_SCENARIOS:
                break

    print(f"Successfully generated {generated_count} scenario files.")

if __name__ == '__main__':
    main()

