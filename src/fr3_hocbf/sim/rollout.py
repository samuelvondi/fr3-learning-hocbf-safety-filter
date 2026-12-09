#!/usr/bin/env python3

import os
import sys
from types import SimpleNamespace

import yaml
import numpy as np
import pinocchio as pin

from fr3_hocbf.sim.geometry import (
    CapsuleKinematics,
    closest_points_between_segments,
    closest_points_between_segments_batch,
    compute_pair_geometry,
    dot3_rows,
)
from fr3_hocbf.sim.nominal_controller import nominal_controller_js_standalone
from fr3_hocbf.sim.qp_data import get_joint_limits
from fr3_hocbf.sim.qp_solver import (
    Lf_h,
    psi_func,
    solve_hocbf_qp_standalone,
    Lg_psi,
)


NUM_ARM_JOINTS = 7
EE_FRAME_NAME = "fr3_hand_tcp"
MAX_OBSTACLES = 5


def get_default_urdf_path():
    from fr3_hocbf import REPO_ROOT

    package_root = str(REPO_ROOT)
    return os.path.join(package_root, "include", "urdf", "fr3_robot.urdf")


def load_fr3_model(urdf_path=None):
    if urdf_path is None:
        urdf_path = get_default_urdf_path()

    if not os.path.exists(urdf_path):
        raise FileNotFoundError(f"URDF not found at: {urdf_path}")

    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()
    ee_frame_id = model.getFrameId(EE_FRAME_NAME)

    return model, data, ee_frame_id


def build_active_links(model):
    links_def = [
        {"name": "link2_base", "start_frame_name": "fr3_link2_offset1", "end_frame_name": "fr3_link2_offset2", "radius": 0.055},
        {"name": "link2", "start_frame_name": "fr3_link2", "end_frame_name": "fr3_link3", "radius": 0.06},
        {"name": "joint4", "start_frame_name": "fr3_link4", "end_frame_name": "fr3_link5_offset1", "radius": 0.065},
        {"name": "forearm1", "start_frame_name": "fr3_link5_offset2", "end_frame_name": "fr3_link5_offset3", "radius": 0.035},
        {"name": "forearm2", "start_frame_name": "fr3_link5_offset3", "end_frame_name": "fr3_link5", "radius": 0.05},
        {"name": "wrist", "start_frame_name": "fr3_link7_offset1", "end_frame_name": "fr3_hand", "radius": 0.055},
        {"name": "hand", "start_frame_name": "fr3_hand_offset1", "end_frame_name": "fr3_hand_offset2", "radius": 0.03},
        {"name": "end_effector", "start_frame_name": EE_FRAME_NAME, "end_frame_name": EE_FRAME_NAME, "radius": 0.03},
    ]

    active_links = []
    for link_def in links_def:
        active_links.append(
            {
                "name": link_def["name"],
                "start_frame_id": model.getFrameId(link_def["start_frame_name"]),
                "end_frame_id": model.getFrameId(link_def["end_frame_name"]),
                "radius": link_def["radius"],
            }
        )

    return active_links


def get_self_collision_link_pair():
    return [
        ("link2", "hand"),
        ("link2", "end_effector"),
        ("link2", "forearm1"),
    ]


def get_default_initial_q():
    q = np.zeros(7)
    q[:] = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
    return q


def get_default_initial_state(model):
    q_full_init = np.zeros(model.nq)
    dq_full_init = np.zeros(model.nv)
    q_full_init[:7] = get_default_initial_q()
    return q_full_init, dq_full_init


def ee_position(model, data, ee_frame_id: int, q_full: np.ndarray, dq_full: np.ndarray | None = None) -> np.ndarray:
    if dq_full is None:
        pin.forwardKinematics(model, data, q_full)
    else:
        pin.forwardKinematics(model, data, q_full, dq_full, np.zeros(model.nv))
    pin.updateFramePlacements(model, data)
    return data.oMf[ee_frame_id].translation.copy()

def make_rollout_context(urdf_path=None):
    """
    Load reusable FR3 rollout context once.

    We keep the loaded Pinocchio model and static metadata in the context.
    A fresh Pinocchio data object is created per scenario run, since data is
    mutable and cheap to create.
    """
    model, _, ee_frame_id = load_fr3_model(urdf_path)
    active_links = build_active_links(model)
    self_collision_link_pair = get_self_collision_link_pair()
    joint_limits = get_joint_limits()

    return {
        "model": model,
        "ee_frame_id": ee_frame_id,
        "active_links": active_links,
        "self_collision_link_pair": self_collision_link_pair,
        "joint_limits": joint_limits,
        "urdf_path": urdf_path,
    }

def load_scenario_yaml(scenario_path):
    with open(scenario_path, "r") as f:
        config = yaml.safe_load(f)

    hocbf_params = config.get("hocbf_controller", {}).get("ros__parameters", {})
    obstacle_params = config.get("obstacles", [])

    goal_ee_pos = np.array(hocbf_params.get("goal_ee_pos", [0.3, 0.0, 0.5]), dtype=float)
    gamma = float(hocbf_params.get("gamma_js", 2.0))
    beta = float(hocbf_params.get("beta_js", 3.0))
    d_margin = float(hocbf_params.get("d_margin", 0.0))
    goal_tolerance = float(hocbf_params.get("goal_tolerance_m", 0.02))
    goal_settle_time_s = float(hocbf_params.get("goal_settle_time_s", 2.0))
    max_sim_duration_s = float(hocbf_params.get("max_sim_duration_s", 60.0))
    output_basename = hocbf_params.get("output_data_basename", "unnamed_scenario")

    obstacles = []
    for obs in obstacle_params:
        pose_start = np.array(obs["pose_start"]["position"], dtype=float)
        pose_end = pose_start.copy()
        if "pose_end" in obs:
            pose_end = np.array(obs["pose_end"]["position"], dtype=float)

        item = {
            "pose_start": pose_start,
            "pose_end": pose_end,
            "radius": float(obs["size"]["radius"]),
            "velocity": np.array(obs["velocity"]["linear"], dtype=float),
        }
        spawn_time_s = float(obs.get("spawn_time_s", 0.0))
        if spawn_time_s > 0.0:
            # env mode spawn: invisible (padded slot) until spawn_update() reveals it.
            item.update(SPAWN_INIT, spawn_time_s=spawn_time_s)
            # alternative candidates (t = 0 poses), tried after the main entry at spawn time
            item["spawn_candidates"] = tuple(
                {"pose_start": np.array(c["pose_start"], dtype=float), "pose_end": np.array(c["pose_end"], dtype=float),
                 "radius": float(c["radius"]), "velocity": np.array(c.get("velocity", [0.0, 0.0, 0.0]), dtype=float)}
                for c in obs.get("spawn_candidates", []))
        obstacles.append(item)

    if len(obstacles) > MAX_OBSTACLES:
        raise ValueError(
            f"{scenario_path}: {len(obstacles)} obstacles, but the fixed slot layout supports at most "
            f"MAX_OBSTACLES = {MAX_OBSTACLES}; the extra obstacles would be ignored by the QP."
        )

    return {
        "env": config.get("env"),
        "goal_ee_pos": goal_ee_pos,
        "gamma": gamma,
        "beta": beta,
        "d_margin": d_margin,
        "goal_tolerance": goal_tolerance,
        "goal_settle_time_s": goal_settle_time_s,
        "max_sim_duration_s": max_sim_duration_s,
        "output_basename": output_basename,
        "obstacles": obstacles,
    }


def clone_obstacles(obstacles):
    cloned = []
    for obs in obstacles:
        item = {
            "pose_start": np.array(obs["pose_start"], dtype=float).copy(),
            "pose_end": np.array(obs["pose_end"], dtype=float).copy(),
            "radius": float(obs["radius"]),
            "velocity": np.array(obs["velocity"], dtype=float).copy(),
        }
        for key in SPAWN_KEYS:  # present only for spawned obstacles (env mode spawn)
            if key in obs:
                item[key] = obs[key]
        cloned.append(item)
    return cloned


def update_obstacles(obstacles, dt):
    updated = clone_obstacles(obstacles)
    for obs in updated:
        obs["pose_start"] = obs["pose_start"] + obs["velocity"] * dt
        obs["pose_end"] = obs["pose_end"] + obs["velocity"] * dt
        if "n_moves" in obs:
            obs["n_moves"] += 1  # obstacle time = n_moves * dt (post-step time (k+1)*dt at step k)
    return updated


# ---------------------------------------------------------------------
# env mode spawn: obstacle hidden until its spawn time
# ---------------------------------------------------------------------
# A hidden obstacle is treated exactly like a padded slot (zero row, mask 0, same slot index) by
# compute_all_pair_terms, compute_barrier_metrics, compute_critical_pair_features and the sim QP.
SPAWN_INIT = {"visible": False, "n_moves": 0, "spawn_status": "pending", "spawn_n": -1, "spawn_dist": float("nan"),
              "spawn_candidate": -1}
SPAWN_KEYS = ("spawn_time_s", "spawn_candidates") + tuple(SPAWN_INIT)


def obstacle_visible(obs) -> bool:
    return bool(obs.get("visible", True))


def has_spawn(obstacles) -> bool:
    return any("spawn_time_s" in obs for obs in obstacles)


def link_obstacle_surface_dist(model, data, q_full, active_links, obs) -> float:
    """Minimum surface distance between the obstacle capsule and the active robot links at q_full."""
    pin.forwardKinematics(model, data, q_full)
    pin.updateFramePlacements(model, data)
    best = float("inf")
    for link in active_links:
        c_a, c_b, _, _ = closest_points_between_segments(
            data.oMf[link["start_frame_id"]].translation, data.oMf[link["end_frame_id"]].translation,
            obs["pose_start"], obs["pose_end"],
        )
        best = min(best, float(np.linalg.norm(c_a - c_b)) - link["radius"] - obs["radius"])
    return best


def spawn_update(obstacles, model, data, q_full, active_links, dt, min_dist, defer_max_s=1.0):
    """Reveal pending obstacles whose time n_moves*dt has reached spawn_time_s (in place, after update_obstacles).

    Candidates are tried in order: the obstacle's own pose, then its spawn_candidates (t = 0 pose + v*t). The first
    whose surface distance to every link at the current robot state is >= min_dist replaces the obstacle's pose /
    radius / velocity and becomes visible. If none passes, the spawn is deferred by one step; after defer_max_s
    it is skipped (never visible). Returns the indices revealed this step."""
    revealed = []
    for idx, obs in enumerate(obstacles):
        if obs.get("spawn_status") != "pending":
            continue
        t_obs = obs["n_moves"] * dt
        if t_obs < obs["spawn_time_s"] - 1e-9:
            continue
        cands = [{"pose_start": obs["pose_start"], "pose_end": obs["pose_end"], "radius": obs["radius"],
                  "velocity": obs["velocity"]}]
        cands += [{"pose_start": c["pose_start"] + c["velocity"] * t_obs, "pose_end": c["pose_end"] + c["velocity"] * t_obs,
                   "radius": c["radius"], "velocity": c["velocity"]} for c in obs.get("spawn_candidates", ())]
        best = -float("inf")
        for ci, c in enumerate(cands):
            dist = link_obstacle_surface_dist(model, data, q_full, active_links, c)
            best = max(best, dist)
            if dist >= min_dist:
                obs.update(pose_start=np.array(c["pose_start"], dtype=float), pose_end=np.array(c["pose_end"], dtype=float),
                           radius=float(c["radius"]), velocity=np.array(c["velocity"], dtype=float),
                           visible=True, spawn_status="spawned", spawn_n=int(obs["n_moves"]), spawn_dist=dist,
                           spawn_candidate=ci)
                revealed.append(idx)
                break
        else:
            obs["spawn_dist"] = best
            if t_obs - obs["spawn_time_s"] >= defer_max_s - 1e-9:
                obs["spawn_status"] = "skipped"
    return revealed


# ---------------------------------------------------------------------
# per-pair geometry of one state, shared by compute_barrier_metrics and compute_all_pair_terms
# ---------------------------------------------------------------------
def _update_kinematics(model, data, q_full, dq_full):
    pin.forwardKinematics(model, data, q_full, dq_full, np.zeros(model.nv))
    pin.computeJointJacobians(model, data, q_full)
    pin.updateFramePlacements(model, data)


def _link_capsule(model, data, link_info) -> CapsuleKinematics:
    return CapsuleKinematics(
        p0=data.oMf[link_info["start_frame_id"]].translation,
        p1=data.oMf[link_info["end_frame_id"]].translation,
        radius=link_info["radius"],
        J0=pin.getFrameJacobian(model, data, link_info["start_frame_id"], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :],
        J1=pin.getFrameJacobian(model, data, link_info["end_frame_id"], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :],
        name=link_info["name"],
    )


def _pair_entry(pair, J_lg) -> SimpleNamespace:
    """The values of one pair that the two consumers use (new arrays, no views into the pinocchio data)."""
    return SimpleNamespace(
        h=pair.h,
        dist_surfaces=pair.dist_surfaces,
        p_rel=pair.p_rel,
        v_a=pair.v_a,
        v_b=pair.v_b,
        Lf_h=Lf_h(pair.p_rel, pair.v_rel),
        vrel_sq2=float(2.0 * np.dot(pair.v_rel, pair.v_rel)),
        Lg=Lg_psi(J_lg, pair.p_rel, NUM_ARM_JOINTS).astype(float),
    )


def _pair_terms_from_data_loop(model, data, dq_full, obstacles, active_links, self_collision_link_pair, d_margin):
    """Reference implementation, one pair at a time with compute_pair_geometry (_pair_terms_from_data computes the
    same values for all pairs at once; data/dev_tools/check_pair_terms.py compares the two)."""
    obs_terms = []
    for link_info in active_links:
        robot_capsule = _link_capsule(model, data, link_info)
        row = []
        for obs_idx, obs_item in enumerate(obstacles):
            if not obstacle_visible(obs_item):
                row.append(None)
                continue
            obs_capsule = CapsuleKinematics(
                p0=obs_item["pose_start"],
                p1=obs_item["pose_end"],
                radius=obs_item["radius"],
                linear_velocity=obs_item["velocity"],
                name=f"obs_{obs_idx}",
            )
            pair = compute_pair_geometry(robot_capsule, obs_capsule, dq=dq_full, d_margin=d_margin)
            row.append(_pair_entry(pair, pair.J_a))
        obs_terms.append(row)

    self_terms = []
    for link1, link2 in self_collision_link_pair:
        link1_info = next((l for l in active_links if l["name"] == link1), None)
        link2_info = next((l for l in active_links if l["name"] == link2), None)
        if link1_info is None or link2_info is None:
            self_terms.append(None)
            continue
        pair = compute_pair_geometry(_link_capsule(model, data, link1_info), _link_capsule(model, data, link2_info),
                                     dq=dq_full)
        self_terms.append(_pair_entry(pair, pair.J_rel))
    return SimpleNamespace(obs=obs_terms, self=self_terms)


def _pair_terms_from_data(model, data, dq_full, obstacles, active_links, self_collision_link_pair, d_margin):
    """The pair values of _pair_terms_from_data_loop for all pairs at once (NumPy batches): the same operations in the
    same order (3-vector dots summed as np.dot sums them, J dq as a batched matmul, i.e. the same BLAS call per pair),
    so bitwise the same values."""
    dq = np.asarray(dq_full, dtype=float)
    caps = [_link_capsule(model, data, link_info) for link_info in active_links]
    link_index = {}
    for i, link_info in enumerate(active_links):
        link_index.setdefault(link_info["name"], i)  # first match, as next(...) in the loop version

    obs_pairs = [(li, oi) for li in range(len(caps)) for oi, ob in enumerate(obstacles) if obstacle_visible(ob)]
    self_pairs = [(si, link_index[a], link_index[b]) for si, (a, b) in enumerate(self_collision_link_pair)
                  if a in link_index and b in link_index]
    n_obs = len(obs_pairs)
    obs_terms = [[None] * len(obstacles) for _ in active_links]
    self_terms = [None] * len(self_collision_link_pair)
    if n_obs + len(self_pairs) == 0:
        return SimpleNamespace(obs=obs_terms, self=self_terms)

    L0 = np.array([c.p0 for c in caps])
    L1 = np.array([c.p1 for c in caps])
    LR = np.array([c.radius for c in caps])
    LJ0 = np.stack([c.J0 for c in caps])
    LJ1 = np.stack([c.J1 for c in caps])
    obs_caps = [CapsuleKinematics(p0=obstacles[oi]["pose_start"], p1=obstacles[oi]["pose_end"],
                                  radius=obstacles[oi]["radius"], linear_velocity=obstacles[oi]["velocity"])
                for _, oi in obs_pairs]

    la = np.array([li for li, _ in obs_pairs] + [i for _, i, _ in self_pairs], dtype=int)  # side a: robot link
    lb = np.array([j for _, _, j in self_pairs], dtype=int)  # side b of the self pairs
    empty3 = np.empty((0, 3))
    B0 = np.concatenate([np.array([c.p0 for c in obs_caps]).reshape(-1, 3), L0[lb]])
    B1 = np.concatenate([np.array([c.p1 for c in obs_caps]).reshape(-1, 3), L1[lb]])
    rb = np.concatenate([np.array([c.radius for c in obs_caps], dtype=float), LR[lb]])
    margin = np.concatenate([np.full(n_obs, float(d_margin)), np.zeros(len(self_pairs))])  # self pairs: no margin
    ra = LR[la]

    c_a, c_b, s, t = closest_points_between_segments_batch(L0[la], L1[la], B0, B1)
    p_rel = c_a - c_b
    p_sq = dot3_rows(p_rel, p_rel)
    dist_surfaces = np.sqrt(p_sq) - (ra + rb)
    r_eff = (ra + rb) + margin
    h = p_sq - r_eff * r_eff

    J_a = (1.0 - s)[:, None, None] * LJ0[la] + s[:, None, None] * LJ1[la]
    v_a = J_a @ dq
    ts = t[n_obs:]
    J_b_self = (1.0 - ts)[:, None, None] * LJ0[lb] + ts[:, None, None] * LJ1[lb]
    v_b = np.concatenate([np.array([c.linear_velocity for c in obs_caps]).reshape(-1, 3) if n_obs else empty3,
                          J_b_self @ dq])
    v_rel = v_a - v_b
    Lf = 2.0 * dot3_rows(p_rel, v_rel)
    vrel_sq2 = 2.0 * dot3_rows(v_rel, v_rel)
    J_lg = np.concatenate([J_a[:n_obs], J_a[n_obs:] - J_b_self])[:, :, :NUM_ARM_JOINTS]  # obstacles: J_a; self: J_rel
    # 2 p_rel . J (np.dot of a 3-vector and a 3 x 7 matrix), summed in BLAS order from 0
    Lg = 2.0 * (((0.0 + p_rel[:, 0, None] * J_lg[:, 0]) + p_rel[:, 1, None] * J_lg[:, 1]) + p_rel[:, 2, None] * J_lg[:, 2])

    def entry(k):
        return SimpleNamespace(h=float(h[k]), dist_surfaces=float(dist_surfaces[k]), p_rel=p_rel[k], v_a=v_a[k],
                               v_b=v_b[k], Lf_h=Lf[k], vrel_sq2=float(vrel_sq2[k]), Lg=Lg[k])

    for k, (li, oi) in enumerate(obs_pairs):
        obs_terms[li][oi] = entry(k)
    for k, (si, _, _) in enumerate(self_pairs):
        self_terms[si] = entry(n_obs + k)
    return SimpleNamespace(obs=obs_terms, self=self_terms)


def pair_geometry_terms(model, data, q_full, dq_full, obstacles, active_links, self_collision_link_pair, d_margin):
    """Kinematics and per-pair values of one state: .obs[link][obstacle] (None if hidden), .self[pair] (None if a
    link is missing). Pass it as terms= to compute_barrier_metrics / compute_all_pair_terms of the same state to
    compute the pair geometry once (bitwise the same results)."""
    _update_kinematics(model, data, q_full, dq_full)
    return _pair_terms_from_data(model, data, dq_full, obstacles, active_links, self_collision_link_pair, d_margin)


def pair_terms_key(q_full, dq_full, obstacles, d_margin) -> bytes:
    """Bitwise key of everything pair_geometry_terms depends on (besides the fixed model and link lists)."""
    parts = [np.asarray(q_full, dtype=float).tobytes(), np.asarray(dq_full, dtype=float).tobytes(),
             np.float64(d_margin).tobytes()]
    for obs in obstacles:
        parts += [np.asarray(obs["pose_start"], dtype=float).tobytes(), np.asarray(obs["pose_end"], dtype=float).tobytes(),
                  np.float64(obs["radius"]).tobytes(), np.asarray(obs["velocity"], dtype=float).tobytes(),
                  b"v" if obstacle_visible(obs) else b"h"]
    return b"|".join(parts)


def compute_barrier_metrics(
    model,
    data,
    q_full,
    dq_full,
    obstacles,
    active_links,
    self_collision_link_pair,
    d_margin,
    gamma,
    terms=None,
):
    """min h, min psi, min surface distance and the argmin pair of one state. terms: pair_geometry_terms() of the
    same state (optional, computed here if None)."""
    _update_kinematics(model, data, q_full, dq_full)
    if terms is None:
        terms = _pair_terms_from_data(model, data, dq_full, obstacles, active_links, self_collision_link_pair, d_margin)

    min_h = float("inf")
    min_psi = float("inf")
    min_dist = float("inf")
    argmin = {"min_h": float("inf"), "link": "", "obs": "", "link_vn": float("nan"), "obs_vn": float("nan"),
              "obs_speed": float("nan")}

    for li, link_info in enumerate(active_links):
        for obs_idx, obs_item in enumerate(obstacles):
            pair = terms.obs[li][obs_idx]
            if pair is None:  # hidden obstacle
                continue
            if pair.h < argmin["min_h"]:
                argmin = _argmin_info(pair, link_info["name"], obs_idx, obs_item["velocity"])
            min_h = min(min_h, pair.h)
            min_dist = min(min_dist, pair.dist_surfaces)
            min_psi = min(min_psi, psi_func(pair.h, pair.Lf_h, gamma))

    for si, (link1, link2) in enumerate(self_collision_link_pair):
        pair = terms.self[si]
        if pair is None:
            continue
        if pair.h < argmin["min_h"]:
            argmin = _argmin_info(pair, link1, f"self:{link2}", np.zeros(3))
        min_h = min(min_h, pair.h)
        min_dist = min(min_dist, pair.dist_surfaces)
        min_psi = min(min_psi, psi_func(pair.h, pair.Lf_h, gamma))

    return {
        "min_h": min_h,
        "min_psi": min_psi,
        "min_dist": min_dist,
        # argmin pair of min_h (logging only)
        "min_h_link": argmin["link"],
        "min_h_obs": argmin["obs"],
        "min_h_link_vn": argmin["link_vn"],
        "min_h_obs_vn": argmin["obs_vn"],
        "min_h_obs_speed": argmin["obs_speed"],
    }


def compute_pair_extras(model, data, q_full, dq_full, obstacles, active_links, self_collision_link_pair):
    """Logging only (--log-pair-rows): per pair row, in the order of compute_all_pair_terms, the surface distance,
    the closing speed -n.v_rel (> 0: approaching) and the obstacle speed along n (> 0: moving towards the link),
    with n the unit vector from the obstacle (b) to the link (a). NaN for padded / hidden slots."""
    pin.forwardKinematics(model, data, q_full, dq_full, np.zeros(model.nv))
    pin.computeJointJacobians(model, data, q_full)
    pin.updateFramePlacements(model, data)
    n_rows = len(active_links) * MAX_OBSTACLES + len(self_collision_link_pair)
    dist, closing, obs_vn = (np.full(n_rows, np.nan) for _ in range(3))

    def capsule(link):
        J0 = pin.getFrameJacobian(model, data, link["start_frame_id"], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
        J1 = pin.getFrameJacobian(model, data, link["end_frame_id"], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
        return CapsuleKinematics(p0=data.oMf[link["start_frame_id"]].translation, p1=data.oMf[link["end_frame_id"]].translation,
                                 radius=link["radius"], J0=J0, J1=J1, name=link["name"])

    def fill(r, pair):
        n = pair.p_rel / max(float(np.linalg.norm(pair.p_rel)), 1e-12)
        dist[r] = pair.dist_surfaces
        closing[r] = -float(np.dot(n, pair.v_rel))
        obs_vn[r] = float(np.dot(n, pair.v_b))

    for li, link in enumerate(active_links):
        cap = capsule(link)
        for oi in range(MAX_OBSTACLES):
            if oi < len(obstacles) and obstacle_visible(obstacles[oi]):
                ob = obstacles[oi]
                fill(li * MAX_OBSTACLES + oi, compute_pair_geometry(
                    cap, CapsuleKinematics(p0=ob["pose_start"], p1=ob["pose_end"], radius=ob["radius"],
                                           linear_velocity=ob["velocity"]), dq=dq_full))
    by_name = {l["name"]: l for l in active_links}
    for si, (a, b) in enumerate(self_collision_link_pair):
        if a in by_name and b in by_name:
            fill(len(active_links) * MAX_OBSTACLES + si, compute_pair_geometry(capsule(by_name[a]), capsule(by_name[b]), dq=dq_full))
    return {"dist_all": dist, "closing_all": closing, "obs_vn_all": obs_vn}


def _argmin_info(pair, link_name, obs, obs_velocity):
    """Normal velocities of the closest points, n from the obstacle (b) to the link (a):
    link_vn > 0: link moves away; obs_vn > 0: obstacle moves towards the link."""
    r = float(np.linalg.norm(pair.p_rel))
    n = pair.p_rel / r if r > 1e-12 else np.zeros(3)
    return {
        "min_h": float(pair.h), "link": link_name, "obs": obs,
        "link_vn": float(np.dot(pair.v_a, n)), "obs_vn": float(np.dot(pair.v_b, n)),
        "obs_speed": float(np.linalg.norm(obs_velocity)),
    }


def compute_all_pair_terms(
    model,
    data,
    q_full,
    dq_full,
    obstacles,
    active_links,
    self_collision_link_pair,
    d_margin,
    terms=None,
):
    """
    Build all pairwise HOCBF row terms in a fixed deterministic order.

    Fixed order:
    1) robot-obstacle rows:
       for each active link, for obstacle slots 0..MAX_OBSTACLES-1
    2) self-collision rows:
       for each pair in self_collision_link_pair

    For missing obstacle slots, we pad with zero rows and mask=0.
    For real rows, mask follows Davide's activation logic:
      - robot-obstacle active iff h < 0.07
      - self-collision active iff h < 0.03

    terms: pair_geometry_terms() of the same state (optional, computed here if None). The kinematics are updated
    either way, so the pinocchio data is left as before.
    """
    _update_kinematics(model, data, q_full, dq_full)
    if terms is None:
        terms = _pair_terms_from_data(model, data, dq_full, obstacles, active_links, self_collision_link_pair, d_margin)

    rows_h = []
    rows_Lf_h = []
    rows_vrel_sq2 = []
    rows_Lg = []
    rows_mask = []

    def add_row(pair, h_active):
        rows_h.append(float(pair.h))
        rows_Lf_h.append(float(pair.Lf_h))
        rows_vrel_sq2.append(pair.vrel_sq2)
        rows_Lg.append(pair.Lg)
        rows_mask.append(1.0 if pair.h < h_active else 0.0)  # Davide's activation logic

    def add_padding():
        rows_h.append(0.0)
        rows_Lf_h.append(0.0)
        rows_vrel_sq2.append(0.0)
        rows_Lg.append(np.zeros(NUM_ARM_JOINTS, dtype=float))
        rows_mask.append(0.0)

    # robot-obstacle rows: fixed obstacle slots 0..MAX_OBSTACLES-1 (missing or hidden: padded slot)
    for li in range(len(active_links)):
        for obs_idx in range(MAX_OBSTACLES):
            pair = terms.obs[li][obs_idx] if obs_idx < len(obstacles) else None
            if pair is not None:
                add_row(pair, 0.07)
            else:
                add_padding()

    # self-collision rows: fixed order from self_collision_link_pair
    for pair in terms.self:
        if pair is not None:
            add_row(pair, 0.03)
        else:
            add_padding()

    h_all = np.array(rows_h, dtype=float)
    Lf_h_all = np.array(rows_Lf_h, dtype=float)
    vrel_sq2_all = np.array(rows_vrel_sq2, dtype=float)
    Lg_psi_all = np.array(rows_Lg, dtype=float)
    pair_mask = np.array(rows_mask, dtype=float)

    expected_rows = len(active_links) * MAX_OBSTACLES + len(self_collision_link_pair)
    assert h_all.shape == (expected_rows,)
    assert Lf_h_all.shape == (expected_rows,)
    assert vrel_sq2_all.shape == (expected_rows,)
    assert Lg_psi_all.shape == (expected_rows, NUM_ARM_JOINTS)
    assert pair_mask.shape == (expected_rows,)

    return {
        "h_all": h_all,
        "Lf_h_all": Lf_h_all,
        "vrel_sq2_all": vrel_sq2_all,
        "Lg_psi_all": Lg_psi_all,
        "pair_mask": pair_mask,
    }


def compute_critical_pair_features(
    model,
    data,
    q_full,
    dq_full,
    obstacles,
    active_links,
    self_collision_link_pair,
    d_margin,
):
    pin.forwardKinematics(model, data, q_full, dq_full, np.zeros(model.nv))
    pin.computeJointJacobians(model, data, q_full)
    pin.updateFramePlacements(model, data)

    best = None

    # robot-obstacle pairs
    for link_info in active_links:
        start_frame_id = link_info["start_frame_id"]
        end_frame_id = link_info["end_frame_id"]
        link_radius_val = link_info["radius"]

        p1 = data.oMf[start_frame_id].translation
        p2 = data.oMf[end_frame_id].translation

        J_start = pin.getFrameJacobian(
            model, data, start_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]
        J_end = pin.getFrameJacobian(
            model, data, end_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]

        robot_capsule = CapsuleKinematics(
            p0=p1,
            p1=p2,
            radius=link_radius_val,
            J0=J_start,
            J1=J_end,
            name=link_info["name"],
        )

        for obs_idx, obs_item in enumerate(obstacles):
            if not obstacle_visible(obs_item):
                continue
            obs_capsule = CapsuleKinematics(
                p0=obs_item["pose_start"],
                p1=obs_item["pose_end"],
                radius=obs_item["radius"],
                linear_velocity=obs_item["velocity"],
                name=f"obs_{obs_idx}",
            )

            pair = compute_pair_geometry(
                robot_capsule,
                obs_capsule,
                dq=dq_full,
                d_margin=d_margin,
            )

            p_rel = pair.p_rel
            norm_p = np.linalg.norm(p_rel)
            n_crit = p_rel / (norm_p + 1e-8)

            d_crit = pair.dist_surfaces - d_margin
            d_dot_crit = float(n_crit @ pair.v_rel)

            h_crit = float(pair.h)
            Lf_h_crit = float(Lf_h(pair.p_rel, pair.v_rel))
            vrel_sq2_crit = float(2.0 * np.dot(pair.v_rel, pair.v_rel))
            Lg_psi_crit = Lg_psi(pair.J_a, pair.p_rel, NUM_ARM_JOINTS).astype(float)

            tau_crit = 0.0

            candidate = {
                "n_crit": n_crit,
                "d_crit": d_crit,
                "d_dot_crit": d_dot_crit,
                "tau_crit": tau_crit,
                "h_crit": h_crit,
                "Lf_h_crit": Lf_h_crit,
                "vrel_sq2_crit": vrel_sq2_crit,
                "Lg_psi_crit": Lg_psi_crit,
            }

            if best is None or candidate["d_crit"] < best["d_crit"]:
                best = candidate

    # self-collision pairs
    for link1, link2 in self_collision_link_pair:
        link1_info = next((l for l in active_links if l["name"] == link1), None)
        link2_info = next((l for l in active_links if l["name"] == link2), None)

        if link1_info is None or link2_info is None:
            continue

        start_frame_id_1 = link1_info["start_frame_id"]
        end_frame_id_1 = link1_info["end_frame_id"]
        link_radius_val_1 = link1_info["radius"]

        start_frame_id_2 = link2_info["start_frame_id"]
        end_frame_id_2 = link2_info["end_frame_id"]
        link_radius_val_2 = link2_info["radius"]

        p1_1 = data.oMf[start_frame_id_1].translation
        p2_1 = data.oMf[end_frame_id_1].translation
        p1_2 = data.oMf[start_frame_id_2].translation
        p2_2 = data.oMf[end_frame_id_2].translation

        J1_start = pin.getFrameJacobian(
            model, data, start_frame_id_1, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]
        J1_end = pin.getFrameJacobian(
            model, data, end_frame_id_1, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]

        J2_start = pin.getFrameJacobian(
            model, data, start_frame_id_2, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]
        J2_end = pin.getFrameJacobian(
            model, data, end_frame_id_2, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, :]

        link1_capsule = CapsuleKinematics(
            p0=p1_1,
            p1=p2_1,
            radius=link_radius_val_1,
            J0=J1_start,
            J1=J1_end,
            name=link1,
        )

        link2_capsule = CapsuleKinematics(
            p0=p1_2,
            p1=p2_2,
            radius=link_radius_val_2,
            J0=J2_start,
            J1=J2_end,
            name=link2,
        )

        pair = compute_pair_geometry(
            link1_capsule,
            link2_capsule,
            dq=dq_full,
        )

        p_rel = pair.p_rel
        norm_p = np.linalg.norm(p_rel)
        n_crit = p_rel / (norm_p + 1e-8)

        d_crit = pair.dist_surfaces
        d_dot_crit = float(n_crit @ pair.v_rel)

        h_crit = float(pair.h)
        Lf_h_crit = float(Lf_h(pair.p_rel, pair.v_rel))
        vrel_sq2_crit = float(2.0 * np.dot(pair.v_rel, pair.v_rel))
        Lg_psi_crit = Lg_psi(pair.J_rel, pair.p_rel, NUM_ARM_JOINTS).astype(float)

        tau_crit = 1.0

        candidate = {
            "n_crit": n_crit,
            "d_crit": d_crit,
            "d_dot_crit": d_dot_crit,
            "tau_crit": tau_crit,
            "h_crit": h_crit,
            "Lf_h_crit": Lf_h_crit,
            "vrel_sq2_crit": vrel_sq2_crit,
            "Lg_psi_crit": Lg_psi_crit,
        }

        if best is None or candidate["d_crit"] < best["d_crit"]:
            best = candidate

    if best is None:
        return {
            "n_crit": np.zeros(3, dtype=float),
            "d_crit": 0.0,
            "d_dot_crit": 0.0,
            "tau_crit": 0.0,
            "h_crit": 0.0,
            "Lf_h_crit": 0.0,
            "vrel_sq2_crit": 0.0,
            "Lg_psi_crit": np.zeros(NUM_ARM_JOINTS, dtype=float),
        }

    return best


def rollout_step(
    model,
    data,
    ee_frame_id,
    active_links,
    self_collision_link_pair,
    joint_limits,
    q_full,
    dq_full,
    target_ee_pos_cartesian,
    target_prev,
    obstacles,
    dt,
    gamma,
    beta,
    d_margin,
    move_obstacles=True,
):
    q_full = np.array(q_full, dtype=float).copy()
    dq_full = np.array(dq_full, dtype=float).copy()
    target_prev = np.array(target_prev, dtype=float).copy()

    if move_obstacles:
        next_obstacles = update_obstacles(obstacles, dt)
    else:
        next_obstacles = clone_obstacles(obstacles)

    all_pair_terms = compute_all_pair_terms(
        model=model,
        data=data,
        q_full=q_full,
        dq_full=dq_full,
        obstacles=next_obstacles,
        active_links=active_links,
        self_collision_link_pair=self_collision_link_pair,
        d_margin=d_margin,
    )

    critical_pair = compute_critical_pair_features(
        model=model,
        data=data,
        q_full=q_full,
        dq_full=dq_full,
        obstacles=next_obstacles,
        active_links=active_links,
        self_collision_link_pair=self_collision_link_pair,
        d_margin=d_margin,
    )

    q_arm_curr = q_full[:NUM_ARM_JOINTS]
    dq_arm_curr = dq_full[:NUM_ARM_JOINTS]

    ddq_nominal_arm, target_next = nominal_controller_js_standalone(
        model=model,
        data=data,
        ee_frame_id=ee_frame_id,
        q_arm_curr=q_arm_curr,
        dq_arm_curr=dq_arm_curr,
        target_ee_pos_cartesian=target_ee_pos_cartesian,
        target=target_prev,
    )

    ddq_safe_arm, qp_solved = solve_hocbf_qp_standalone(
        model=model,
        data=data,
        num_arm_joints=NUM_ARM_JOINTS,
        dt_val=dt,
        q_full_curr=q_full,
        dq_full_curr=dq_full,
        ddq_nominal_arm_val=ddq_nominal_arm,
        current_gamma_js_val=gamma,
        current_beta_js_val=beta,
        d_margin=d_margin,
        current_obstacles_list_sim=next_obstacles,
        active_links_list=active_links,
        self_collision_link_pair=self_collision_link_pair,
        ddq_min_arm=joint_limits["ddq_min_arm"],
        ddq_max_arm=joint_limits["ddq_max_arm"],
        dq_min_arm=joint_limits["dq_min_arm"],
        dq_max_arm=joint_limits["dq_max_arm"],
        q_min_arm=joint_limits["q_min_arm"],
        q_max_arm=joint_limits["q_max_arm"],
    )

    if qp_solved:
        next_dq_arm = dq_arm_curr + ddq_safe_arm * dt
        next_q_arm = q_arm_curr + dq_arm_curr * dt + 0.5 * ddq_safe_arm * dt ** 2
    else:
        next_dq_arm = dq_arm_curr.copy()
        next_q_arm = q_arm_curr.copy()

    next_q_full = q_full.copy()
    next_dq_full = dq_full.copy()

    next_q_full[:NUM_ARM_JOINTS] = next_q_arm
    next_dq_full[:NUM_ARM_JOINTS] = next_dq_arm

    metrics = compute_barrier_metrics(
        model=model,
        data=data,
        q_full=next_q_full,
        dq_full=next_dq_full,
        obstacles=next_obstacles,
        active_links=active_links,
        self_collision_link_pair=self_collision_link_pair,
        d_margin=d_margin,
        gamma=gamma,
    )

    # raw geometry features for NN input
    # assuming h = d - d_margin  ->  d = h + d_margin
    # and d_dot = Lf_h
    d_all = all_pair_terms["h_all"] + d_margin
    d_dot_all = all_pair_terms["Lf_h_all"].copy()

    info = {
        "ddq_nominal_arm": ddq_nominal_arm.copy(),
        "ddq_safe_arm": ddq_safe_arm.copy(),
        "qp_solved": qp_solved,
        "target_prev": target_prev.copy(),
        "target_next": target_next.copy(),
        "obstacles_next": clone_obstacles(next_obstacles),
        "min_h": metrics["min_h"],
        "min_psi": metrics["min_psi"],
        "min_dist": metrics["min_dist"],
        "n_crit": critical_pair["n_crit"].copy(),
        "d_crit": critical_pair["d_crit"],
        "d_dot_crit": critical_pair["d_dot_crit"],
        "tau_crit": critical_pair["tau_crit"],
        "h_crit": critical_pair["h_crit"],
        "Lf_h_crit": critical_pair["Lf_h_crit"],
        "vrel_sq2_crit": critical_pair["vrel_sq2_crit"],
        "Lg_psi_crit": critical_pair["Lg_psi_crit"].copy(),
        "h_all": all_pair_terms["h_all"].copy(),
        "Lf_h_all": all_pair_terms["Lf_h_all"].copy(),
        "vrel_sq2_all": all_pair_terms["vrel_sq2_all"].copy(),
        "Lg_psi_all": all_pair_terms["Lg_psi_all"].copy(),
        "pair_mask": all_pair_terms["pair_mask"].copy(),
        "d_all": d_all.copy(),
        "d_dot_all": d_dot_all.copy(),
    }

    return next_q_full, next_dq_full, target_next, next_obstacles, info


def rollout_episode(
    model,
    data,
    ee_frame_id,
    active_links,
    self_collision_link_pair,
    joint_limits,
    q_full_init,
    dq_full_init,
    target_ee_pos_cartesian,
    obstacles_init,
    dt,
    gamma,
    beta,
    d_margin,
    num_steps,
    target_init=None,
    move_obstacles=True,
):
    q_full = np.array(q_full_init, dtype=float).copy()
    dq_full = np.array(dq_full_init, dtype=float).copy()
    if has_spawn(obstacles_init):
        raise NotImplementedError("rollout_episode does not support spawned obstacles (spawn_time_s > 0); "
                                  "use compare_rollout_policies or run_pd_only_scenarios.")
    obstacles = clone_obstacles(obstacles_init)

    if target_init is None:
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacements(model, data)
        target_prev = data.oMf[ee_frame_id].translation.copy()
    else:
        target_prev = np.array(target_init, dtype=float).copy()

    history = []

    for k in range(num_steps):
        next_q_full, next_dq_full, target_next, obstacles, info = rollout_step(
            model=model,
            data=data,
            ee_frame_id=ee_frame_id,
            active_links=active_links,
            self_collision_link_pair=self_collision_link_pair,
            joint_limits=joint_limits,
            q_full=q_full,
            dq_full=dq_full,
            target_ee_pos_cartesian=target_ee_pos_cartesian,
            target_prev=target_prev,
            obstacles=obstacles,
            dt=dt,
            gamma=gamma,
            beta=beta,
            d_margin=d_margin,
            move_obstacles=move_obstacles,
        )

        history.append(
            {
                "step": k,
                "time": k * dt,
                "q_full": q_full.copy(),
                "dq_full": dq_full.copy(),
                "q_arm": q_full[:NUM_ARM_JOINTS].copy(),
                "dq_arm": dq_full[:NUM_ARM_JOINTS].copy(),
                "target_prev": target_prev.copy(),
                "target_next": target_next.copy(),
                "ddq_nominal_arm": info["ddq_nominal_arm"].copy(),
                "ddq_safe_arm": info["ddq_safe_arm"].copy(),
                "qp_solved": info["qp_solved"],
                "min_h": info["min_h"],
                "min_psi": info["min_psi"],
                "min_dist": info["min_dist"],
                "gamma": gamma,
                "beta": beta,
                "d_margin": d_margin,
                "obstacles": clone_obstacles(obstacles),
                "next_q_full": next_q_full.copy(),
                "next_dq_full": next_dq_full.copy(),
                "n_crit": info["n_crit"].copy(),
                "d_crit": info["d_crit"],
                "d_dot_crit": info["d_dot_crit"],
                "tau_crit": info["tau_crit"],
                "h_crit": info["h_crit"],
                "Lf_h_crit": info["Lf_h_crit"],
                "vrel_sq2_crit": info["vrel_sq2_crit"],
                "Lg_psi_crit": info["Lg_psi_crit"].copy(),
                "h_all": info["h_all"].copy(),
                "Lf_h_all": info["Lf_h_all"].copy(),
                "vrel_sq2_all": info["vrel_sq2_all"].copy(),
                "Lg_psi_all": info["Lg_psi_all"].copy(),
                "pair_mask": info["pair_mask"].copy(),
                "d_all": info["d_all"].copy(),
                "d_dot_all": info["d_dot_all"].copy(),
            }
        )

        q_full = next_q_full
        dq_full = next_dq_full
        target_prev = target_next

    return history


def run_rollout_from_scenario_with_context(context, scenario_path):
    """
    Run one rollout using a preloaded reusable context.

    This is the function that parallel workers should call.
    """
    model = context["model"]
    ee_frame_id = context["ee_frame_id"]
    active_links = context["active_links"]
    self_collision_link_pair = context["self_collision_link_pair"]
    joint_limits = context["joint_limits"]

    # fresh mutable Pinocchio data per scenario run
    data = model.createData()

    scenario = load_scenario_yaml(scenario_path)
    q_full_init, dq_full_init = get_default_initial_state(model)

    dt = 1.0 / 50.0
    num_steps = int(scenario["max_sim_duration_s"] / dt)

    pin.forwardKinematics(model, data, q_full_init)
    pin.updateFramePlacements(model, data)
    target_init = data.oMf[ee_frame_id].translation.copy()

    history = rollout_episode(
        model=model,
        data=data,
        ee_frame_id=ee_frame_id,
        active_links=active_links,
        self_collision_link_pair=self_collision_link_pair,
        joint_limits=joint_limits,
        q_full_init=q_full_init,
        dq_full_init=dq_full_init,
        target_ee_pos_cartesian=scenario["goal_ee_pos"],
        obstacles_init=scenario["obstacles"],
        dt=dt,
        gamma=scenario["gamma"],
        beta=scenario["beta"],
        d_margin=scenario["d_margin"],
        num_steps=num_steps,
        target_init=target_init,
        move_obstacles=True,
    )

    dataset = history_to_dataset(history)

    last = history[-1]

    q_final = last["next_q_full"].copy()
    pin.forwardKinematics(model, data, q_final)
    pin.updateFramePlacements(model, data)
    ee_final = data.oMf[ee_frame_id].translation.copy()

    dist_to_goal = np.linalg.norm(ee_final - scenario["goal_ee_pos"])

    summary = {
        "scenario": scenario["output_basename"],
        "steps": len(history),
        "final_qp_solved": last["qp_solved"],
        "final_min_h": last["min_h"],
        "final_min_psi": last["min_psi"],
        "final_min_dist": last["min_dist"],
        "final_dist_to_goal": dist_to_goal,
        "final_q_arm": q_final[:7].copy(),
        "history": history,
        "scenario_data": scenario,
        "dataset": dataset,
    }

    return summary


def run_rollout_from_scenario(scenario_path, urdf_path=None):
    """
    Backward-compatible convenience wrapper for single-scenario use.
    """
    context = make_rollout_context(urdf_path=urdf_path)
    return run_rollout_from_scenario_with_context(context, scenario_path)

def history_to_dataset(history):
    dataset = {
        "q_arm": [],
        "dq_arm": [],
        "target_prev": [],
        "target_next": [],
        "ddq_nominal_arm": [],
        "ddq_safe_arm": [],
        "qp_solved": [],
        "min_h": [],
        "min_psi": [],
        "min_dist": [],
        "gamma": [],
        "beta": [],
        "d_margin": [],
        "time": [],
        "n_crit": [],
        "d_crit": [],
        "d_dot_crit": [],
        "tau_crit": [],
        "h_crit": [],
        "Lf_h_crit": [],
        "vrel_sq2_crit": [],
        "Lg_psi_crit": [],
        "h_all": [],
        "Lf_h_all": [],
        "vrel_sq2_all": [],
        "Lg_psi_all": [],
        "pair_mask": [],
        "d_all": [],
        "d_dot_all": [],
    }

    for step in history:
        dataset["q_arm"].append(step["q_arm"])
        dataset["dq_arm"].append(step["dq_arm"])
        dataset["target_prev"].append(step["target_prev"])
        dataset["target_next"].append(step["target_next"])
        dataset["ddq_nominal_arm"].append(step["ddq_nominal_arm"])
        dataset["ddq_safe_arm"].append(step["ddq_safe_arm"])
        dataset["qp_solved"].append(step["qp_solved"])
        dataset["min_h"].append(step["min_h"])
        dataset["min_psi"].append(step["min_psi"])
        dataset["min_dist"].append(step["min_dist"])
        dataset["gamma"].append(step["gamma"])
        dataset["beta"].append(step["beta"])
        dataset["d_margin"].append(step["d_margin"])
        dataset["time"].append(step["time"])
        dataset["n_crit"].append(step["n_crit"])
        dataset["d_crit"].append(step["d_crit"])
        dataset["d_dot_crit"].append(step["d_dot_crit"])
        dataset["tau_crit"].append(step["tau_crit"])
        dataset["h_crit"].append(step["h_crit"])
        dataset["Lf_h_crit"].append(step["Lf_h_crit"])
        dataset["vrel_sq2_crit"].append(step["vrel_sq2_crit"])
        dataset["Lg_psi_crit"].append(step["Lg_psi_crit"])
        dataset["h_all"].append(step["h_all"])
        dataset["Lf_h_all"].append(step["Lf_h_all"])
        dataset["vrel_sq2_all"].append(step["vrel_sq2_all"])
        dataset["Lg_psi_all"].append(step["Lg_psi_all"])
        dataset["pair_mask"].append(step["pair_mask"])
        dataset["d_all"].append(step["d_all"])
        dataset["d_dot_all"].append(step["d_dot_all"])

    for key in dataset:
        dataset[key] = np.array(dataset[key])

    return dataset


def save_dataset_npz(dataset, output_path):
    np.savez(output_path, **dataset)


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m fr3_hocbf.sim.rollout <scenario_yaml_path> [output_npz_path]")
        return

    scenario_path = sys.argv[1]

    if len(sys.argv) >= 3:
        output_npz = sys.argv[2]
    else:
        output_npz = None

    result = run_rollout_from_scenario(scenario_path)

    print("scenario =", result["scenario"])
    print("steps =", result["steps"])
    print("final_qp_solved =", result["final_qp_solved"])
    print("final_min_h =", result["final_min_h"])
    print("final_min_psi =", result["final_min_psi"])
    print("final_min_dist =", result["final_min_dist"])
    print("final_dist_to_goal =", result["final_dist_to_goal"])
    print("final_q_arm =", result["final_q_arm"])

    if output_npz is None:
        output_npz = result["scenario"] + "_offline_rollout.npz"

    save_dataset_npz(result["dataset"], output_npz)
    print("saved_dataset =", output_npz)


if __name__ == "__main__":
    main()