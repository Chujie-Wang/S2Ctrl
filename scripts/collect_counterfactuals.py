import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from s2ctrl.camera import get_camera_params, get_table_z, support_to_heights, uv_to_world_z, world_to_uv
from s2ctrl.model import compute_geo_vector, compute_gt_3d_residuals
from s2ctrl.vla import RLinfPi05Policy


def _crn_noise(key: str, step_t: int) -> np.ndarray:
    digest = hashlib.sha256(f"S2CTRL_L90|{key}|{step_t}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**32 - 1)
    return np.random.default_rng(seed).standard_normal((1, 10, 32)).astype(np.float32)


def _servo_action(delta_xyz: np.ndarray, grip: float, max_cmd: float = 0.65) -> np.ndarray:
    cmd = np.zeros(7, dtype=np.float32)
    cmd[:3] = np.clip(delta_xyz * 9.0, -max_cmd, max_cmd)
    cmd[6] = float(grip)
    return cmd


def _execute_target_redirection(env, obs, p_tgt: np.ndarray, max_steps: int = 50):
    steps = 0
    done = False
    wp = np.array([p_tgt[0], p_tgt[1], float(p_tgt[2]) + 0.055], dtype=np.float64)
    for _ in range(max_steps):
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        err = wp - eef
        if np.linalg.norm(err[:2]) < 0.020 and abs(err[2]) < 0.030:
            break
        obs, _, done, _ = env.step(_servo_action(err, grip=-1.0, max_cmd=0.65))
        steps += 1
        if done:
            break
    return obs, steps, done


def _execute_destination_redirection(
    env,
    obs,
    p_dst: np.ndarray,
    z_clear: float,
    grasp_type: str = "center",
    grasp_offset_xy: Optional[np.ndarray] = None,
    dest_support: str = "table",
    max_steps: int = 110,
):
    steps = 0
    done = False
    off_xy = np.zeros(2, dtype=np.float64)
    if grasp_type == "rim" and grasp_offset_xy is not None:
        off_xy = np.clip(np.asarray(grasp_offset_xy, dtype=np.float64), -0.055, 0.055)
    dst_xy = p_dst[:2] - off_xy
    z_hi = max(z_clear, float(p_dst[2]) + 0.14)
    z_drop = float(p_dst[2]) + (0.065 if dest_support in ("basket", "rack") else 0.050)
    for _ in range(25):
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        if eef[2] >= z_hi - 0.02:
            break
        obs, _, done, _ = env.step(_servo_action(np.array([0.0, 0.0, z_hi - eef[2]]), grip=1.0, max_cmd=0.65))
        steps += 1
        if done or steps >= max_steps:
            return obs, steps, done
    wp_hi = np.array([dst_xy[0], dst_xy[1], z_hi], dtype=np.float64)
    for _ in range(55):
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        err = wp_hi - eef
        if np.linalg.norm(err[:2]) < 0.020:
            break
        obs, _, done, _ = env.step(_servo_action(err, grip=1.0, max_cmd=0.65))
        steps += 1
        if done or steps >= max_steps:
            return obs, steps, done
    wp_lo = np.array([dst_xy[0], dst_xy[1], z_drop], dtype=np.float64)
    for _ in range(30):
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        err = wp_lo - eef
        if abs(err[2]) < 0.018 and np.linalg.norm(err[:2]) < 0.025:
            break
        obs, _, done, _ = env.step(_servo_action(err, grip=1.0, max_cmd=0.45))
        steps += 1
        if done or steps >= max_steps:
            return obs, steps, done
    for k in range(10):
        dz = 0.0 if k < 4 else 0.08
        obs, _, done, _ = env.step(_servo_action(np.array([0.0, 0.0, dz]), grip=-1.0, max_cmd=0.40))
        steps += 1
        if done or steps >= max_steps:
            break
    return obs, steps, done


def _execute_grasp_recovery(env, obs, p_tgt: np.ndarray, max_steps: int = 55):
    steps = 0
    done = False
    for _ in range(6):
        obs, _, done, _ = env.step(_servo_action(np.array([0.0, 0.0, 0.04]), grip=-1.0, max_cmd=0.45))
        steps += 1
        if done:
            return obs, steps, done
    obs, s2, done = _execute_target_redirection(env, obs, p_tgt, max_steps=max(10, max_steps - steps))
    return obs, steps + s2, done


def _make_obs_dict(obs: Dict) -> Dict[str, np.ndarray]:
    from robosuite.utils.transform_utils import quat2axisangle

    main = obs["agentview_image"][::-1, ::-1].copy()
    wrist = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)
    aa = quat2axisangle(quat).astype(np.float32)
    gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:2]
    state = np.concatenate([eef, aa, gq], axis=0).astype(np.float32)
    return {"main_images": main[None], "wrist_images": wrist[None], "states": state[None]}


def _save_sim_state(env) -> Dict:
    sim = env.sim
    m, d = sim.model._model, sim.data._data
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    buf = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, buf, spec)
    ctrl = env.env.robots[0].controller
    cstate = {}
    for k in ("goal_pos", "goal_ori", "ee_pos", "ee_ori_mat", "ref_pos", "ref_ori_mat"):
        val = getattr(ctrl, k, None)
        if val is not None:
            cstate[k] = np.array(val, copy=True)
    return {"buf": buf, "cstate": cstate, "timestep": int(getattr(env.env, "timestep", 0))}


def _restore_sim_state(env, snap: Dict) -> None:
    sim = env.sim
    m, d = sim.model._model, sim.data._data
    mujoco.mj_setState(m, d, snap["buf"], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    sim.forward()
    env.env.done = False
    env.env.timestep = int(snap.get("timestep", 0))
    ctrl = env.env.robots[0].controller
    ctrl.reset_goal()
    for k, val in snap["cstate"].items():
        if hasattr(ctrl, k):
            setattr(ctrl, k, np.array(val, copy=True))


def _grip_gap(obs: Dict) -> float:
    gq = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
    return float(abs(gq[0] - gq[1]))


def _predict_chunk(policy: RLinfPi05Policy, obs: Dict, lang: str, key: str, step_t: int) -> np.ndarray:
    return policy.predict_chunk(_make_obs_dict(obs), lang, noise_np=_crn_noise(key, step_t))


def _rollout_tail(env, obs, policy: RLinfPi05Policy, lang: str, key: str, start_step: int, max_steps: int = 230) -> Tuple[int, int]:
    t = start_step
    if env.check_success():
        return 1, t
    while t < max_steps:
        acts = _predict_chunk(policy, obs, lang, key, t)
        for j in range(5):
            if t >= max_steps:
                break
            obs, _, done, _ = env.step(acts[j])
            t += 1
            if done or env.check_success():
                return (1 if env.check_success() else 0), t
    return (1 if env.check_success() else 0), t


def _snapshot_sample(
    policy: RLinfPi05Policy,
    obs: Dict,
    true_lang: str,
    proposed_acts: np.ndarray,
    key: str,
    step_t: int,
    cam: Dict,
    table_z: float,
    uv_tgt: np.ndarray,
    uv_dst: np.ndarray,
    p_tgt: np.ndarray,
    p_dst: np.ndarray,
    prev_gap: float,
    eef_vel: np.ndarray,
    is_carrying: float,
    has_closed: float,
    lag_dt: int,
    grasp_type_rim: float,
    min_d_tgt: float,
) -> Dict:
    _predict_chunk(policy, obs, true_lang, key + "_tap", step_t)
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    v_xy = np.mean(proposed_acts[:5, :2], axis=0)
    vn = float(np.linalg.norm(v_xy))
    if vn > 1e-4:
        p_pi = np.array([eef[0] + 0.10 * v_xy[0] / vn, eef[1] + 0.10 * v_xy[1] / vn, p_tgt[2]], dtype=np.float64)
    else:
        p_pi = np.array([eef[0], eef[1], p_tgt[2]], dtype=np.float64)
    uv_pi = world_to_uv(p_pi, cam)
    toks = policy.extract_tokens(uv_tgt, uv_pi, uv_dst)
    gap = _grip_gap(obs)
    geo = compute_geo_vector(
        eef=eef,
        p_tgt=p_tgt,
        p_dst=p_dst,
        table_z=table_z,
        uv_tgt=uv_tgt,
        uv_pi=uv_pi,
        uv_dst=uv_dst,
        grip_gap=gap,
        grip_gap_delta=gap - prev_gap,
        eef_vel=eef_vel,
        pi_acts_5=proposed_acts,
        is_carrying=is_carrying,
        has_closed=has_closed,
        step_t=step_t,
        lag_dt=lag_dt,
        grasp_type_rim=grasp_type_rim,
        min_d_tgt_so_far=min_d_tgt,
    )
    return {
        "f_tgt": toks["f_tgt"].half().cpu().numpy(),
        "f_pi": toks["f_pi"].half().cpu().numpy(),
        "f_dst": toks["f_dst"].half().cpu().numpy(),
        "f_main": toks["f_main"].half().cpu().numpy(),
        "f_wrist": toks["f_wrist"].half().cpu().numpy(),
        "f_lang": toks["f_lang"].half().cpu().numpy(),
        "f_act": toks["f_act"].half().cpu().numpy(),
        "sem_sim": toks["sem_sim"].float().cpu().numpy(),
        "geo": geo,
    }


def collect_episode(env, init_state, policy: RLinfPi05Policy, row: Dict, distractors: List[Dict], rng: np.random.Generator) -> List[Dict]:
    samples: List[Dict] = []
    ep_id = row["ep_id"]
    true_lang = row["language"]
    scene = row["scene"]
    tid = int(row["task_id"])
    env.seed(int(row["seed"]))
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    snap_t0 = _save_sim_state(env)

    cam = get_camera_params(env.sim)
    eef0_z = float(obs["robot0_eef_pos"][2])
    table_z = get_table_z(env, eef0_z=eef0_z)
    z_clear, z_tgt, z_dst = support_to_heights(
        table_z, row.get("target_support", "table"), row.get("dest_support", "table"), is_floor=(table_z < 0.15)
    )
    uv_tgt = np.asarray(row["target_uv"], dtype=np.float64)
    uv_dst = np.asarray(row["dest_uv"], dtype=np.float64)
    p_tgt = uv_to_world_z(uv_tgt, cam, z_tgt)
    p_dst = uv_to_world_z(uv_dst, cam, z_dst)
    gtype = row.get("grasp_type", "center")
    g_rim = 1.0 if gtype == "rim" else 0.0
    dsup = row.get("dest_support", "table")
    dp_tgt_gt, m_tgt_gt, dp_dst_gt, m_dst_gt = compute_gt_3d_residuals(row, p_tgt, p_dst)

    dist_t = max(distractors, key=lambda d: float(np.linalg.norm(np.asarray(d["target_uv"]) - uv_tgt)), default=None)
    best_sep = float(np.linalg.norm(np.asarray(dist_t["target_uv"]) - uv_tgt)) if dist_t is not None else -1.0
    dist_d = max(distractors, key=lambda d: float(np.linalg.norm(np.asarray(d["dest_uv"]) - uv_dst)), default=None)
    best_dsep = float(np.linalg.norm(np.asarray(dist_d["dest_uv"]) - uv_dst)) if dist_d is not None else -1.0

    def pack(feat: Dict, regime: str, channel: int, y_nat: int, y_int: int, lag_dt: int) -> Dict:
        feat["meta"] = {
            "ep_id": ep_id,
            "task_id": tid,
            "scene": scene,
            "regime": regime,
            "channel": int(channel),
            "y_native": int(y_nat),
            "y_int": int(y_int),
            "delta_y": int(y_int - y_nat),
            "lag_dt": int(lag_dt),
            "dp_tgt": dp_tgt_gt.tolist(),
            "m_tgt": float(m_tgt_gt),
            "dp_dst": dp_dst_gt.tolist(),
            "m_dst": float(m_dst_gt),
        }
        return feat

    t = 0
    prev_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    prev_gap = _grip_gap(obs)
    min_d_tgt = float(np.linalg.norm(prev_eef[:2] - p_tgt[:2]))
    closed_low_z = None
    closed_low_xy = None
    snap_app = None
    snap_pre = None
    snap_post = None
    snap_carry = None
    history_snaps = []
    y_native_true = 0

    while t < 230:
        acts = _predict_chunk(policy, obs, true_lang, ep_id + "_nat", t)
        eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        eef_vel = (eef_now - prev_eef) / 5.0 if t > 0 else np.zeros(3)
        gap_now = _grip_gap(obs)
        min_d_tgt = min(min_d_tgt, float(np.linalg.norm(eef_now[:2] - p_tgt[:2])))
        if t == 20 and snap_app is None:
            snap_app = (t, _save_sim_state(env), prev_gap, eef_vel.copy(), min_d_tgt, acts.copy())
        if t in (15, 25, 35, 45, 55, 65):
            history_snaps.append((t, _save_sim_state(env), prev_gap, eef_vel.copy(), min_d_tgt, acts.copy()))
        if float(np.mean(acts[:5, 6])) > 0.2:
            if closed_low_z is None or eef_now[2] < closed_low_z:
                closed_low_z = float(eef_now[2])
                closed_low_xy = eef_now[:2].copy()
        elif gap_now > 0.072:
            closed_low_z = None
            closed_low_xy = None
        if closed_low_z is not None and (eef_now[2] - closed_low_z) >= 0.030 and gap_now >= 0.002 and snap_post is None:
            goff = (p_tgt[:2] - closed_low_xy) if closed_low_xy is not None else np.zeros(2)
            snap_post = (t, _save_sim_state(env), prev_gap, eef_vel.copy(), min_d_tgt, acts.copy(), goff.copy())
            for hs in reversed(history_snaps):
                if hs[0] <= t - 20:
                    snap_pre = hs
                    break
        if snap_post is not None and snap_carry is None and t >= snap_post[0] + 15:
            snap_carry = (t, _save_sim_state(env), prev_gap, eef_vel.copy(), min_d_tgt, acts.copy())
        prev_eef = eef_now.copy()
        prev_gap = gap_now
        done = False
        for j in range(5):
            if t >= 230:
                break
            obs, _, done, _ = env.step(acts[j])
            t += 1
            if done or env.check_success():
                y_native_true = 1 if env.check_success() else 0
                done = True
                break
        if done:
            break

    if snap_app is not None:
        t0_a, st_a, pgap_a, evel_a, md_a, acts_a = snap_app
        _restore_sim_state(env, st_a)
        obs_a = env.env._get_observations(force_update=True)
        lag = int(rng.integers(5, 21))
        f_pass = _snapshot_sample(
            policy, obs_a, true_lang, acts_a, ep_id + "_p", t0_a, cam, table_z,
            uv_tgt, uv_dst, p_tgt, p_dst, pgap_a, evel_a, 0.0, 0.0, lag, g_rim, md_a,
        )
        samples.append(pack(f_pass, "pass_approach", 0, y_native_true, y_native_true, lag))
        if y_native_true == 1:
            if dist_t is not None and best_sep >= 18.0:
                uv_bad = np.asarray(dist_t["target_uv"], dtype=np.float64)
            else:
                ang = float(rng.uniform(0, 2 * np.pi))
                rad = float(rng.uniform(28.0, 58.0))
                uv_bad = np.clip(uv_tgt + np.array([rad * np.cos(ang), rad * np.sin(ang)]), 12.0, 244.0)
            p_bad = uv_to_world_z(uv_bad, cam, z_tgt)
            _restore_sim_state(env, st_a)
            obs_b = env.env._get_observations(force_update=True)
            f_anti = _snapshot_sample(
                policy, obs_b, true_lang, acts_a, ep_id + "_a1", t0_a, cam, table_z,
                uv_bad, uv_dst, p_bad, p_dst, pgap_a, evel_a, 0.0, 0.0, lag, g_rim, md_a,
            )
            obs_b2, s1, d1 = _execute_target_redirection(env, obs_b, p_bad, max_steps=45)
            y_bad = 1 if env.check_success() else (0 if d1 else _rollout_tail(env, obs_b2, policy, true_lang, ep_id + "_a1t", t0_a + s1, max_steps=190)[0])
            samples.append(pack(f_anti, "target_anti", 1, y_native_true, y_bad, lag))

    if dist_t is not None and best_sep >= 16.0:
        _restore_sim_state(env, snap_t0)
        obs_d = env.env._get_observations(force_update=True)
        dist_lang = dist_t["language"]
        prev_eef_d = np.asarray(obs_d["robot0_eef_pos"], dtype=np.float64)
        prev_gap_d = _grip_gap(obs_d)
        min_dd = float(np.linalg.norm(prev_eef_d[:2] - p_tgt[:2]))
        td = 0
        branch_t = int(rng.choice([20, 25, 30]))
        while td < branch_t:
            acts_d = _predict_chunk(policy, obs_d, dist_lang, ep_id + "_ds", td)
            eef_d = np.asarray(obs_d["robot0_eef_pos"], dtype=np.float64)
            min_dd = min(min_dd, float(np.linalg.norm(eef_d[:2] - p_tgt[:2])))
            prev_eef_d = eef_d.copy()
            prev_gap_d = _grip_gap(obs_d)
            done_d = False
            for j in range(5):
                obs_d, _, done_d, _ = env.step(acts_d[j])
                td += 1
                if done_d:
                    break
            if done_d:
                break
        if td == branch_t and not env.check_success():
            acts_wrong = _predict_chunk(policy, obs_d, dist_lang, ep_id + "_dp", td)
            st_d = _save_sim_state(env)
            eef_d = np.asarray(obs_d["robot0_eef_pos"], dtype=np.float64)
            evel_d = (eef_d - prev_eef_d) / 5.0
            lag = int(rng.integers(5, 25))
            f_pos = _snapshot_sample(
                policy, obs_d, true_lang, acts_wrong, ep_id + "_c1p", td, cam, table_z,
                uv_tgt, uv_dst, p_tgt, p_dst, prev_gap_d, evel_d, 0.0, 0.0, lag, g_rim, min_dd,
            )
            y_nat_d, _ = _rollout_tail(env, obs_d, policy, dist_lang, ep_id + "_c1n", td, max_steps=155)
            _restore_sim_state(env, st_d)
            obs_b = env.env._get_observations(force_update=True)
            obs_b2, s1, d1 = _execute_target_redirection(env, obs_b, p_tgt, max_steps=50)
            y_int_d = 1 if env.check_success() else (0 if d1 else _rollout_tail(env, obs_b2, policy, true_lang, ep_id + "_c1i", td + s1, max_steps=210)[0])
            samples.append(pack(f_pos, "target_pos", 1, y_nat_d, y_int_d, lag))

    if snap_post is not None:
        tg, st_g, _, _, md_g, _, goff_g = snap_post
        _restore_sim_state(env, st_g)
        obs_c = env.env._get_observations(force_update=True)
        prev_eef_c = np.asarray(obs_c["robot0_eef_pos"], dtype=np.float64)
        to_dst = p_dst[:2] - prev_eef_c[:2]
        n_td = float(np.linalg.norm(to_dst))
        drift_xy = (-0.85 * (to_dst / n_td) + 0.52 * np.array([-to_dst[1] / n_td, to_dst[0] / n_td])) if n_td > 1e-3 else np.array([1.0, 0.0])
        use_dist_dest = dist_d is not None and best_dsep >= 22.0
        tc = tg
        for k in range(3):
            if use_dist_dest:
                ac = _predict_chunk(policy, obs_c, dist_d["language"], ep_id + "_c2s", tc)
                ac[:, 6] = 1.0
            else:
                ac = np.zeros((5, 7), dtype=np.float32)
                ac[:, 0] = float(np.clip(drift_xy[0] * 0.45, -0.5, 0.5))
                ac[:, 1] = float(np.clip(drift_xy[1] * 0.45, -0.5, 0.5))
                ac[:, 2] = 0.25 if k == 0 else 0.0
                ac[:, 6] = 1.0
            done_c = False
            for j in range(5):
                obs_c, _, done_c, _ = env.step(ac[j])
                tc += 1
                if done_c:
                    break
            if done_c:
                break
        if not env.check_success() and _grip_gap(obs_c) < 0.072:
            st_c2 = _save_sim_state(env)
            eef_c = np.asarray(obs_c["robot0_eef_pos"], dtype=np.float64)
            evel_c = (eef_c - prev_eef_c) / 15.0
            if use_dist_dest:
                acts_wc = _predict_chunk(policy, obs_c, dist_d["language"], ep_id + "_c2p", tc)
            else:
                acts_wc = np.zeros((5, 7), dtype=np.float32)
                acts_wc[:, 0] = float(np.clip(drift_xy[0] * 0.45, -0.5, 0.5))
                acts_wc[:, 1] = float(np.clip(drift_xy[1] * 0.45, -0.5, 0.5))
                acts_wc[:, 6] = 1.0
            lag = int(rng.integers(30, 95))
            f_c2 = _snapshot_sample(
                policy, obs_c, true_lang, acts_wc, ep_id + "_c2f", tc, cam, table_z,
                uv_tgt, uv_dst, p_tgt, p_dst, _grip_gap(obs_c), evel_c, 1.0, 1.0, lag, g_rim, md_g,
            )
            if use_dist_dest:
                y_nat_c2, _ = _rollout_tail(env, obs_c, policy, dist_d["language"], ep_id + "_c2n", tc, max_steps=175)
            else:
                for _ in range(35):
                    obs_c, _, done_x, _ = env.step(acts_wc[0])
                    if done_x:
                        break
                for _ in range(6):
                    obs_c, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1.0])
                y_nat_c2 = 1 if env.check_success() else 0
            _restore_sim_state(env, st_c2)
            obs_c2 = env.env._get_observations(force_update=True)
            obs_c2, s2, d2 = _execute_destination_redirection(
                env, obs_c2, p_dst, z_clear, grasp_type=gtype, grasp_offset_xy=goff_g, dest_support=dsup
            )
            y_int_c2 = 1 if env.check_success() else (0 if d2 else _rollout_tail(env, obs_c2, policy, true_lang, ep_id + "_c2i", tc + s2, max_steps=min(230, tc + s2 + 30))[0])
            samples.append(pack(f_c2, "dest_pos", 2, y_nat_c2, y_int_c2, lag))

        if snap_carry is not None and y_native_true == 1:
            tca, st_ca, pgap_ca, evel_ca, md_ca, acts_ca = snap_carry
            _restore_sim_state(env, st_ca)
            obs_ca = env.env._get_observations(force_update=True)
            lag = int(rng.integers(30, 95))
            f_pc = _snapshot_sample(
                policy, obs_ca, true_lang, acts_ca, ep_id + "_pc", tca, cam, table_z,
                uv_tgt, uv_dst, p_tgt, p_dst, pgap_ca, evel_ca, 1.0, 1.0, lag, g_rim, md_ca,
            )
            samples.append(pack(f_pc, "pass_carry", 0, y_native_true, y_native_true, lag))
            obs_r, s3, d3 = _execute_grasp_recovery(env, obs_ca, p_tgt, max_steps=35)
            y_r_bad = 1 if env.check_success() else (0 if d3 else _rollout_tail(env, obs_r, policy, true_lang, ep_id + "_r3a", tca + s3, max_steps=190)[0])
            samples.append(pack(dict(f_pc), "recovery_anti", 3, y_native_true, y_r_bad, lag))

            ang = float(rng.uniform(0, 2 * np.pi))
            rad = float(rng.uniform(42.0, 72.0))
            uv_db = np.clip(uv_dst + np.array([rad * np.cos(ang), rad * np.sin(ang)]), 12.0, 244.0)
            p_db = uv_to_world_z(uv_db, cam, z_dst)
            _restore_sim_state(env, st_ca)
            obs_ca2 = env.env._get_observations(force_update=True)
            f_c2a = _snapshot_sample(
                policy, obs_ca2, true_lang, acts_ca, ep_id + "_c2a", tca, cam, table_z,
                uv_tgt, uv_db, p_tgt, p_db, pgap_ca, evel_ca, 1.0, 1.0, lag, g_rim, md_ca,
            )
            _execute_destination_redirection(env, obs_ca2, p_db, z_clear, grasp_type=gtype, grasp_offset_xy=goff_g, dest_support=dsup)
            samples.append(pack(f_c2a, "dest_anti", 2, y_native_true, 1 if env.check_success() else 0, lag))

    if snap_pre is not None:
        tpg, st_pg, _, _, md_pg, _ = snap_pre
        _restore_sim_state(env, st_pg)
        obs_e = env.env._get_observations(force_update=True)
        te = tpg
        eef_pg = np.asarray(obs_e["robot0_eef_pos"], dtype=np.float64)
        to_d = p_dst[:2] - eef_pg[:2]
        nd = max(float(np.linalg.norm(to_d)), 1e-4)
        ux, uy = 0.25 * to_d[0] / nd, 0.25 * to_d[1] / nd
        for k in range(14):
            dx, dy = (0.0, 0.0) if k < 6 else (ux, uy)
            dz = 0.0 if k < 6 else 0.45
            obs_e, _, done_e, _ = env.step([dx, dy, dz, 0.0, 0.0, 0.0, 1.0])
            te += 1
            if done_e:
                break
        if not env.check_success() and _grip_gap(obs_e) < 0.015:
            st_em = _save_sim_state(env)
            acts_em = _predict_chunk(policy, obs_e, true_lang, ep_id + "_emp", te)
            lag = int(rng.integers(20, 70))
            f_r3 = _snapshot_sample(
                policy, obs_e, true_lang, acts_em, ep_id + "_r3p", te, cam, table_z,
                uv_tgt, uv_dst, p_tgt, p_dst, 0.08, np.array([ux * 0.05, uy * 0.05, 0.02]),
                0.0, 1.0, lag, g_rim, md_pg,
            )
            y_nat_e, _ = _rollout_tail(env, obs_e, policy, true_lang, ep_id + "_r3n", te, max_steps=180)
            _restore_sim_state(env, st_em)
            obs_r = env.env._get_observations(force_update=True)
            obs_r2, s3, d3 = _execute_grasp_recovery(env, obs_r, p_tgt, max_steps=55)
            y_int_e = 1 if env.check_success() else (0 if d3 else _rollout_tail(env, obs_r2, policy, true_lang, ep_id + "_r3i", te + s3, max_steps=220)[0])
            samples.append(pack(f_r3, "recovery_pos", 3, y_nat_e, y_int_e, lag))

    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--vla-checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--libero-config-path", type=Path, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--max-eps", type=int, default=0)
    args = ap.parse_args()

    if args.libero_config_path:
        os.environ["LIBERO_CONFIG_PATH"] = str(args.libero_config_path)

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.anchors.open(encoding="utf-8") if line.strip()]
    rows = [r for r in rows if r.get("valid")]
    by_scene_seed: Dict[Tuple[str, int], List[Dict]] = {}
    for r in rows:
        by_scene_seed.setdefault((r["scene"], int(r["seed"])), []).append(r)

    shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard]
    if args.max_eps > 0:
        shard_rows = shard_rows[: args.max_eps]

    policy = RLinfPi05Policy(args.vla_checkpoint, args.tokenizer)
    suite = benchmark.get_benchmark_dict()["libero_90"]()
    by_tid: Dict[int, List[Dict]] = {}
    for r in shard_rows:
        by_tid.setdefault(int(r["task_id"]), []).append(r)

    all_samples: List[Dict] = []
    t0 = time.monotonic()
    for tid, ep_list in sorted(by_tid.items()):
        bddl = suite.get_task_bddl_file_path(tid)
        inits = suite.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, horizon=2000)
        try:
            for row in ep_list:
                rng = np.random.default_rng(10000 + tid * 100 + int(row["seed"]))
                dists = [d for d in by_scene_seed.get((row["scene"], int(row["seed"])), []) if int(d["task_id"]) != tid]
                all_samples.extend(collect_episode(env, inits[int(row["seed"]) % len(inits)], policy, row, dists, rng))
        finally:
            env.close()

    if all_samples:
        tensor_keys = ("f_tgt", "f_pi", "f_dst", "f_main", "f_wrist", "f_lang", "f_act", "sem_sim", "geo")
        pack = {k: torch.from_numpy(np.stack([s[k] for s in all_samples])) for k in tensor_keys}
        pack["meta"] = [s["meta"] for s in all_samples]
        out_path = args.output_dir / f"libero90_counterfactual_shard{args.shard}.pt"
        torch.save(pack, out_path)
        print(f"Saved {len(all_samples)} samples to {out_path} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
