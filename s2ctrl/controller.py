from dataclasses import dataclass
import time
from typing import Dict, Optional

import numpy as np
import torch

from .camera import is_eligible_task, world_to_uv
from .grounding import AnchorSpec, AsyncGroundingClient, build_anchor_spec
from .model import CTSA, compute_geo_vector, transform_geo_invariant_np


def cartesian_servo_action(delta_xyz: np.ndarray, grip: float, max_cmd: float = 0.65) -> np.ndarray:
    act = np.zeros(7, dtype=np.float32)
    act[:3] = np.clip(np.asarray(delta_xyz, dtype=np.float32) / 0.05, -max_cmd, max_cmd)
    act[6] = float(grip)
    return act


@dataclass
class S2CtrlConfig:
    ready_step: int = 15
    chunk_exec: int = 5
    use_ctsa: bool = True
    use_target_redirection: bool = True
    use_grasp_recovery: bool = True
    use_destination_redirection: bool = True
    use_rack_guard: bool = True
    tuned_heuristic: bool = False
    live_vlm: bool = False
    vlm_endpoint: str = "http://127.0.0.1:8000/v1/chat/completions"
    vlm_model: str = "Qwen3.8-27B"


class S2CtrlController:
    def __init__(
        self,
        policy,
        ctsa: Optional[CTSA],
        geo_mean: Optional[torch.Tensor],
        geo_std: Optional[torch.Tensor],
        thresholds: Optional[Dict[str, float]],
        cfg: S2CtrlConfig,
    ):
        self.policy = policy
        self.ctsa = ctsa
        self.geo_mean = geo_mean
        self.geo_std = geo_std
        self.thresholds = thresholds or {}
        self.cfg = cfg

    def _evaluate_ctsa(
        self,
        cur_eef: np.ndarray,
        cur_gap: float,
        spec: AnchorSpec,
        proposed_chunk: np.ndarray,
        cam: Dict,
        table_z_eff: float,
        eef_hist: Dict[int, np.ndarray],
        gap_hist: Dict[int, float],
        min_d_tgt: float,
        is_carrying: float,
        has_closed: float,
        step_t: int,
    ):
        v_xy = np.mean(proposed_chunk[:5, :2], axis=0)
        vn = float(np.linalg.norm(v_xy))
        if vn > 1e-4:
            p_pi = np.array(
                [cur_eef[0] + 0.10 * v_xy[0] / vn, cur_eef[1] + 0.10 * v_xy[1] / vn, spec.p_tgt[2]],
                dtype=np.float64,
            )
        else:
            p_pi = np.array([cur_eef[0], cur_eef[1], spec.p_tgt[2]], dtype=np.float64)
        uv_pi = np.array(world_to_uv(p_pi, cam), dtype=np.float64)
        toks = self.policy.extract_tokens(spec.target_uv, uv_pi, spec.dest_uv)
        t5 = max(0, step_t - 5)
        dt5 = max(1, step_t - t5)
        eef_vel = (cur_eef - eef_hist.get(t5, cur_eef)) / float(dt5) if step_t > 0 else np.zeros(3)
        grip_gap_delta = float(cur_gap - gap_hist.get(t5, cur_gap)) if step_t > 0 else 0.0
        anchor_age = max(0, step_t - spec.tau_published)
        geo = compute_geo_vector(
            eef=cur_eef,
            p_tgt=spec.p_tgt,
            p_dst=spec.p_dst,
            table_z=table_z_eff,
            uv_tgt=spec.target_uv,
            uv_pi=uv_pi,
            uv_dst=spec.dest_uv,
            grip_gap=cur_gap,
            grip_gap_delta=grip_gap_delta,
            eef_vel=eef_vel,
            pi_acts_5=proposed_chunk[:5],
            is_carrying=is_carrying,
            has_closed=has_closed,
            step_t=step_t,
            lag_dt=anchor_age,
            grasp_type_rim=1.0 if spec.grasp_type == "rim" else 0.0,
            min_d_tgt_so_far=min_d_tgt,
        )
        ssim_np = toks["sem_sim"].detach().float().cpu().numpy()
        geo_inv = transform_geo_invariant_np(geo, ssim_np)
        device = self.policy.device
        geo_n = (torch.from_numpy(geo_inv).to(device).unsqueeze(0) - self.geo_mean) / self.geo_std
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        tk0 = time.perf_counter()
        with torch.inference_mode():
            out = self.ctsa(
                toks["f_tgt"].unsqueeze(0).to(device),
                toks["f_pi"].unsqueeze(0).to(device),
                toks["f_dst"].unsqueeze(0).to(device),
                toks["f_main"].unsqueeze(0).to(device),
                toks["f_wrist"].unsqueeze(0).to(device),
                toks["f_lang"].unsqueeze(0).to(device),
                toks["f_act"].unsqueeze(0).to(device),
                geo_n,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        kernel_s = time.perf_counter() - tk0
        return (
            out["util"][0].float().cpu().numpy(),
            torch.sigmoid(out["rescue_logit"][0]).float().cpu().numpy(),
            torch.sigmoid(out["harm_logit"][0]).float().cpu().numpy(),
            out["delta_p"][0].float().cpu().numpy(),
            kernel_s,
        )

    def run_episode(
        self,
        env,
        cell: Dict,
        cam_info: Dict,
        obs_fn,
        noise_fn,
        anchor_row: Optional[Dict] = None,
        direct_only: bool = False,
    ) -> Dict:
        cid = cell["cell_id"]
        budget = int(cell["action_budget"])
        cam = cam_info["cam"]
        table_z = float(cam_info["table_z"])
        is_floor = bool(table_z < 0.15)
        table_z_eff = 0.0 if is_floor else table_z
        noise_bank = {step: noise_fn(cid, step, self.policy.noise_horizon) for step in range(0, budget, self.cfg.chunk_exec)}

        t0_wall = time.monotonic()
        raw_obs, _ = env.reset()
        obs = obs_fn(raw_obs)
        task = str(env.task_descriptions[0])
        eef0 = np.array(obs["states"][0][:3], dtype=np.float64)
        gap0 = float(abs(obs["states"][0][6] - obs["states"][0][7])) if len(obs["states"][0]) >= 8 else 0.08
        eligible = (not direct_only) and is_eligible_task(task, cell["suite"])

        spec: Optional[AnchorSpec] = None
        async_client: Optional[AsyncGroundingClient] = None
        anchor_published = False
        anchor_arrival_step: Optional[int] = None

        if eligible:
            if self.cfg.live_vlm:
                img0 = obs["main_images"][0]
                if img0.ndim == 3 and img0.shape[0] == 3 and img0.shape[2] != 3:
                    img0 = np.transpose(img0, (1, 2, 0))
                if img0.dtype != np.uint8:
                    img0 = np.clip(img0 * (255.0 if img0.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
                async_client = AsyncGroundingClient(self.cfg.vlm_endpoint, self.cfg.vlm_model)
                async_client.launch(img0, task)
            else:
                spec = build_anchor_spec(anchor_row, cam, table_z_eff, is_floor, self.cfg.ready_step)
                if spec is not None:
                    anchor_published = True

        tau_u = float(self.thresholds.get("tau_u", 0.0))
        tau_r = float(self.thresholds.get("tau_r", 0.30))
        tau_h = float(self.thresholds.get("tau_h", 0.20))
        tau_u3 = float(self.thresholds.get("tau_u3", 0.40))
        tau_r3 = float(self.thresholds.get("tau_r3", 0.35))
        tau_h3 = float(self.thresholds.get("tau_h3", 0.08))

        eef_hist = {0: eef0.copy()}
        gap_hist = {0: gap0}
        min_d_tgt = 1.0
        ever_closed = False
        closed_streak_low_z = None
        closed_streak_low_xy = None
        lift_onset_step = None
        lift_onset_d_dest = None
        empty_consec = 0
        target_consec = 0
        off_consec = 0
        low_consec = 0
        target_prev_dist = None
        target_used = 0
        dest_used = 0
        recovery_used = 0
        rack_skips = 0
        ctsa_calls = 0
        ctsa_approved = 0
        ctsa_rejected = 0
        ctsa_kernel_s = 0.0
        vlm_wait_s = 0.0
        fast_loop_overhead_s = 0.0
        events_log = []

        active_op = None
        active_phase = None
        active_event_idx = None
        active_steps = 0
        phase_steps = 0
        active_goal_xy = None
        active_goal_z = 0.0
        active_z_safe = table_z_eff + 0.20
        active_grip = -1.0
        active_max_steps = 50
        cooldown_until = 0

        t = 0
        done = False
        trunc = False
        last_grip_cmd = -1.0
        cached_chunk = None
        chunk_idx = self.cfg.chunk_exec
        t_rollout = time.monotonic()

        while not done and not trunc and t < budget:
            t_fl0 = time.perf_counter()
            cur_eef = np.array(obs["states"][0][:3], dtype=np.float64)
            cur_gap = float(abs(obs["states"][0][6] - obs["states"][0][7])) if len(obs["states"][0]) >= 8 else 0.08
            eef_hist[t] = cur_eef.copy()
            gap_hist[t] = cur_gap

            if async_client is not None and not anchor_published:
                t_w0 = time.perf_counter()
                is_rdy = async_client.is_ready()
                vlm_wait_s += time.perf_counter() - t_w0
                if is_rdy:
                    anchor_published = True
                    anchor_arrival_step = t
                    spec = build_anchor_spec(async_client.anchor, cam, table_z_eff, is_floor, t)
                    if spec is not None and lift_onset_step is not None and lift_onset_d_dest is None:
                        lift_onset_d_dest = float(np.linalg.norm(spec.p_dst[:2] - cur_eef[:2]))

            ready = (spec is not None) and (t >= spec.t_ready)
            if ready and active_op is None:
                min_d_tgt = min(min_d_tgt, float(np.linalg.norm(cur_eef[:2] - spec.p_tgt[:2])))

            if active_op is None and (spec is not None or async_client is not None):
                if last_grip_cmd > 0.0:
                    ever_closed = True
                    if closed_streak_low_z is None or cur_eef[2] < closed_streak_low_z:
                        closed_streak_low_z = float(cur_eef[2])
                        closed_streak_low_xy = cur_eef[:2].copy()
                    if (cur_eef[2] - closed_streak_low_z) >= 0.035 and lift_onset_step is None:
                        lift_onset_step = t
                        if spec is not None:
                            lift_onset_d_dest = float(np.linalg.norm(spec.p_dst[:2] - cur_eef[:2]))
                else:
                    closed_streak_low_z = None
                    closed_streak_low_xy = None
                    lift_onset_step = None
                    lift_onset_d_dest = None
                    empty_consec = 0
            fast_loop_overhead_s += time.perf_counter() - t_fl0

            if active_op is not None:
                t_fl1 = time.perf_counter()
                dist_xy = float(np.linalg.norm(active_goal_xy - cur_eef[:2]))
                finished = False
                if active_phase == "reopen":
                    act = cartesian_servo_action(np.array([0.0, 0.0, 0.04]), grip=-1.0, max_cmd=0.45)
                    phase_steps += 1
                    if phase_steps >= 7:
                        active_phase, phase_steps = "transit", 0
                elif active_phase == "transit":
                    goal = np.array([active_goal_xy[0], active_goal_xy[1], active_z_safe], dtype=np.float64)
                    if cur_eef[2] < active_z_safe - 0.08 and dist_xy > 0.05:
                        goal[:2] = cur_eef[:2]
                    act = cartesian_servo_action(goal - cur_eef, grip=active_grip, max_cmd=0.75 if active_grip < 0 else 0.72)
                    phase_steps += 1
                    if (dist_xy < 0.022 and abs(cur_eef[2] - active_z_safe) < 0.045) or phase_steps >= 65:
                        active_phase, phase_steps = "descend", 0
                elif active_phase == "descend":
                    goal = np.array([active_goal_xy[0], active_goal_xy[1], active_goal_z], dtype=np.float64)
                    act = cartesian_servo_action(goal - cur_eef, grip=active_grip, max_cmd=0.55)
                    phase_steps += 1
                    if (dist_xy < 0.018 and abs(cur_eef[2] - active_goal_z) < 0.018) or phase_steps >= 28:
                        if active_op == "destination_redirection":
                            active_phase, phase_steps = "release", 0
                        else:
                            finished = True
                elif active_phase == "release":
                    act = cartesian_servo_action(np.zeros(3), grip=-1.0, max_cmd=0.1)
                    phase_steps += 1
                    if phase_steps >= 6:
                        active_phase, phase_steps = "retreat", 0
                else:
                    goal = np.array([cur_eef[0], cur_eef[1], cur_eef[2] + 0.06], dtype=np.float64)
                    act = cartesian_servo_action(goal - cur_eef, grip=-1.0, max_cmd=0.45)
                    phase_steps += 1
                    if phase_steps >= 6:
                        finished = True

                active_steps += 1
                timed_out = active_steps >= active_max_steps and not finished
                if timed_out:
                    finished = True
                if finished:
                    if active_event_idx is not None and active_event_idx < len(events_log):
                        events_log[active_event_idx]["servo_steps"] = active_steps
                        events_log[active_event_idx]["handoff_t"] = t
                        events_log[active_event_idx]["timed_out"] = bool(timed_out)
                    if active_op == "destination_redirection":
                        closed_streak_low_z = None
                        closed_streak_low_xy = None
                        lift_onset_step = None
                        lift_onset_d_dest = None
                        cooldown_until = t + 20
                    elif active_op == "grasp_recovery":
                        ever_closed = False
                        closed_streak_low_z = None
                        closed_streak_low_xy = None
                        lift_onset_step = None
                        lift_onset_d_dest = None
                        empty_consec = 0
                        cooldown_until = t + 20
                    else:
                        cooldown_until = t + 15
                    active_op = None
                    active_phase = None
                    active_event_idx = None
                    chunk_idx = self.cfg.chunk_exec
                fast_loop_overhead_s += time.perf_counter() - t_fl1

                last_grip_cmd = float(act[6])
                raw_obs, _, done_t, trunc_t, _ = env.step(act[None], auto_reset=False)
                obs = obs_fn(raw_obs)
                done = bool(done_t[0])
                trunc = bool(trunc_t[0])
                t += 1
                continue

            if chunk_idx >= self.cfg.chunk_exec or cached_chunk is None:
                eps = noise_bank.get(t, noise_fn(cid, t, self.policy.noise_horizon))
                cached_chunk = self.policy.predict_chunk(obs, task, noise_np=eps)
                chunk_idx = 0

                if (not direct_only) and t >= cooldown_until and ready:
                    t_arb0 = time.perf_counter()
                    p_tgt_c = spec.p_tgt.copy()
                    p_dst_c = spec.p_dst.copy()
                    z_tgt_c = float(p_tgt_c[2])
                    z_dst_c = float(p_dst_c[2])
                    z_safe = max(z_tgt_c, z_dst_c) + 0.14
                    z_pregrasp = z_tgt_c + 0.045
                    z_predrop = z_dst_c + (0.095 if spec.tall_slender else (0.055 if spec.dest_support == "rack" else 0.045))

                    if self.cfg.use_target_redirection and target_used == 0 and (not ever_closed) and t >= 15:
                        t_prev = max(0, t - 10)
                        if t_prev in eef_hist:
                            p_prev = eef_hist[t_prev]
                            v_xy = cur_eef[:2] - p_prev[:2]
                            to_tgt = p_tgt_c[:2] - p_prev[:2]
                            vn = float(np.linalg.norm(v_xy))
                            tn = float(np.linalg.norm(to_tgt))
                            dist_xy = float(np.linalg.norm(cur_eef[:2] - p_tgt_c[:2]))
                            ang = (
                                float(np.degrees(np.arccos(np.clip(np.dot(v_xy, to_tgt) / max(vn * tn, 1e-8), -1.0, 1.0))))
                                if vn >= 0.020
                                else 0.0
                            )
                            if self.cfg.tuned_heuristic:
                                strictly_away = (target_prev_dist is None) or (dist_xy > target_prev_dist + 0.008)
                                off_heading = vn >= 0.024 and ang > 75.0 and dist_xy > 0.160 and strictly_away and t <= 65
                                low_off_tgt = cur_eef[2] < z_tgt_c + 0.055 and dist_xy > 0.155 and (vn < 0.012 or ang > 60.0)
                                off_consec = (off_consec + 1) if off_heading else 0
                                low_consec = (low_consec + 1) if low_off_tgt else 0
                                target_prev_dist = dist_xy
                                trigger_target = off_consec >= 3 or low_consec >= 2
                            else:
                                strictly_away = (target_prev_dist is None) or (dist_xy > target_prev_dist + 0.005)
                                off_heading = vn >= 0.020 and ang > 58.0 and dist_xy > 0.130 and strictly_away and t <= 65
                                low_off_tgt = cur_eef[2] < z_tgt_c + 0.072 and dist_xy > 0.125 and (vn < 0.016 or ang > 48.0)
                                target_consec = (target_consec + 1) if (off_heading or low_off_tgt) else 0
                                target_prev_dist = dist_xy
                                far_away_diverge = vn >= 0.025 and ang > 80.0 and dist_xy > 0.145 and t <= 65
                                trigger_target = target_consec >= 2 or (far_away_diverge and target_consec >= 1) or (low_off_tgt and cur_eef[2] < z_tgt_c + 0.045)
                            if trigger_target:
                                if (not self.cfg.tuned_heuristic) and self.cfg.use_ctsa and self.ctsa is not None:
                                    u, pr, ph, dp, ks = self._evaluate_ctsa(
                                        cur_eef, cur_gap, spec, cached_chunk, cam, table_z_eff,
                                        eef_hist, gap_hist, min_d_tgt, 0.0, 0.0, t,
                                    )
                                    ctsa_kernel_s += ks
                                    ctsa_calls += 1
                                    approved = bool(u[1] > tau_u and pr[0] > tau_r and ph[0] < tau_h)
                                    dp_xy = np.clip(dp[:2] * 0.5, -0.020, 0.020)
                                else:
                                    u = np.zeros(4)
                                    pr = np.ones(3)
                                    ph = np.zeros(3)
                                    approved = True
                                    dp_xy = np.zeros(2)
                                if approved:
                                    ctsa_approved += 1
                                    target_used += 1
                                    active_op = "target_redirection"
                                    active_phase = "transit"
                                    active_steps = 0
                                    phase_steps = 0
                                    active_goal_xy = p_tgt_c[:2] + dp_xy
                                    active_goal_z = z_pregrasp
                                    active_z_safe = z_safe
                                    active_grip = -1.0
                                    active_max_steps = 50
                                    events_log.append(
                                        {
                                            "op": "target_redirection",
                                            "t": t,
                                            "u": round(float(u[1]), 3),
                                            "r": round(float(pr[0]), 3),
                                            "h": round(float(ph[0]), 3),
                                        }
                                    )
                                    active_event_idx = len(events_log) - 1
                                else:
                                    ctsa_rejected += 1
                                    target_consec = 0

                    if (not self.cfg.tuned_heuristic) and self.cfg.use_grasp_recovery and active_op is None and recovery_used < 2 and lift_onset_step is not None and last_grip_cmd > 0.0:
                        empty_consec = (empty_consec + 1) if cur_gap <= 0.0026 else 0
                        if empty_consec >= 2:
                            if self.cfg.use_ctsa and self.ctsa is not None:
                                u, pr, ph, _, ks = self._evaluate_ctsa(
                                    cur_eef, cur_gap, spec, cached_chunk, cam, table_z_eff,
                                    eef_hist, gap_hist, min_d_tgt, 0.0, 1.0, t,
                                )
                                ctsa_kernel_s += ks
                                ctsa_calls += 1
                                approved_rec = bool(float(u[3]) > tau_u3 and float(pr[2]) > tau_r3 and float(ph[2]) < tau_h3)
                            else:
                                u = np.zeros(4)
                                ph = np.zeros(3)
                                approved_rec = True
                            if approved_rec:
                                recovery_used += 1
                                empty_consec = 0
                                active_op = "grasp_recovery"
                                active_phase = "reopen"
                                active_steps = 0
                                phase_steps = 0
                                active_goal_xy = p_tgt_c[:2].copy()
                                active_goal_z = z_pregrasp
                                active_z_safe = z_safe
                                active_grip = -1.0
                                active_max_steps = 45
                                events_log.append(
                                    {
                                        "op": "grasp_recovery",
                                        "t": t,
                                        "u": round(float(u[3]), 3),
                                        "h": round(float(ph[2]), 3),
                                    }
                                )
                                active_event_idx = len(events_log) - 1

                    if self.cfg.use_destination_redirection and active_op is None and dest_used == 0 and lift_onset_step is not None and last_grip_cmd > 0.0 and cur_gap > 0.0026:
                        if self.cfg.use_rack_guard and spec.tall_slender and spec.dest_support == "rack":
                            rack_skips += 1
                        else:
                            d_dest = float(np.linalg.norm(p_dst_c[:2] - cur_eef[:2]))
                            cand_prevs = [k for k in eef_hist if k <= t - 10 and k >= lift_onset_step - 5]
                            if d_dest > 0.110 and cand_prevs:
                                kp = max(cand_prevs)
                                p_prev = eef_hist[kp]
                                v_xy = cur_eef[:2] - p_prev[:2]
                                to_dst = p_dst_c[:2] - p_prev[:2]
                                vn = float(np.linalg.norm(v_xy))
                                dn = float(np.linalg.norm(to_dst))
                                ang = (
                                    float(np.degrees(np.arccos(np.clip(np.dot(v_xy, to_dst) / max(vn * dn, 1e-8), -1.0, 1.0))))
                                    if vn >= 0.025
                                    else 0.0
                                )
                                carried_steps = t - lift_onset_step
                                net_prog = (lift_onset_d_dest - d_dest) if lift_onset_d_dest is not None else 0.0
                                if (vn >= 0.025 and ang > 65.0) or (d_dest > 0.160 and carried_steps >= 45 and net_prog < 0.040):
                                    dest_used += 1
                                    grasp_off = np.zeros(2, dtype=np.float64)
                                    if spec.grasp_type == "rim" and closed_streak_low_xy is not None:
                                        raw_off = p_tgt_c[:2] - closed_streak_low_xy
                                        nrm = float(np.linalg.norm(raw_off))
                                        if nrm < 0.095:
                                            grasp_off = raw_off * (min(nrm, 0.048) / max(nrm, 1e-8))
                                    active_op = "destination_redirection"
                                    active_phase = "transit"
                                    active_steps = 0
                                    phase_steps = 0
                                    active_goal_xy = p_dst_c[:2].copy() - grasp_off
                                    active_goal_z = z_predrop
                                    active_z_safe = z_safe
                                    active_grip = 1.0
                                    active_max_steps = 110
                                    events_log.append(
                                        {
                                            "op": "destination_redirection",
                                            "t": t,
                                            "ang": round(ang, 1),
                                            "d_dest_mm": round(d_dest * 1000.0, 1),
                                        }
                                    )
                                    active_event_idx = len(events_log) - 1

                    fast_loop_overhead_s += time.perf_counter() - t_arb0
                    if active_op is not None:
                        continue

            act = cached_chunk[chunk_idx]
            chunk_idx += 1
            last_grip_cmd = float(act[6])
            raw_obs, _, done_t, trunc_t, _ = env.step(act[None], auto_reset=False)
            obs = obs_fn(raw_obs)
            done = bool(done_t[0])
            trunc = bool(trunc_t[0])
            t += 1

        if async_client is not None:
            async_client.wait_telemetry(timeout=1.0)

        rec = {
            "cell_id": cid,
            "suite": cell["suite"],
            "mode": cell["mode"],
            "task_id": int(cell["task_id"]),
            "reset_id": int(cell["reset_id"]),
            "task": task,
            "budget": budget,
            "success": bool(done),
            "steps": int(t),
            "target_redirection": target_used,
            "destination_redirection": dest_used,
            "grasp_recovery": recovery_used,
            "intervened": bool(target_used + dest_used + recovery_used > 0),
            "rack_skips": rack_skips,
            "events": events_log,
            "ctsa_calls": ctsa_calls,
            "ctsa_approved": ctsa_approved,
            "ctsa_rejected": ctsa_rejected,
            "ctsa_kernel_ms_per_call": round(ctsa_kernel_s * 1000.0 / max(ctsa_calls, 1), 3),
            "fast_loop_overhead_ms_per_step": round(fast_loop_overhead_s * 1000.0 / max(t, 1), 4),
            "vlm_wait_ms": round(vlm_wait_s * 1000.0, 4),
            "vlm_stall_s": round(vlm_wait_s, 6),
            "rollout_wall_s": round(time.monotonic() - t_rollout, 3),
            "total_wall_s": round(time.monotonic() - t0_wall, 3),
        }
        if async_client is not None:
            rec["live_vlm_arrived"] = bool(anchor_published)
            rec["live_vlm_arrival_step"] = anchor_arrival_step
            rec["live_vlm_wall_s"] = round(float(async_client.vlm_wall_s), 3)
            rec["live_vlm_prompt_tokens"] = int(async_client.prompt_tokens)
            rec["live_vlm_completion_tokens"] = int(async_client.completion_tokens)
            rec["live_vlm_error"] = async_client.error
        return rec
