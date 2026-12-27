import hashlib
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

SUITE_BUDGETS = (
    ("libero_spatial", 220),
    ("libero_object", 280),
    ("libero_goal", 300),
    ("libero_10", 520),
)

ALL_MODES = ("swap", "task", "object", "lan", "standard")


def crn_noise(cell_id: str, step_t: int, horizon: int = 10, seed_prefix: str = "S2CTRL_CRN") -> np.ndarray:
    digest = hashlib.sha256(f"{seed_prefix}|{cell_id}|{step_t}".encode("utf-8")).hexdigest()
    seed = int(digest[:16], 16)
    return np.random.Generator(np.random.PCG64(seed)).standard_normal((1, horizon, 32), dtype=np.float32)


def build_manifest(
    seed_start: int,
    seed_end: int,
    modes_filter: Optional[Sequence[str]] = None,
    suites_filter: Optional[Sequence[str]] = None,
) -> List[Dict]:
    modes = tuple(modes_filter) if modes_filter else ALL_MODES
    suites = tuple(suites_filter) if suites_filter else None
    cells = []
    for seed in range(seed_start, seed_end):
        for mode in modes:
            for suite, budget in SUITE_BUDGETS:
                if suites is not None and suite not in suites:
                    continue
                for tid in range(10):
                    cells.append(
                        {
                            "cell_id": f"{suite}__{mode}__t{tid:02d}__s{seed:02d}",
                            "suite": suite,
                            "mode": mode,
                            "task_id": tid,
                            "reset_id": seed,
                            "action_budget": budget,
                        }
                    )
    return cells


def array_observation(raw_obs: Dict) -> Dict[str, np.ndarray]:
    out = {}
    for key, val in raw_obs.items():
        if hasattr(val, "detach"):
            out[key] = val.detach().cpu().numpy()
        else:
            out[key] = np.asarray(val)
    return out


def open_libero_env(cell: Dict, libero_config_path: Optional[str] = None):
    if libero_config_path:
        os.environ["LIBERO_CONFIG_PATH"] = str(libero_config_path)
    os.environ["LIBERO_TYPE"] = "pro"
    if cell["mode"] == "standard":
        os.environ.pop("LIBERO_PERTURBATION", None)
        os.environ.pop("LIBERO_SUFFIX", None)
    else:
        os.environ["LIBERO_PERTURBATION"] = cell["mode"]
        os.environ.pop("LIBERO_SUFFIX", None)
    from omegaconf import OmegaConf
    from rlinf.envs.libero.libero_env import LiberoEnv
    from rlinf.envs.libero.utils import benchmark

    suite = benchmark.get_benchmark(cell["suite"])()
    counts = [len(suite.get_task_init_states(i)) for i in range(suite.n_tasks)]
    rid = sum(counts[: cell["task_id"]]) + cell["reset_id"]
    cap = int(cell["action_budget"]) + 15
    cfg = OmegaConf.create(
        {
            "env_type": "libero",
            "task_suite_name": cell["suite"],
            "auto_reset": False,
            "ignore_terminations": False,
            "max_steps_per_rollout_epoch": cap,
            "max_episode_steps": cap,
            "use_rel_reward": False,
            "use_step_penalty": False,
            "reward_coef": 1.0,
            "reset_gripper_open": True,
            "is_eval": True,
            "seed": cell["reset_id"],
            "group_size": 1,
            "use_fixed_reset_state_ids": True,
            "use_ordered_reset_state_ids": True,
            "specific_reset_id": rid,
            "num_steps_wait": 15,
            "video_cfg": {"save_video": False, "info_on_video": False, "video_base_dir": "outputs/videos"},
            "init_params": {"camera_heights": 256, "camera_widths": 256, "camera_depths": True, "horizon": cap},
        }
    )
    return LiberoEnv(cfg, 1, 0, 1, None)
