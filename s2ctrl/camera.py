from typing import Dict, Optional, Tuple

import numpy as np


def get_camera_params(sim, cam_name: str = "agentview", height: int = 256, width: int = 256) -> Dict:
    cid = sim.model.camera_name2id(cam_name)
    pos = np.array(sim.data.cam_xpos[cid], dtype=np.float64)
    rot = np.array(sim.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    fovy = float(sim.model.cam_fovy[cid])
    focal = 0.5 * height / np.tan(np.deg2rad(fovy) * 0.5)
    return {"pos": pos, "R": rot, "f": focal, "H": height, "W": width}


def uv_to_world_z(uv, cam: Dict, z_plane: float) -> np.ndarray:
    pos = np.asarray(cam["pos"], dtype=np.float64)
    rot = np.asarray(cam["R"], dtype=np.float64)
    focal = float(cam["f"])
    height = int(cam.get("H", 256))
    width = int(cam.get("W", 256))
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    u, v = float(uv[0]), float(uv[1])
    d_cam = np.array([-(u - cx) / focal, -(v - cy) / focal, -1.0], dtype=np.float64)
    d_world = rot @ d_cam
    scale = (float(z_plane) - pos[2]) / d_world[2]
    return pos + scale * d_world


def world_to_uv(xyz: np.ndarray, cam: Dict) -> np.ndarray:
    pos = np.asarray(cam["pos"], dtype=np.float64)
    rot = np.asarray(cam["R"], dtype=np.float64)
    focal = float(cam["f"])
    height = int(cam.get("H", 256))
    width = int(cam.get("W", 256))
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    rel = rot.T @ (np.asarray(xyz, dtype=np.float64) - pos)
    depth = max(float(-rel[2]), 1e-6)
    u = cx - focal * (float(rel[0]) / depth)
    v = cy - focal * (float(rel[1]) / depth)
    return np.array([np.clip(u, 0.0, width - 1.0), np.clip(v, 0.0, height - 1.0)], dtype=np.float64)


def get_table_z(env, eef0_z: Optional[float] = None) -> float:
    if eef0_z is not None:
        return max(0.0, float(eef0_z) - 0.275)
    raw_env = getattr(env, "env", env)
    if hasattr(raw_env, "table_offset"):
        try:
            return float(raw_env.table_offset[2])
        except Exception:
            pass
    return 0.0


def support_to_heights(
    table_z: float,
    target_support: str,
    dest_support: str,
    is_floor: bool = False,
) -> Tuple[float, float, float]:
    if is_floor or table_z < 0.15:
        z_tgt = 0.060 if target_support == "tall_object" else 0.042
        z_dst = 0.070 if dest_support == "basket" else 0.045
        z_clear = max(z_tgt, z_dst) + 0.17
        return z_clear, z_tgt, z_dst
    tgt_offsets = {
        "table": 0.032,
        "elevated_pad": 0.088,
        "tall_object": 0.095,
        "cabinet_top": 0.290,
    }
    dst_offsets = {
        "table": 0.025,
        "elevated_stove": 0.055,
        "drawer_top": 0.250,
        "cabinet_top": 0.250,
        "rack": 0.230,
        "basket": 0.075,
    }
    z_tgt = table_z + tgt_offsets.get(target_support, 0.032)
    z_dst = table_z + dst_offsets.get(dest_support, 0.025)
    z_clear = max(z_tgt, z_dst) + 0.15
    return z_clear, z_tgt, z_dst


def is_tall_slender_bbox(bbox_1000) -> bool:
    if not bbox_1000 or len(bbox_1000) != 4:
        return False
    width = max(float(bbox_1000[2]) - float(bbox_1000[0]), 1.0)
    height = max(float(bbox_1000[3]) - float(bbox_1000[1]), 1.0)
    return bool((height / width) >= 2.3 and height >= 130.0)


def is_eligible_task(task: str, suite: str = "") -> bool:
    if suite == "libero_10":
        return False
    text = task.lower()
    if "on top of" not in text:
        drawer_terms = (
            "in the bottom drawer",
            "in the top drawer",
            "inside the drawer",
            "inside bottom drawer",
            "inside the bottom",
            "in the top layer",
        )
        if any(term in text for term in drawer_terms):
            return False
    excluded_terms = (
        "microwave",
        "close the",
        "close it",
        "open the",
        "slide open",
        "push ",
        "move the plate to the stove",
        "switch on the stove",
        "turn on the stove",
        "switch stove on",
    )
    return not any(term in text for term in excluded_terms)
