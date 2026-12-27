import base64
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from PIL import Image

from .camera import is_tall_slender_bbox, support_to_heights, uv_to_world_z

GROUNDING_SYSTEM_PROMPT = (
    "You are a robotic visual grounding module. Locate the exact object to pick up (target) and the exact place location (dest) in this tabletop image.\n"
    "Return ONLY valid JSON with exact schema:\n"
    '{"target": {"bbox_2d": [x1,y1,x2,y2], "grasp_type": "rim"|"center", "support": "table"|"elevated_pad"|"tall_object"|"cabinet_top"}, '
    '"dest": {"bbox_2d": [x1,y1,x2,y2], "support": "table"|"elevated_stove"|"drawer_top"|"rack"|"basket"}}\n'
    "Rules:\n"
    "- bbox_2d uses 0-1000 coordinates.\n"
    '- target.grasp_type: "rim" for ANY wide open bowl/basket grasped by the rim (e.g. black bowl, bowl); "center" for bottles, cartons, boxes, sauces, cheese, pudding, plates, pans, pots, mugs.\n'
    '- target.support: "cabinet_top" if sitting on top of the tall dark wooden cabinet/drawer; "elevated_pad" if sitting on top of a cookie box, ramekin, or stove; "tall_object" if a tall upright wine bottle/carton; else "table".\n'
    '- dest.support: "elevated_stove" if the plate sits on top of a square grey/black/white flat stove pad rather than directly on the beige wooden table; "drawer_top" if top surface of the dark wooden cabinet/drawer (box ONLY the flat top face); "rack" if wooden wine rack (box ONLY the top shelf surface); "basket" if woven basket; else "table".'
)


@dataclass
class AnchorSpec:
    tau_published: int
    t_ready: int
    target_uv: np.ndarray
    dest_uv: np.ndarray
    p_tgt: np.ndarray
    p_dst: np.ndarray
    z_clear: float
    grasp_type: str
    target_support: str
    dest_support: str
    tall_slender: bool
    vlm_ms: float = 0.0


def build_anchor_spec(
    anchor_row: Optional[Dict],
    cam: Dict,
    table_z_eff: float,
    is_floor: bool,
    t_ready: int,
) -> Optional[AnchorSpec]:
    if not anchor_row or not anchor_row.get("valid", False):
        return None
    tsup = str(anchor_row.get("target_support", "table"))
    dsup = str(anchor_row.get("dest_support", "table"))
    gtype = str(anchor_row.get("grasp_type", "center"))
    z_clear, z_tgt, z_dst = support_to_heights(table_z_eff, tsup, dsup, is_floor=is_floor)
    t_uv = np.asarray(anchor_row["target_uv"], dtype=np.float64)
    d_uv = np.asarray(anchor_row["dest_uv"], dtype=np.float64)
    if "p_tgt_gt" in anchor_row and "p_dst_gt" in anchor_row:
        p_tgt = np.asarray(anchor_row["p_tgt_gt"], dtype=np.float64)
        p_dst = np.asarray(anchor_row["p_dst_gt"], dtype=np.float64)
    else:
        p_tgt = np.asarray(uv_to_world_z(t_uv, cam, z_tgt), dtype=np.float64)
        p_dst = np.asarray(uv_to_world_z(d_uv, cam, z_dst), dtype=np.float64)
    tall_slender = bool(tsup == "tall_object" or is_tall_slender_bbox(anchor_row.get("target_bbox_1000")))
    return AnchorSpec(
        tau_published=0,
        t_ready=int(t_ready),
        target_uv=t_uv,
        dest_uv=d_uv,
        p_tgt=p_tgt,
        p_dst=p_dst,
        z_clear=z_clear,
        grasp_type=gtype,
        target_support=tsup,
        dest_support=dsup,
        tall_slender=tall_slender,
        vlm_ms=float(anchor_row.get("vlm_ms", 0.0)),
    )


def _encode_jpeg_base64(img_rgb_u8: np.ndarray, size: int = 512, quality: int = 92) -> str:
    buf = io.BytesIO()
    im = Image.fromarray(img_rgb_u8)
    if im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def query_vlm_grounding(
    img_rgb_u8: np.ndarray,
    task: str,
    endpoint: str,
    model_name: str,
    timeout: float = 120.0,
) -> Dict:
    t0 = time.perf_counter()
    b64 = _encode_jpeg_base64(img_rgb_u8)
    body = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 150,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": f"Task: {task}"},
                ],
            },
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt_s = time.perf_counter() - t0
    usage = raw.get("usage") or {}
    txt = raw["choices"][0]["message"]["content"]
    match = re.search(r"\{.*\}", txt, re.S)
    parsed = json.loads(match.group(0))
    tb = parsed["target"]["bbox_2d"]
    db = parsed["dest"]["bbox_2d"]
    return {
        "valid": True,
        "target_uv": [(tb[0] + tb[2]) / 2000.0 * 256.0, (tb[1] + tb[3]) / 2000.0 * 256.0],
        "dest_uv": [(db[0] + db[2]) / 2000.0 * 256.0, (db[1] + db[3]) / 2000.0 * 256.0],
        "target_bbox_1000": tb,
        "dest_bbox_1000": db,
        "grasp_type": parsed["target"].get("grasp_type", "center"),
        "target_support": parsed["target"].get("support", "table"),
        "dest_support": parsed["dest"].get("support", "table"),
        "vlm_ms": round(dt_s * 1000.0, 1),
        "vlm_wall_s": dt_s,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }


class AsyncGroundingClient:
    def __init__(self, endpoint: str, model_name: str, timeout: float = 120.0):
        self.endpoint = endpoint
        self.model_name = model_name
        self.timeout = timeout
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.anchor: Optional[Dict] = None
        self.vlm_wall_s: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.error: Optional[str] = None

    def launch(self, img_rgb_u8: np.ndarray, task: str) -> None:
        self._done.clear()
        self.anchor = None
        self.error = None
        self._thread = threading.Thread(
            target=self._worker,
            args=(img_rgb_u8.copy(), task),
            daemon=True,
        )
        self._thread.start()

    def _worker(self, img_rgb_u8: np.ndarray, task: str) -> None:
        t0 = time.perf_counter()
        try:
            res = query_vlm_grounding(
                img_rgb_u8=img_rgb_u8,
                task=task,
                endpoint=self.endpoint,
                model_name=self.model_name,
                timeout=self.timeout,
            )
            self.anchor = res
            self.vlm_wall_s = float(res["vlm_wall_s"])
            self.prompt_tokens = int(res["prompt_tokens"])
            self.completion_tokens = int(res["completion_tokens"])
        except Exception as exc:
            self.anchor = {"valid": False}
            self.vlm_wall_s = time.perf_counter() - t0
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._done.set()

    def is_ready(self) -> bool:
        return self._done.is_set()

    def wait_telemetry(self, timeout: float = 1.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
