import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image
import sentencepiece
import torch
import torch.nn.functional as F


def resize_with_pad(images: np.ndarray, height: int, width: int, method=Image.BILINEAR) -> np.ndarray:
    if images.shape[-3:-1] == (height, width):
        return images
    original_shape = images.shape
    flat = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([_resize_with_pad_pil(Image.fromarray(im), height, width, method=method) for im in flat])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)
    canvas = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    canvas.paste(resized_image, (pad_width, pad_height))
    return canvas


class PaligemmaTokenizer:
    def __init__(self, model_path: Union[str, Path], max_length: int = 200):
        self.processor = sentencepiece.SentencePieceProcessor(model_file=str(model_path))
        self.max_length = max_length

    def encode(self, instruction: str) -> Tuple[str, np.ndarray, np.ndarray]:
        text = instruction.strip().replace("_", " ").replace("\n", " ")
        tokens = self.processor.encode(text, add_bos=True) + self.processor.encode("\n")
        length = min(len(tokens), self.max_length)
        ids = np.zeros(self.max_length, dtype=np.int64)
        ids[:length] = tokens[:length]
        return text + "\n", ids, np.arange(self.max_length) < length


class LiberoTransforms:
    def __init__(self, norm_path: Path, tokenizer: PaligemmaTokenizer):
        with norm_path.open(encoding="utf-8") as stream:
            self.stats = json.load(stream)["norm_stats"]
        self.tokenizer = tokenizer

    def inputs(self, wire: Dict) -> Tuple[Dict, list]:
        state = wire["states"]
        q01 = np.asarray(self.stats["state"]["q01"])[..., : state.shape[-1]]
        q99 = np.asarray(self.stats["state"]["q99"])[..., : state.shape[-1]]
        state = ((state - q01) / (q99 - q01 + 1e-6) * 2 - 1).astype(np.float32)
        base = resize_with_pad(wire["main_images"], 224, 224)
        wrist = resize_with_pad(wire["wrist_images"], 224, 224)
        images = {
            "base_0_rgb": base,
            "left_wrist_0_rgb": wrist,
            "right_wrist_0_rgb": np.zeros_like(base),
        }
        prompts = [self.tokenizer.encode(text) for text in wire["task_descriptions"]]
        batch = state.shape[0]
        return (
            {
                "image": images,
                "image_mask": {key: np.full(batch, key != "right_wrist_0_rgb") for key in images},
                "state": np.pad(state, ((0, 0), (0, 32 - state.shape[-1]))),
                "tokenized_prompt": np.stack([item[1] for item in prompts]),
                "tokenized_prompt_mask": np.stack([item[2] for item in prompts]),
            },
            [item[0] for item in prompts],
        )

    def actions(self, output: np.ndarray) -> np.ndarray:
        q01 = np.asarray(self.stats["actions"]["q01"])[..., :7]
        q99 = np.asarray(self.stats["actions"]["q99"])[..., :7]
        actions = (output[:, :5, :7] + 1) / 2 * (q99 - q01 + 1e-6) + q01
        return actions.astype(np.float32)


def _sample_paligemma_tokens(
    prefix_out: torch.Tensor,
    prefix_mask: torch.Tensor,
    suffix_act: torch.Tensor,
    uv_tgt: np.ndarray,
    uv_pi: np.ndarray,
    uv_dst: np.ndarray,
    height: int = 256,
    width: int = 256,
) -> Dict[str, torch.Tensor]:
    p = prefix_out.float()
    m = prefix_mask
    main_grid = p[0:256].view(16, 16, 2048).permute(2, 0, 1).unsqueeze(0)
    coords = []
    for uv in (uv_tgt, uv_pi, uv_dst):
        gx = (float(uv[0]) / max(width - 1, 1)) * 2.0 - 1.0
        gy = (float(uv[1]) / max(height - 1, 1)) * 2.0 - 1.0
        coords.append([gx, gy])
    grid = torch.tensor(coords, device=p.device, dtype=torch.float32).view(1, 1, 3, 2)
    sampled = F.grid_sample(main_grid, grid, mode="bilinear", align_corners=True)
    f_tgt = sampled[0, :, 0, 0]
    f_pi = sampled[0, :, 0, 1]
    f_dst = sampled[0, :, 0, 2]
    f_main = p[0:256].mean(dim=0)
    f_wrist = p[256:512].mean(dim=0)
    n_pref = p.shape[0]
    l_start = min(768, n_pref - 1)
    l_end = min(968, n_pref)
    lmask = m[l_start:l_end].float()
    f_lang = (p[l_start:l_end] * lmask[:, None]).sum(dim=0) / lmask.sum().clamp(min=1.0)
    f_act = suffix_act[:5].float().mean(dim=0)

    def csim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).squeeze(0)

    sem_sim = torch.stack(
        [
            csim(f_tgt, f_lang),
            csim(f_pi, f_lang),
            csim(f_tgt, f_pi),
            csim(f_dst, f_lang),
            csim(f_wrist, f_lang),
            csim(f_wrist, f_tgt),
        ]
    )
    return {
        "f_tgt": f_tgt,
        "f_pi": f_pi,
        "f_dst": f_dst,
        "f_main": f_main,
        "f_wrist": f_wrist,
        "f_lang": f_lang,
        "f_act": f_act,
        "sem_sim": sem_sim,
    }


class RLinfPi05Policy:
    def __init__(self, checkpoint: Union[str, Path], tokenizer_path: Union[str, Path]):
        from rlinf.models.embodiment.openpi.checkpoint import load_base_safetensors
        from rlinf.models.embodiment.openpi.modules.model import Observation
        from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
        from rlinf.models.embodiment.openpi.pi0 import Pi0
        from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

        self._observation_cls = Observation
        ckpt_dir = Path(checkpoint)
        config = Pi0Config(
            pi05=True,
            action_horizon=10,
            action_dim=32,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
            max_token_len=200,
            dtype="bfloat16",
            pcd=False,
        )
        set_torch_compile(True)
        self.model = Pi0(
            config,
            num_steps=5,
            action_env_dim=7,
            action_chunk=5,
            config_name="pi05_libero",
        )
        load_base_safetensors(self.model, ckpt_dir / "model.safetensors")
        self.model.to_bfloat16_for_selected_params("bfloat16")
        self.model.cuda().eval().requires_grad_(False)
        self.device = self.model.device
        self.noise_horizon = 10
        norm_path = ckpt_dir / "physical-intelligence/libero/norm_stats.json"
        self.transforms = LiberoTransforms(norm_path, PaligemmaTokenizer(tokenizer_path))
        self.last_prefix_out: Optional[torch.Tensor] = None
        self.last_prefix_mask: Optional[torch.Tensor] = None
        self.last_suffix_act: Optional[torch.Tensor] = None
        self._install_hooks()

    def _install_hooks(self) -> None:
        orig_pre = self.model.build_prefix_cache
        orig_suf = self.model.run_suffix

        def wrapped_pre(obs):
            prefix_out, prefix_mask, kv = orig_pre(obs)
            self.last_prefix_out = prefix_out[0].detach()
            self.last_prefix_mask = prefix_mask[0].detach()
            return prefix_out, prefix_mask, kv

        def wrapped_suf(*args, **kwargs):
            out = orig_suf(*args, **kwargs)
            self.last_suffix_act = out[0].detach()
            return out

        self.model.build_prefix_cache = wrapped_pre
        self.model.run_suffix = wrapped_suf

    @torch.inference_mode()
    def predict_chunk(self, obs: Dict, task: str, noise_np: Optional[np.ndarray] = None) -> np.ndarray:
        wire = dict(obs, task_descriptions=[task])
        data, _ = self.transforms.inputs(wire)
        raw = self._observation_cls.from_dict(data)
        move = lambda arr: torch.as_tensor(arr, device=self.device)
        model_obs = self._observation_cls(
            images={k: move(v) for k, v in raw.images.items()},
            image_masks={k: move(v) for k, v in raw.image_masks.items()},
            state=move(raw.state),
            tokenized_prompt=move(raw.tokenized_prompt),
            tokenized_prompt_mask=move(raw.tokenized_prompt_mask),
        )
        noise = torch.from_numpy(noise_np).to(self.device) if noise_np is not None else None
        output = self.model.sample_actions(model_obs, num_steps=5, noise=noise)
        actions = self.transforms.actions(output.cpu().numpy())
        return actions[0]

    @torch.inference_mode()
    def extract_tokens(
        self,
        uv_tgt: np.ndarray,
        uv_pi: np.ndarray,
        uv_dst: np.ndarray,
        height: int = 256,
        width: int = 256,
    ) -> Dict[str, torch.Tensor]:
        return _sample_paligemma_tokens(
            self.last_prefix_out,
            self.last_prefix_mask,
            self.last_suffix_act,
            uv_tgt,
            uv_pi,
            uv_dst,
            height=height,
            width=width,
        )


class LeRobotPi05Policy:
    def __init__(
        self,
        model_path: Union[str, Path],
        tokenizer_name: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PI05Config.from_pretrained(str(model_path))
        cfg.compile_model = False
        self.policy = PI05Policy.from_pretrained(str(model_path), config=cfg)
        self.policy.to(self.device).eval()
        for param in self.policy.parameters():
            param.requires_grad_(False)
        overrides = {"device_processor": {"device": str(self.device)}}
        if tokenizer_name:
            overrides["tokenizer_processor"] = {"tokenizer_name": str(tokenizer_name)}
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(model_path),
            preprocessor_overrides=overrides,
        )
        self.noise_horizon = 50
        self.last_prefix_out: Optional[torch.Tensor] = None
        self.last_prefix_mask: Optional[torch.Tensor] = None
        self.last_suffix_act: Optional[torch.Tensor] = None
        self._install_hooks()

    def _install_hooks(self) -> None:
        mdl = self.policy.model
        orig_ep = mdl.embed_prefix
        orig_fwd = mdl.paligemma_with_expert.forward

        def wrapped_ep(*args, **kwargs):
            pe, pm, am = orig_ep(*args, **kwargs)
            self.last_prefix_mask = pm[0].detach()
            return pe, pm, am

        def wrapped_fwd(*args, **kwargs):
            outs, kv = orig_fwd(*args, **kwargs)
            if outs[0] is not None:
                self.last_prefix_out = outs[0][0].detach()
            if outs[1] is not None:
                self.last_suffix_act = outs[1][0].detach()
            return outs, kv

        mdl.embed_prefix = wrapped_ep
        mdl.paligemma_with_expert.forward = wrapped_fwd

    @torch.inference_mode()
    def predict_chunk(self, obs: Dict, task: str, noise_np: Optional[np.ndarray] = None) -> np.ndarray:
        img_main = torch.from_numpy(obs["main_images"][0]).permute(2, 0, 1).float().div(255.0)
        img_wrist = torch.from_numpy(obs["wrist_images"][0]).permute(2, 0, 1).float().div(255.0)
        state = torch.from_numpy(np.asarray(obs["states"][0], dtype=np.float32))
        batch = self.preprocess(
            {
                "observation.images.image": img_main,
                "observation.images.image2": img_wrist,
                "observation.state": state,
                "task": task,
            }
        )
        noise = torch.from_numpy(noise_np).to(self.device) if noise_np is not None else None
        act_chunk = self.policy.predict_action_chunk(batch, noise=noise)
        unnorm = self.postprocess(act_chunk[0])
        if isinstance(unnorm, torch.Tensor):
            return unnorm.detach().cpu().numpy().astype(np.float32)
        return np.asarray(unnorm, dtype=np.float32)

    @torch.inference_mode()
    def extract_tokens(
        self,
        uv_tgt: np.ndarray,
        uv_pi: np.ndarray,
        uv_dst: np.ndarray,
        height: int = 256,
        width: int = 256,
    ) -> Dict[str, torch.Tensor]:
        return _sample_paligemma_tokens(
            self.last_prefix_out,
            self.last_prefix_mask,
            self.last_suffix_act,
            uv_tgt,
            uv_pi,
            uv_dst,
            height=height,
            width=width,
        )
