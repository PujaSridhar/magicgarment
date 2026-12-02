"""Everything that touches Hunyuan3D-2.1's shape model (hy3dshape) lives here.

The Hunyuan3D repo is cloned by slurm/setup.sh at a pinned commit into third_party/Hunyuan3D-2.1 and is used
as a library; none of its files are edited. Three small things are worked around from outside:
  * its point-cloud encoder imports torch_cluster for farthest-point sampling, which has no wheels for new
    torch/CUDA; fps_torch() below does the same job in plain torch and is patched in when torch_cluster is missing;
  * its image encoder only does the 10% "drop the image" trick (needed for classifier-free guidance) when
    disable_drop is False, which its own trainer never sets; train.py drops images itself;
  * the released image-encoder weights use the old Hugging Face DINOv2 names (attention.attention.query, ...),
    and newer transformers renamed those layers (attention.q_proj, ...); _dinov2_names() renames the keys on load;
  * weights come from $HY3DGEN_MODELS/tencent/Hunyuan3D-2.1/<subfolder>/ (downloaded once by scripts/rutgers.py
    download) and facebook/dinov2-large from the Hugging Face cache, so jobs run offline.
"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

import torch

from .common import ROOT, log

HF_REPO = "tencent/Hunyuan3D-2.1"
DIT_SUBFOLDER = "hunyuan3d-dit-v2-1"
VAE_SUBFOLDER = "hunyuan3d-vae-v2-1"

# LoRA targets, as regexes over module names inside the DiT (peft matches the full name)
LORA_TARGETS = {
    "attn": r"blocks\.\d+\.(attn1|attn2)\.(to_q|to_k|to_v|out_proj)",
    "attn+mlp": r"blocks\.\d+\.((attn1|attn2)\.(to_q|to_k|to_v|out_proj)|mlp\.(fc1|fc2))",
    "cross": r"blocks\.\d+\.attn2\.(to_q|to_k|to_v|out_proj)",
}


def setup_path() -> Path:
    repo = Path(os.environ.get("MG_HY3D_REPO", ROOT / "third_party" / "Hunyuan3D-2.1"))
    pkg = repo / "hy3dshape"
    if not (pkg / "hy3dshape" / "__init__.py").exists():
        raise SystemExit(f"Hunyuan3D-2.1 not found at {repo}. Run slurm/setup.sh first (or set MG_HY3D_REPO).")
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
    os.environ.setdefault("HY3DGEN_MODELS", str(ROOT / "models"))
    _patch_fps()
    return repo


def fps_torch(src, batch=None, ratio=0.5, random_start=True, batch_size=None, ptr=None):
    """Farthest point sampling with torch_cluster.fps's interface for what Hunyuan uses: `batch` assigns each
    row of src to a cloud, clouds are contiguous and the same size. Returns indices into src."""
    src = src.float()
    n_total = src.shape[0]
    if batch is None:
        n_clouds = 1
    else:
        n_clouds = int(batch.max().item()) + 1
    n = n_total // n_clouds
    if n * n_clouds != n_total:
        raise ValueError("fps_torch needs equal-size clouds")
    r = float(ratio) if not torch.is_tensor(ratio) else float(ratio.flatten()[0])
    k = max(1, int(math.ceil(n * r - 1e-6)))
    pts = src.view(n_clouds, n, -1)[:, :, :3]
    dist = torch.full((n_clouds, n), float("inf"), device=src.device)
    idx = torch.empty((n_clouds, k), dtype=torch.long, device=src.device)
    if random_start:
        cur = torch.randint(0, n, (n_clouds,), device=src.device)
    else:
        cur = torch.zeros(n_clouds, dtype=torch.long, device=src.device)
    ar = torch.arange(n_clouds, device=src.device)
    for i in range(k):
        idx[:, i] = cur
        d = ((pts - pts[ar, cur].unsqueeze(1)) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        cur = dist.argmax(1)
    return (idx + (ar * n).unsqueeze(1)).flatten()


def _patch_fps():
    try:
        import torch_cluster  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    from hy3dshape.models.autoencoders import attention_blocks

    attention_blocks.fps = fps_torch


# old DINOv2 parameter names in Hunyuan's checkpoint -> the names newer transformers versions use
_DINOV2_RENAMES = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
)


def rename_state_dict(sd, own_keys):
    """Rename checkpoint keys the model doesn't have to the new DINOv2 names, where the model has those.
    Keys the model already has are left alone, so this does nothing with an older transformers."""
    from collections import OrderedDict

    own = set(own_keys)
    out, n = OrderedDict(), 0
    for k, v in sd.items():
        if k not in own:
            for old, new in _DINOV2_RENAMES:
                if old in k and k.replace(old, new) in own:
                    k, n = k.replace(old, new), n + 1
                    break
        out[k] = v
    if not n:
        return sd, 0
    meta = getattr(sd, "_metadata", None)
    if meta is not None:
        out._metadata = meta
    return out, n


class _dinov2_names:
    """While active, every Module.load_state_dict renames old DINOv2 keys first (Hunyuan loads its image
    encoder with a plain load_state_dict inside from_pretrained, so this is where the names can be fixed)."""

    def __enter__(self):
        self._orig = orig = torch.nn.Module.load_state_dict

        def load_state_dict(module, state_dict, *args, **kwargs):
            state_dict, n = rename_state_dict(state_dict, module.state_dict().keys())
            if n:
                log(f"renamed {n} DINOv2 weights to this transformers version's names")
            return orig(module, state_dict, *args, **kwargs)

        torch.nn.Module.load_state_dict = load_state_dict
        return self

    def __exit__(self, *exc):
        torch.nn.Module.load_state_dict = self._orig
        return False


def load_pipeline(device="cuda", dtype=torch.bfloat16):
    """The released single-image shape pipeline: DiT + VAE decoder + DINOv2 encoder + Euler flow sampler."""
    setup_path()
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    with _dinov2_names():
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            HF_REPO, device=device, dtype=dtype, use_safetensors=False, variant="fp16", subfolder=DIT_SUBFOLDER)
    return pipe


def load_vae(device="cuda", dtype=torch.float32):
    """The full shape VAE (with the point-cloud encoder), used only to turn garments into latents."""
    setup_path()
    from hy3dshape.models.autoencoders import ShapeVAE

    vae = ShapeVAE.from_pretrained(HF_REPO, device=device, dtype=dtype, use_safetensors=False,
                                   variant="fp16", subfolder=VAE_SUBFOLDER)
    vae.eval().requires_grad_(False)
    return vae


def vae_surface_spec(vae) -> dict:
    enc = vae.encoder
    return {"pc_size": int(enc.pc_size), "pc_sharpedge_size": int(enc.pc_sharpedge_size),
            "point_feats": int(enc.point_feats), "scale_factor": float(vae.scale_factor),
            "latent_shape": list(vae.latent_shape)}


def surface_tensor(npz: dict, spec: dict, rng) -> torch.Tensor:
    """Build the (N, 3 + point_feats) VAE input the same way Hunyuan's own dataset does: pc_size points from
    random_surface (sharp label 0) then pc_sharpedge_size from sharp_surface (label 1), normals unit length."""
    import numpy as np

    parts = []
    for key, n, label in (("random_surface", spec["pc_size"], 0.0), ("sharp_surface", spec["pc_sharpedge_size"], 1.0)):
        if n <= 0:
            continue
        src = np.asarray(npz[key], dtype=np.float32)
        ind = rng.choice(src.shape[0], n, replace=src.shape[0] < n)
        parts.append(np.concatenate([src[ind], np.full((n, 1), label, np.float32)], 1))
    s = torch.from_numpy(np.concatenate(parts, 0))
    xyz, nrm, lab = s[:, :3], s[:, 3:6], s[:, 6:7]
    nrm = torch.nn.functional.normalize(nrm, dim=1)
    feats = {3: [xyz], 6: [xyz, nrm], 7: [xyz, nrm, lab], 4: [xyz, lab]}[3 + spec["point_feats"]]
    return torch.cat(feats, 1)


def apply_lora(dit, rank: int, alpha: float | None = None, targets: str = "attn", dropout: float = 0.0):
    """Add LoRA adapters to the DiT in place (its class and forward stay the same, so the pipeline still works)."""
    from peft import LoraConfig, inject_adapter_in_model

    pattern = LORA_TARGETS.get(targets, targets)
    names = [n for n, m in dit.named_modules() if isinstance(m, torch.nn.Linear) and re.fullmatch(pattern, n)]
    if not names:
        raise ValueError(f"LoRA target pattern {pattern!r} matched no layers")
    cfg = LoraConfig(r=rank, lora_alpha=alpha or rank, lora_dropout=dropout, target_modules=pattern, bias="none")
    dit.requires_grad_(False)
    inject_adapter_in_model(cfg, dit)
    for n, p in dit.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
            p.data = p.data.float()
    n_train = sum(p.numel() for p in dit.parameters() if p.requires_grad)
    log(f"LoRA r={rank} on {len(names)} layers ({targets}): {n_train / 1e6:.2f}M trainable parameters")
    return {"rank": rank, "alpha": alpha or rank, "targets": targets, "pattern": pattern, "dropout": dropout}


def lora_state_dict(dit) -> dict:
    from peft import get_peft_model_state_dict

    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(dit).items()}


def load_lora(dit, path: str | Path):
    """Add the adapters saved by train.py (adapter.pt holds the LoRA config and weights)."""
    from peft import set_peft_model_state_dict

    ck = torch.load(path, map_location="cpu", weights_only=False)
    lc = ck["lora"]
    apply_lora(dit, rank=lc["rank"], alpha=lc["alpha"], targets=lc["pattern"], dropout=lc.get("dropout", 0.0))
    res = set_peft_model_state_dict(dit, ck["state_dict"])
    bad = [k for k in getattr(res, "unexpected_keys", []) if "lora_" in k]
    if bad:
        raise RuntimeError(f"adapter keys not loaded: {bad[:5]}")
    dev = next(p for n, p in dit.named_parameters() if "lora_" not in n)
    for n, p in dit.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(dev.device, dev.dtype)
    dit.requires_grad_(False)
    return ck


def enable_grad_checkpointing(dit):
    """Gradient checkpointing for HunYuanDiTPlain: each block's activations are recomputed on the backward pass,
    which saves most of the activation memory for about 30% more compute. The blocks keep their names, so LoRA
    weights saved with or without it are interchangeable."""
    from torch.utils.checkpoint import checkpoint

    for block in dit.blocks:
        if getattr(block, "_mg_ckpt", False):
            continue
        orig = block.forward

        def fwd(*args, _orig=orig, _block=block, **kwargs):
            if torch.is_grad_enabled() and _block.training:
                return checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)

        block.forward = fwd
        block._mg_ckpt = True


@torch.no_grad()
def decode_to_mesh(vae, raw_latents: torch.Tensor, octree_resolution: int = 384, box_v: float = 1.01,
                   num_chunks: int = 20000):
    """Unscaled VAE latents (B, 4096, 64) -> list of trimesh meshes (None where the decoder found no surface)."""
    import trimesh

    out = vae.latents2mesh(vae(raw_latents), bounds=box_v, mc_level=0.0, num_chunks=num_chunks,
                           octree_resolution=octree_resolution, mc_algo=None, enable_pbar=False)
    meshes = []
    for m in (out if isinstance(out, list) else [out]):
        if m is None or len(m.mesh_f) == 0:
            meshes.append(None)
        else:
            meshes.append(trimesh.Trimesh(m.mesh_v, m.mesh_f[:, ::-1], process=False))
    return meshes
