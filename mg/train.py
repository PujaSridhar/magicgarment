"""Fine-tune Hunyuan3D-2.1's shape DiT on MagicGarment with LoRA.

    torchrun --nproc_per_node 4 -m mg.train --config configs/train_pilot.yaml
    (slurm/train.sbatch does this; a run picks up from runs/<name>/ckpt_last.pt if it exists)

What one step does (flow matching, the objective Hunyuan3D was trained with):
  x1 = the garment's VAE latent (one of the K precomputed draws) * the VAE's scale factor
  x0 = Gaussian noise, t ~ U(0, 1) (or logit-normal), xt = t * x1 + (1 - t) * x0
  the DiT, conditioned on DINOv2 features of one rendered view, predicts the velocity x1 - x0; loss is the MSE.
For 10% of samples the image features are zeroed, so classifier-free guidance still works at inference.

Only the LoRA adapters train (base weights frozen in bf16). Saved per run in runs/<name>/:
  adapter_last.pt / adapter_best.pt   the adapters alone (tens of MB), what infer.py loads
  ckpt_last.pt                        adapters + optimizer + step, for resuming
  metrics.jsonl, tb/                  train loss, val loss, lr
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .common import load_split, load_yaml, log, prepared_dir, read_json

DEFAULTS = {
    "run_name": "lora_pilot",
    "data_config": "configs/data.yaml",
    "lora": {"rank": 32, "alpha": 32, "targets": "attn", "dropout": 0.0},
    "batch_per_gpu": 2,
    "grad_accum": 2,
    "lr": 1.0e-4,
    "weight_decay": 0.01,
    "betas": [0.9, 0.99],
    "warmup_steps": 200,
    "max_steps": 3000,
    "min_lr_ratio": 0.1,
    "grad_clip": 1.0,
    "cond_drop": 0.1,
    "t_sampling": "uniform",          # or logit_normal
    "grad_checkpointing": True,
    "num_workers": 6,
    "log_every": 20,
    "val_every": 250,
    "save_every": 250,
    "val_garments": 64,
    "val_t": [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95],
    "time_budget_min": 0,            # >0: save and stop cleanly before the Slurm limit
    "seed": 0,
    "train_views": "all",            # or "test_view_only"
}


def merge(d, u):
    out = dict(d)
    for k, v in (u or {}).items():
        out[k] = merge(d[k], v) if isinstance(v, dict) and isinstance(d.get(k), dict) else v
    return out


class GarmentLatents(torch.utils.data.Dataset):
    """One item = (a random VAE latent draw, a random rendered view) of one garment."""

    def __init__(self, prepared: Path, uids: list[str], size: int, border_ratio, views: str, fixed: bool = False):
        self.prepared, self.uids, self.fixed = prepared, uids, fixed
        self.size, self.border_ratio, self.views = size, border_ratio, views
        self.meta = {u: read_json(prepared / u / "meta.json") for u in uids}
        self._proc = None

    def __len__(self):
        return len(self.uids)

    def processor(self):
        if self._proc is None:
            from . import hy3d

            hy3d.setup_path()
            from hy3dshape.preprocessors import ImageProcessorV2

            self._proc = ImageProcessorV2(size=self.size, border_ratio=self.border_ratio)
        return self._proc

    def __getitem__(self, i):
        uid = self.uids[i]
        meta = self.meta[uid]
        lat = torch.load(self.prepared / uid / "latents.pt", map_location="cpu", weights_only=False)["latents"]
        if self.fixed:
            k, view = 0, meta["test_view"]
        else:
            k = random.randrange(lat.shape[0])
            view = meta["test_view"] if self.views == "test_view_only" else random.randrange(len(meta["views"]))
        out = self.processor()(str(self.prepared / uid / "views" / meta["views"][view]["file"]))
        return {"latent": lat[k].float(), "image": out["image"][0], "mask": out["mask"][0]}


def lr_at(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    p = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"])
    return cfg["lr"] * (cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def sample_t(n, how, device):
    if how == "logit_normal":
        return torch.sigmoid(torch.randn(n, device=device))
    return torch.rand(n, device=device)


def fm_loss(dit, x1, cond, t, noise=None, dtype=torch.bfloat16):
    """Per-sample flow-matching loss: the DiT's velocity at xt = t*x1 + (1-t)*x0 against x1 - x0 (t = 1 is data,
    matching Hunyuan3D's Linear path and its sampler, which integrates from t = 0)."""
    x0 = torch.randn_like(x1) if noise is None else noise
    tt = t.view(-1, 1, 1)
    xt = tt * x1 + (1 - tt) * x0
    with torch.autocast(x1.device.type, dtype=dtype, enabled=dtype != torch.float32):
        pred = dit(xt.to(dtype), t.to(dtype), contexts={"main": cond.to(dtype)})
    return ((pred.float() - (x1 - x0)) ** 2).mean(dim=(1, 2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing ckpt_last.pt")
    args = ap.parse_args(argv)
    cfg = merge(DEFAULTS, load_yaml(args.config))
    if args.max_steps:
        cfg["max_steps"] = args.max_steps

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    dev = torch.device("cuda", local) if cuda else torch.device("cpu")   # CPU only for the smoke test
    dtype = torch.bfloat16 if cuda else torch.float32
    main_proc = rank == 0
    torch.manual_seed(cfg["seed"] + rank)
    random.seed(cfg["seed"] + rank)
    np.random.seed(cfg["seed"] + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    if cuda and cfg["batch_per_gpu"] > 1:
        gb = torch.cuda.get_device_properties(local).total_memory / 2**30
        if gb < cfg.get("small_gpu_gb", 22):
            # 16-20 GB cards: one garment per step, twice the accumulation, so the effective batch is unchanged
            f = cfg["batch_per_gpu"]
            cfg["batch_per_gpu"], cfg["grad_accum"] = 1, cfg["grad_accum"] * f
            if rank == 0:
                log(f"{gb:.0f} GB GPUs: batch {f} per GPU -> 1, grad_accum x{f}")

    run = Path("runs") / cfg["run_name"]
    if main_proc:
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps(cfg, indent=2))

    from . import hy3d

    pipe = hy3d.load_pipeline(device="cpu", dtype=dtype)
    scale = float(pipe.vae.scale_factor)
    proc = pipe.image_processor
    dit, cond_enc = pipe.model, pipe.conditioner
    del pipe
    cond_enc.to(dev).eval().requires_grad_(False)
    cond_enc.disable_drop = True
    lora_cfg = hy3d.apply_lora(dit, **cfg["lora"])
    dit.to(dev)
    for n, p in dit.named_parameters():   # adapters in fp32, the frozen base in bf16
        p.data = p.data.float() if "lora_" in n else p.data.to(dtype)
    if cfg["grad_checkpointing"]:
        hy3d.enable_grad_checkpointing(dit)
    dit.train()
    params = [p for p in dit.parameters() if p.requires_grad]
    model = torch.nn.parallel.DistributedDataParallel(dit, device_ids=[local] if cuda else None) if ddp else dit

    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])
    step, best = 0, float("inf")
    ck_path = run / "ckpt_last.pt"
    if ck_path.exists() and not args.fresh:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(dit, ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck.get("best", float("inf"))
        if main_proc:
            log(f"resumed from step {step}")

    dcfg = load_yaml(cfg["data_config"])
    prepared = prepared_dir(dcfg)
    train_uids = [u for u in load_split(prepared, "train") if (prepared / u / "latents.pt").exists()]
    val_uids = [u for u in load_split(prepared, "val") if (prepared / u / "latents.pt").exists()][: cfg["val_garments"]]
    if main_proc:
        log(f"{len(train_uids)} train garments, {len(val_uids)} val garments, {world} GPUs, "
            f"effective batch {cfg['batch_per_gpu'] * cfg['grad_accum'] * world}")
    if not train_uids:
        raise SystemExit("no training garments with latents: run prepare and encode first")
    ds = GarmentLatents(prepared, train_uids, proc.size, proc.border_ratio, cfg["train_views"])
    sampler = torch.utils.data.DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=cfg["seed"], drop_last=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_per_gpu"], sampler=sampler, num_workers=cfg["num_workers"],
                                     pin_memory=cuda, drop_last=True, persistent_workers=cfg["num_workers"] > 0)
    val_ds = GarmentLatents(prepared, val_uids, proc.size, proc.border_ratio, "test_view_only", fixed=True)

    writer = None
    if main_proc:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(run / "tb"))

    def encode_images(batch):
        with torch.no_grad(), torch.autocast(dev.type, dtype=dtype, enabled=cuda):
            return cond_enc(image=batch["image"].to(dev, non_blocking=True).to(dtype),
                            mask=batch["mask"].to(dev, non_blocking=True).to(dtype))["main"]

    def validate():
        dit.eval()   # note: MoE blocks then route without gradients, which is fine here
        losses = []
        g = torch.Generator(device="cpu").manual_seed(1234)
        idx = list(range(rank, len(val_ds), world))
        with torch.no_grad():
            for i in range(0, len(idx), cfg["batch_per_gpu"]):
                items = [val_ds[j] for j in idx[i:i + cfg["batch_per_gpu"]]]
                batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
                x1 = batch["latent"].to(dev) * scale
                cond = encode_images(batch)
                for t in cfg["val_t"]:
                    noise = torch.randn(x1.shape, generator=g).to(dev)
                    tt = torch.full((x1.shape[0],), float(t), device=dev)
                    losses.append(fm_loss(dit, x1, cond, tt, noise, dtype).sum().item())
        tot = torch.tensor([sum(losses), len(idx) * len(cfg["val_t"])], device=dev, dtype=torch.float64)
        if ddp:
            dist.all_reduce(tot)
        dit.train()
        return (tot[0] / tot[1].clamp(min=1)).item()

    def save(tag_best=False):
        if not main_proc:
            return
        sd = hy3d.lora_state_dict(dit)
        adapter = {"lora": lora_cfg, "state_dict": sd, "step": step, "scale_factor": scale, "config": cfg}
        torch.save(adapter, run / "adapter_last.pt.tmp")
        os.replace(run / "adapter_last.pt.tmp", run / "adapter_last.pt")
        if tag_best:
            torch.save(adapter, run / "adapter_best.pt")
        torch.save({"state_dict": sd, "optimizer": opt.state_dict(), "step": step, "best": best}, run / "ckpt_last.pt.tmp")
        os.replace(run / "ckpt_last.pt.tmp", ck_path)

    def record(d):
        if not main_proc:
            return
        with open(run / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **d}) + "\n")
        for k, v in d.items():
            writer.add_scalar(k, v, step)

    if step == 0:
        v0 = validate()
        best = v0   # adapter_best.pt is only written once the adapters beat the untouched model
        record({"val/loss": v0})
        if main_proc:
            log(f"step 0 (base model) val loss {v0:.4f}")

    t_start = time.time()
    epoch = step // max(1, len(dl))
    running, n_run = 0.0, 0
    stop = False
    while step < cfg["max_steps"] and not stop:
        sampler.set_epoch(epoch)
        it = iter(dl)
        while step < cfg["max_steps"]:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            opt.zero_grad(set_to_none=True)
            got = True
            for micro in range(cfg["grad_accum"]):
                try:
                    batch = next(it)
                except StopIteration:
                    got = False
                    break
                x1 = batch["latent"].to(dev, non_blocking=True) * scale
                cond = encode_images(batch)
                keep = (torch.rand(cond.shape[0], device=dev) >= cfg["cond_drop"]).to(cond.dtype)
                cond = cond * keep.view(-1, 1, 1)
                t = sample_t(x1.shape[0], cfg["t_sampling"], dev)
                ctx = model.no_sync() if (ddp and micro < cfg["grad_accum"] - 1) else _null()
                with ctx:
                    loss = fm_loss(model, x1, cond, t, dtype=dtype).mean() / cfg["grad_accum"]
                    loss.backward()
                running += loss.item()
            if not got:
                opt.zero_grad(set_to_none=True)
                break
            n_run += 1
            gn = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            if not torch.isfinite(gn):
                if main_proc:
                    log(f"step {step}: non-finite gradient, skipped")
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            step += 1
            if step % cfg["log_every"] == 0:
                r = torch.tensor([running / max(1, n_run)], device=dev)
                if ddp:
                    dist.all_reduce(r)
                    r /= world
                record({"train/loss": r.item(), "train/lr": lr_at(step, cfg), "train/grad_norm": float(gn)})
                if main_proc:
                    el = time.time() - t_start
                    mem = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
                    log(f"step {step}/{cfg['max_steps']} loss {r.item():.4f} lr {lr_at(step, cfg):.2e} "
                        f"({el / 60:.1f} min, {mem:.1f} GB peak GPU memory)")
                running, n_run = 0.0, 0
            if step % cfg["val_every"] == 0 or step == cfg["max_steps"]:
                v = validate()
                is_best = v < best
                best = min(best, v)
                record({"val/loss": v})
                if main_proc:
                    log(f"step {step} val loss {v:.4f}{' (best)' if is_best else ''}")
                save(tag_best=is_best)
            elif step % cfg["save_every"] == 0:
                save()
            if cfg["time_budget_min"] and (time.time() - t_start) / 60 > cfg["time_budget_min"]:
                if main_proc:
                    log(f"time budget reached at step {step}; saving. Submit the same job again to continue.")
                save()
                stop = True
                break
        epoch += 1
    if not stop:
        save()
    if main_proc:
        log(f"done: step {step}, best val loss {best:.4f}, adapters in {run}")
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
