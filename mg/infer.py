"""Make 3D garments from single images, with the untouched model or with our LoRA adapters.

Test set (what evaluate.py scores):
    python -m mg.infer --adapter none --out results/zeroshot            # Hunyuan3D-2.1 as released
    python -m mg.infer --adapter runs/lora_main/adapter_best.pt --out results/lora_main
  writes results/<name>/meshes/<uid>.ply for every test garment, from its test view. --shard i/n splits the work
  across GPUs (slurm/infer.sbatch runs one process per GPU).

One photo (for Silhouette):
    python -m mg.infer --adapter runs/lora_main/adapter_best.pt --image my_photo.png --kind bottom --out results/mine
  writes the mesh and measures.json (volume and the other ratios) next to it. The photo should show one garment;
  a transparent background (RGBA PNG) works best, otherwise pass --remove-bg (needs rembg). Your own photos stay
  wherever you put them: nothing here copies or uploads them.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .common import load_split, load_yaml, log, prepared_dir, read_json, write_json


def load(adapter: str, dtype, device="cuda"):
    from . import hy3d

    pipe = hy3d.load_pipeline(device=device, dtype=dtype)
    info = {"adapter": None}
    if adapter and adapter != "none":
        ck = hy3d.load_lora(pipe.model, adapter)
        info = {"adapter": str(adapter), "step": ck.get("step"), "lora": ck["lora"]}
        log(f"loaded adapters from {adapter} (step {ck.get('step')})")
    pipe.model.eval()
    return pipe, info


def generate(pipe, image, seed: int, steps: int, guidance: float, octree: int):
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    out = pipe(image=image, num_inference_steps=steps, guidance_scale=guidance, octree_resolution=octree,
               generator=g, enable_pbar=False)
    return out[0] if isinstance(out, list) else out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="adapter .pt from train.py, or none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--image", default=None, help="one image instead of the test set")
    ap.add_argument("--kind", default="top", help="with --image: top, outer, bottom, dress or jumpsuit")
    ap.add_argument("--remove-bg", action="store_true")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--octree", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp16"], help="default bf16 on CUDA, fp16 on a Mac")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps (Apple GPU) or cpu")
    args = ap.parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else (
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    if args.dtype is None:
        args.dtype = "bf16" if args.device == "cuda" else "fp16"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    if args.device == "cpu":
        dtype = torch.float32   # half precision is slow or unsupported on CPU
    out = Path(args.out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    pipe, info = load(args.adapter, dtype, device=args.device)
    settings = {**info, "steps": args.steps, "guidance": args.guidance, "octree": args.octree, "seed": args.seed,
                "dtype": args.dtype}

    if args.image:
        return one_image(pipe, args, out, settings)

    cfg = load_yaml(args.config)
    prepared = prepared_dir(cfg)
    uids = load_split(prepared, args.split)[: args.limit]
    i, n = (int(x) for x in args.shard.split("/"))
    uids = uids[i::n]
    if i == 0:
        write_json(out / "settings.json", {**settings, "split": args.split, "n": len(load_split(prepared, args.split)[: args.limit])})
    t0 = time.time()
    empty = 0
    for k, uid in enumerate(uids):
        dst = out / "meshes" / f"{uid}.ply"
        if dst.exists():
            continue
        meta = read_json(prepared / uid / "meta.json")
        img = str(prepared / uid / "views" / meta["views"][meta["test_view"]]["file"])
        try:
            mesh = generate(pipe, img, args.seed, args.steps, args.guidance, args.octree)
        except Exception as e:  # noqa: BLE001
            log(f"{uid}: generation failed: {e}")
            mesh = None
        if mesh is None or len(mesh.faces) == 0:
            empty += 1
            (out / "meshes" / f"{uid}.empty").write_text("no surface\n")
            continue
        mesh.export(dst)
        if (k + 1) % 10 == 0 or k + 1 == len(uids):
            log(f"shard {args.shard}: {k + 1}/{len(uids)} ({(time.time() - t0) / (k + 1):.1f} s each)")
    log(f"done: shard {args.shard}, {len(uids)} garments, {empty} empty")


def one_image(pipe, args, out, settings):
    from PIL import Image

    from .shape_profile import measures_for_mesh

    img = Image.open(args.image)
    if args.remove_bg:
        from rembg import remove

        img = remove(img.convert("RGB"))
    elif img.mode != "RGBA":
        log("the image has no transparency; the model expects the garment cut out (try --remove-bg)")
    mesh = generate(pipe, img.convert("RGBA"), args.seed, args.steps, args.guidance, args.octree)
    if mesh is None or len(mesh.faces) == 0:
        raise SystemExit("the model produced no surface for this image")
    stem = Path(args.image).stem
    mesh.export(out / "meshes" / f"{stem}.ply")
    m = measures_for_mesh(mesh, args.kind)
    write_json(out / f"{stem}_measures.json", {"kind": args.kind, **m, **settings})
    log(f"done: {out / 'meshes' / (stem + '.ply')}; volume {m.get('volume')}"
        + (f", lower volume {m['volume_lower']}" if 'volume_lower' in m else ""))


if __name__ == "__main__":
    main()
