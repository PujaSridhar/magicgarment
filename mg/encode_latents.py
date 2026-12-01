"""Turn each prepared garment into Hunyuan3D VAE latents, once, so training never runs the VAE.

    python -m mg.encode_latents --config configs/data.yaml --samples 8          # writes data/prepared/<uid>/latents.pt
    python -m mg.encode_latents --config configs/data.yaml --check 40          # VAE ceiling on 40 test garments

Each garment gets --samples latents: different random subsets of its surface points and a fresh draw from the
VAE posterior each time, which is the same augmentation Hunyuan3D's own trainer gets by encoding on the fly.

--check decodes the VAE's own encoding of test garments back to meshes and scores them like evaluate.py does.
No fine-tuned DiT can beat that number, so it tells us how much of the error is the VAE (which we don't train)
and how much is left for the DiT.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import torch

from .common import load_split, load_yaml, log, prepared_dir, write_json


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--split", default="all")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", type=int, default=0, help="instead: VAE round-trip on N test garments")
    ap.add_argument("--octree", type=int, default=384)
    ap.add_argument("--shard", default="0/1", help="i/n: this process does every n-th garment starting at i")
    args = ap.parse_args(argv)

    from . import hy3d

    cfg = load_yaml(args.config)
    prepared = prepared_dir(cfg)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vae = hy3d.load_vae(dev, torch.float16 if dev == "cuda" else torch.float32)
    spec = hy3d.vae_surface_spec(vae)
    log(f"VAE input: {spec}")
    write_json(prepared / "vae_spec.json", spec)

    if args.check:
        return check(vae, spec, prepared, args, dev)

    uids = load_split(prepared, args.split)
    i, n = (int(x) for x in args.shard.split("/"))
    uids = uids[i::n]
    todo = [u for u in uids if args.force or not (prepared / u / "latents.pt").exists()]
    log(f"{len(todo)} of {len(uids)} garments to encode, {args.samples} samples each")
    dtype = next(vae.parameters()).dtype
    for gi, uid in enumerate(todo):
        npz = dict(np.load(prepared / uid / "surface.npz"))
        rng = np.random.default_rng(zlib.crc32(uid.encode()))
        lat = []
        for s0 in range(0, args.samples, args.batch):
            nb = min(args.batch, args.samples - s0)
            surf = torch.stack([hy3d.surface_tensor(npz, spec, rng) for _ in range(nb)]).to(dev, dtype)
            with torch.no_grad():
                lat.append(vae.encode(surf, sample_posterior=True).float().cpu())
        lat = torch.cat(lat).to(torch.float16)
        if not torch.isfinite(lat).all():
            log(f"WARNING {uid}: non-finite latents, skipped")
            continue
        torch.save({"latents": lat, "scale_factor": spec["scale_factor"]}, prepared / uid / "latents.pt")
        if (gi + 1) % 50 == 0 or gi + 1 == len(todo):
            log(f"{gi + 1}/{len(todo)} encoded")
    log("done: latents written")


def check(vae, spec, prepared, args, dev):
    from . import geometry as geo
    from . import hy3d
    from .common import read_json
    from .shape_profile import compare, profile

    uids = load_split(prepared, "test")[: args.check]
    dtype = next(vae.parameters()).dtype
    rows = []
    for uid in uids:
        npz = dict(np.load(prepared / uid / "surface.npz"))
        surf = hy3d.surface_tensor(npz, spec, np.random.default_rng(0)).to(dev, dtype)
        with torch.no_grad():
            z = vae.encode(surf[None], sample_posterior=False)
        mesh = hy3d.decode_to_mesh(vae, z, octree_resolution=args.octree)[0]
        gt = np.load(prepared / uid / "gt_points.npz")["points"].astype(np.float64)
        meta = read_json(prepared / uid / "meta.json")
        if mesh is None:
            rows.append({"uid": uid, "category": meta["category"], "empty": True})
            continue
        pred_pts, _ = geo.surface_points(mesh, len(gt), seed=0)
        m = geo.chamfer_fscore(geo.align(pred_pts, gt, "none"), geo.unit_cube(gt))
        m.update({f"measure_{k}": v for k, v in compare(profile(pred_pts, meta["kind"]).measures,
                                                        read_json(prepared / uid / "measures.json")).items()})
        rows.append({"uid": uid, "category": meta["category"], **m})
        log(f"{uid}: CD-L1 {m['cd_l1']:.4f}  F@0.01 {m['fscore@0.01']:.3f}")
    ok = [r for r in rows if not r.get("empty")]
    summ = {k: float(np.mean([r[k] for r in ok])) for k in ("cd_l1", "cd_l2", "fscore@0.01", "fscore@0.02", "fscore@0.05")} if ok else {}
    summ.update({"n": len(rows), "empty": len(rows) - len(ok)})
    out = Path("results") / "vae_ceiling.json"
    write_json(out, {"summary": summ, "rows": rows})
    log(f"done: VAE ceiling {summ} -> {out}")


if __name__ == "__main__":
    main()
