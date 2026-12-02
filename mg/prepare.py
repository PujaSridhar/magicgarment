"""Turn the unpacked MagicGarment folder into training data for Hunyuan3D-2.1's shape model.

For every garment, in data/prepared/<uid>/:
  gt_points.npz   200k points (+ normals) on the original open garment, y-up, in [-0.98, 0.98]^3: the ground truth
                  every metric is computed against
  surface.npz     random_surface / sharp_surface samples of the thin closed shell (Hunyuan3D's training format),
                  which encode_latents.py turns into VAE latents
  views/NNN.png   the dataset's own renders as 512px RGBA (background from the mask, the alpha, or the corners)
  measures.json   Silhouette-style ratios (mg/shape_profile.py) of the ground truth
  meta.json       category, kind, source paths, which view is the test view
and data/prepared/splits.json: train/val/test by garment, stratified by category (seed in the config). The paper's
own split is not released, so this split is ours; it is written once and reused.

    python -m mg.prepare --config configs/data.yaml [--limit 20] [--workers N]

It skips garments already done, so a stopped job picks up where it left off.
"""

from __future__ import annotations

import argparse
import os
import random
import traceback
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .common import load_yaml, log, n_cpus, read_json, write_json
from .layout import Garment, discover
from .shape_profile import kind_for_category, profile

VIEW_SIZE = 512


def _load_rgba(img_path: Path, mask_path: Path | None):
    import cv2

    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"unreadable image {img_path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype != np.uint8:
        img = (img.astype(np.float32) / max(float(img.max()), 1.0) * 255).astype(np.uint8)
    if img.shape[2] == 4 and img[:, :, 3].min() < 250:
        alpha = img[:, :, 3]
        bgr = img[:, :, :3]
    else:
        bgr = img[:, :, :3]
        if mask_path is not None:
            m = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if m.ndim == 3:
                m = m[:, :, 3] if m.shape[2] == 4 and m[:, :, 3].min() < 250 else m.max(2)
            if m.shape[:2] != bgr.shape[:2]:
                m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            alpha = np.where(m > (m.max() / 2 if m.max() > 1 else 0), 255, 0).astype(np.uint8)
        else:
            alpha = _alpha_from_corners(bgr)
    if (alpha > 127).sum() < 50:
        raise ValueError(f"empty foreground in {img_path}")
    rgba = np.dstack([bgr, alpha])
    # square-crop around the garment with a margin, then 512px: the dataset loader recentres again anyway
    ys, xs = np.where(alpha > 127)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    side = int(max(y1 - y0, x1 - x0) * 1.15) + 2
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    canvas = np.zeros((side, side, 4), np.uint8)
    sy0, sx0 = cy - side // 2, cx - side // 2
    src = rgba[max(sy0, 0): sy0 + side, max(sx0, 0): sx0 + side]
    oy, ox = max(-sy0, 0), max(-sx0, 0)
    canvas[oy: oy + src.shape[0], ox: ox + src.shape[1]] = src
    return cv2.resize(canvas, (VIEW_SIZE, VIEW_SIZE), interpolation=cv2.INTER_AREA)


def _alpha_from_corners(bgr: np.ndarray, tol: int = 12) -> np.ndarray:
    h, w = bgr.shape[:2]
    k = max(2, min(h, w) // 40)
    corners = np.concatenate([bgr[:k, :k].reshape(-1, 3), bgr[:k, -k:].reshape(-1, 3),
                              bgr[-k:, :k].reshape(-1, 3), bgr[-k:, -k:].reshape(-1, 3)])
    bg = np.median(corners, 0)
    diff = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(2)
    return np.where(diff > tol, 255, 0).astype(np.uint8)


def _pick_views(images: list[Path], max_views: int) -> list[Path]:
    if len(images) <= max_views:
        return images
    idx = np.linspace(0, len(images) - 1, max_views).round().astype(int)
    return [images[i] for i in sorted(set(idx))]


def process_one(task: dict) -> tuple[str, str | None]:
    """One garment. Returns (uid, error or None)."""
    os.environ["MG_KD_WORKERS"] = "1"
    from . import geometry as geo

    geo.KD_WORKERS = 1
    uid, out = task["uid"], Path(task["out"])
    try:
        if (out / "meta.json").exists() and not task["force"]:
            return uid, None
        out.mkdir(parents=True, exist_ok=True)
        mesh = geo.load_mesh(task["mesh"], up_axis=task["up_axis"])
        n_faces_src = int(len(mesh.faces))
        pts, nrm = geo.surface_points(mesh, 200_000, seed=0)
        np.savez(out / "gt_points.npz", points=pts.astype(np.float32), normals=nrm.astype(np.float16))
        prof = profile(pts, task["kind"])
        write_json(out / "measures.json", prof.measures)

        shell = geo.thin_shell(mesh, grid=task["grid"])
        np.savez(out / "surface.npz", **geo.shell_surface_npz(shell, seed=0))

        views = _pick_views([Path(p) for p in task["images"]], task["max_views"])
        (out / "views").mkdir(exist_ok=True)
        written = []
        import cv2

        for i, img in enumerate(views):
            mask = task["masks"].get(img.stem)
            try:
                rgba = _load_rgba(img, Path(mask) if mask else None)
            except Exception as e:  # noqa: BLE001
                log(f"{uid}: skipped view {img.name}: {e}")
                continue
            name = f"{len(written):03d}.png"
            cv2.imwrite(str(out / "views" / name), rgba)
            written.append({"file": name, "source": str(img)})
        if not written:
            raise ValueError("no usable views")
        test_view = min(task["test_view"], len(written) - 1)
        write_json(out / "meta.json", {
            "uid": uid, "category": task["category"], "kind": task["kind"], "source_mesh": task["mesh"],
            "source_faces": n_faces_src, "shell_faces": int(len(shell.faces)), "up_axis": task["up_axis"],
            "views": written, "test_view": test_view,
        })
        return uid, None
    except Exception as e:  # noqa: BLE001
        return uid, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"


def make_splits(meta: dict[str, dict], val_frac: float, test_frac: float, seed: int) -> dict:
    by_cat: dict[str, list[str]] = defaultdict(list)
    for uid, m in meta.items():
        by_cat[m["category"]].append(uid)
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * test_frac)) if n >= 3 else 0
        n_val = max(1, round(n * val_frac)) if n >= 3 else 0
        split["test"] += ids[:n_test]
        split["val"] += ids[n_test:n_test + n_val]
        split["train"] += ids[n_test + n_val:]
    for k in split:
        split[k] = sorted(split[k])
    split["seed"] = seed
    split["counts"] = {k: len(split[k]) for k in ("train", "val", "test")}
    split["per_category"] = {c: {k: sum(1 for u in split[k] if meta[u]["category"] == c)
                                 for k in ("train", "val", "test")} for c in sorted(by_cat)}
    return split


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only the first N garments (a quick test)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="redo garments that are already prepared")
    ap.add_argument("--resplit", action="store_true", help="write splits.json again even if it exists")
    ap.add_argument("--shard", default=None, help="i/n: do every n-th garment from i, and leave splits.json alone")
    ap.add_argument("--splits-only", action="store_true", help="only write splits.json from what is prepared")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    raw = Path(cfg.get("raw_root", "data/raw"))
    out_root = Path(cfg.get("prepared_root", "data/prepared"))
    cat_cfg = load_yaml(cfg["categories_file"]) if cfg.get("categories_file") and Path(cfg["categories_file"]).exists() else {}
    kind_over = (cat_cfg or {}).get("kinds") or {}

    garments, report = discover(raw, cfg.get("category_depth"), cfg.get("mesh_glob"))
    garments = [g for g in garments if g.images]
    if args.limit:
        garments = garments[:: max(1, len(garments) // args.limit)][: args.limit]
    log(f"{len(garments)} garments with images; categories: {report['categories']}")
    kinds = {c: kind_for_category(c, kind_over) for c in report["categories"]}
    log(f"kind per category (override in {cfg.get('categories_file')}): {kinds}")

    tasks = [{
        "uid": g.uid, "out": str(out_root / g.uid), "mesh": str(g.mesh), "category": g.category,
        "kind": kinds.get(g.category, "top"), "images": [str(p) for p in g.images],
        "masks": {k: str(v) for k, v in g.masks.items()}, "up_axis": cfg.get("up_axis", "y"),
        "grid": int(cfg.get("shell_grid", 256)), "max_views": int(cfg.get("max_views", 24)),
        "test_view": int(cfg.get("test_view_index", 0)), "force": args.force,
    } for g in garments]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        tasks = tasks[i::n]
    if not args.splits_only:
        workers = args.workers or max(1, min(n_cpus() - 1, 4))
        log(f"processing {len(tasks)} garments with {workers} worker processes")
        errors = {}
        done = 0
        with get_context("spawn").Pool(workers, maxtasksperchild=20) as pool:
            for uid, err in pool.imap_unordered(process_one, tasks):
                done += 1
                if err:
                    errors[uid] = err
                    log(f"FAILED {uid}: {err.splitlines()[0]}")
                if done % 25 == 0 or done == len(tasks):
                    log(f"{done}/{len(tasks)} done, {len(errors)} failed")
        tag = args.shard.replace("/", "of") if args.shard else "all"
        write_json(out_root / "errors" / f"prepare_errors_{tag}.json", errors)
        if args.shard:
            log(f"done: shard {args.shard}")
            return

    meta = {}
    for g in garments:
        p = out_root / g.uid / "meta.json"
        if p.exists():
            meta[g.uid] = read_json(p)
    split_path = out_root / "splits.json"
    if split_path.exists() and not args.resplit:
        old = read_json(split_path)
        known = set(old["train"]) | set(old["val"]) | set(old["test"])
        new = sorted(set(meta) - known)
        if new:
            log(f"{len(new)} newly prepared garments go to train (splits.json kept; --resplit to redo it)")
            old["train"] = sorted(set(old["train"]) | set(new))
            old["counts"] = {k: len(old[k]) for k in ("train", "val", "test")}
            write_json(split_path, old)
    else:
        sp = make_splits(meta, float(cfg.get("val_frac", 0.1)), float(cfg.get("test_frac", 0.1)),
                         int(cfg.get("split_seed", 0)))
        write_json(split_path, sp)
        log(f"splits: {sp['counts']}")
    failed = {}
    for f in sorted((out_root / "errors").glob("*.json")) if (out_root / "errors").exists() else []:
        failed.update(read_json(f))
    failed = {u: e for u, e in failed.items() if u not in meta}
    summary = {"prepared": len(meta), "failed": len(failed), "failed_ids": sorted(failed)[:50], "categories": dict(Counter(m["category"] for m in meta.values())),
               "kinds": dict(Counter(m["kind"] for m in meta.values()))}
    write_json(out_root / "prepare_summary.json", summary)
    log(f"done: {summary}")


if __name__ == "__main__":
    main()
