"""The qualitative figure: for a few test garments, the input view, zero-shot, fine-tuned and ground truth.

    python -m mg.figure --runs results/zeroshot results/lora_main               # picks garments, see below
    python -m mg.figure --runs results/zeroshot results/lora_main --uids a b c   # or name them yourself

Writes results/figures/qualitative.png (and .pdf) plus qualitative.json, which lists each garment's uid, type,
why it was picked and its scores, for the caption. MagicGarment's authors agreed (Dec 8, 2026) to their test
garments appearing in the paper's figures if the caption names each sample and says it is from MagicGarment.
The figure is made from the dataset, so it stays out of git (.gitignore) and out of any release.

Automatic picks follow the paper's argument, so the figure isn't cherry-picked one way:
  fixed     the garments where zero-shot's width curve is worst and the fine-tuned model fixes it most
  typical   garments near the median width-curve difference (most garments look like this)
  worse     the garment where the fine-tuned model's width curve is worse by the most
Predictions are shown after the same alignment the "aligned" metrics use, from one fixed camera, so the
comparison is of shape, not pose. Numpy and Pillow only: a point-splat renderer with depth-map shading.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import load_yaml, log, prepared_dir, read_json, write_json

KEY = "measure/width_curve_len_l1"   # widths over garment length: stable on halters and cut-outs
TILE = 320


def _rot(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return rx @ ry


def render_points(points: np.ndarray, size: int = TILE, yaw: float = 25.0, pitch: float = 12.0,
                  splat: int = 1, color=(120, 150, 205)) -> np.ndarray:
    """Orthographic render of a point cloud in the unit cube: z-buffer, normals from the depth map, Lambert shading.
    Returns an (size, size, 3) uint8 image on white."""
    p = points @ _rot(yaw, pitch).T
    margin = 0.08 * size
    xy = (p[:, :2] + 0.5) * (size - 2 * margin) + margin       # unit cube -> pixels, y up
    px = np.clip(xy[:, 0].round().astype(int), 0, size - 1)
    py = np.clip((size - 1 - xy[:, 1]).round().astype(int), 0, size - 1)
    depth = np.full((size, size), -np.inf)
    for dx in range(-splat, splat + 1):                       # small square splats close the gaps between points
        for dy in range(-splat, splat + 1):
            x, y = np.clip(px + dx, 0, size - 1), np.clip(py + dy, 0, size - 1)
            np.maximum.at(depth, (y, x), p[:, 2])             # camera looks down -z: larger z is nearer
    hit = np.isfinite(depth)
    d = np.where(hit, depth, np.nan)
    gy, gx = np.gradient(np.nan_to_num(d, nan=np.nanmin(d) if hit.any() else 0.0))
    scale = size - 2 * margin
    n = np.stack([-gx * scale, gy * scale, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = np.array([-0.4, 0.5, 0.77]); light /= np.linalg.norm(light)
    shade = np.clip(n @ light, 0, 1) * 0.75 + 0.25
    img = np.full((size, size, 3), 255.0)
    img[hit] = np.asarray(color, float)[None] * shade[hit][:, None]
    return img.clip(0, 255).astype(np.uint8)


def pick(rows_a: list[dict], rows_b: list[dict], n_fixed: int = 2, n_typical: int = 2, n_worse: int = 1) -> list[dict]:
    """Garments for the figure from per-garment width-curve errors (a = zero-shot, b = fine-tuned)."""
    b = {r["uid"]: r for r in rows_b}
    both = [(r, b[r["uid"]]) for r in rows_a
            if r["uid"] in b and not r.get("empty") and not b[r["uid"]].get("empty")
            and np.isfinite(r.get(KEY, np.nan)) and np.isfinite(b[r["uid"]].get(KEY, np.nan))]
    diff = {ra["uid"]: rb[KEY] - ra[KEY] for ra, rb in both}   # negative = fine-tuned better
    info = {ra["uid"]: (ra, rb) for ra, rb in both}
    chosen, seen_cats = [], set()

    def take(uids, reason, k):
        got = 0
        for u in uids:
            if got == k:
                break
            ra, rb = info[u]
            if u in {c["uid"] for c in chosen} or ra["category"] in seen_cats:
                continue                                        # one garment per type, for variety
            seen_cats.add(ra["category"])
            chosen.append({"uid": u, "category": ra["category"], "reason": reason,
                           "zeroshot_width_curve": ra[KEY], "finetuned_width_curve": rb[KEY],
                           "zeroshot_aligned_f001": ra.get("aligned/fscore@0.01"),
                           "finetuned_aligned_f001": rb.get("aligned/fscore@0.01")})
            got += 1

    take(sorted(diff, key=lambda u: diff[u]), "fixed: zero-shot failed, fine-tuned fixed it", n_fixed)
    med = float(np.median(list(diff.values())))
    take(sorted(diff, key=lambda u: abs(diff[u] - med)), "typical: near the median difference", n_typical)
    take(sorted(diff, key=lambda u: -diff[u]), "worse: fine-tuned worse by the most", n_worse)
    return chosen


def _font(size: int):
    """A real font at a readable size; PIL's built-in bitmap font is ~10 px and unreadable once the figure is scaled."""
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)   # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _label(img, text: str, size: int):
    """Centre a column heading in the strip."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    f = _font(size)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    d.text(((img.width - (x1 - x0)) / 2, (img.height - (y1 - y0)) / 2 - y0), text, fill=(20, 20, 20), font=f)
    return img


def main(argv=None):
    import trimesh
    from PIL import Image

    from . import geometry as geo

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, default=["results/zeroshot", "results/lora_main"],
                    help="zero-shot results dir, then the fine-tuned one (each with meshes/ and metrics.json)")
    ap.add_argument("--uids", nargs="*", help="garments to show, in order (default: picked automatically)")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--points", type=int, default=150_000)
    args = ap.parse_args(argv)

    prepared = prepared_dir(load_yaml(args.config))
    rows = [read_json(Path(r) / "metrics.json")["rows"] for r in args.runs]
    if args.uids:
        by = {r["uid"]: r for r in rows[0]}
        chosen = [{"uid": u, "category": by.get(u, {}).get("category"), "reason": "chosen by hand"} for u in args.uids]
    else:
        chosen = pick(rows[0], rows[1])

    # Large column headings only; the caption names each row's garment (its id would be unreadable in the image).
    fs = max(18, TILE // 11)
    header = [_label(Image.new("RGB", (TILE, int(fs * 1.8)), "white"), t, fs)
              for t in ("input view", "zero-shot", "ours", "ground truth")]
    lines = [np.concatenate([np.asarray(h) for h in header], 1)]
    for c in chosen:
        uid = c["uid"]
        meta = read_json(prepared / uid / "meta.json")
        view = Image.open(prepared / uid / "views" / meta["views"][meta["test_view"]]["file"]).convert("RGBA")
        bg = Image.new("RGBA", view.size, "white"); bg.alpha_composite(view)
        tiles = [np.asarray(bg.convert("RGB").resize((TILE, TILE)))]
        gt = np.load(prepared / uid / "gt_points.npz")["points"].astype(np.float64)
        rng = np.random.default_rng(0)
        gt = gt[rng.choice(len(gt), min(args.points, len(gt)), replace=False)]
        for run in args.runs:
            path = Path(run) / "meshes" / f"{uid}.ply"
            if not path.exists():
                tiles.append(np.full((TILE, TILE, 3), 255, np.uint8))
                continue
            mesh = trimesh.load(path, force="mesh", process=False)
            pts, _ = geo.surface_points(mesh, args.points, seed=0)
            tiles.append(render_points(geo.align(pts, gt, "rot24+icp")))
        tiles.append(render_points(geo.unit_cube(gt), color=(150, 150, 150)))
        lines.append(np.concatenate(tiles, 1))
        log(f"{uid} ({c['category']}): {c['reason']}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig = Image.fromarray(np.concatenate(lines, 0))
    fig.save(out / "qualitative.png")
    fig.save(out / "qualitative.pdf", resolution=200)
    write_json(out / "qualitative.json", {"runs": args.runs, "garments": chosen,
                                          "caption_note": "Name each sample (uid, type) and say it is from MagicGarment."})
    log(f"done: {out / 'qualitative.png'} ({len(chosen)} garments)")


if __name__ == "__main__":
    main()
