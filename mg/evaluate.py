"""Score generated garments against the ground truth, and compare runs.

    python -m mg.evaluate --pred results/zeroshot
    python -m mg.evaluate --pred results/lora_main
    python -m mg.evaluate --compare results/zeroshot results/lora_main      # -> results/comparison.md
    python -m mg.evaluate --compare results/zeroshot results/lora_main --bootstrap   # + results/significance.md
    python -m mg.evaluate --seeds results/lora_main results/lora_main_s1 results/lora_main_s2   # -> results/seeds.md
    python -m mg.evaluate --by-category results/zeroshot results/lora_main results/lora_main_s1 results/lora_main_s2
        # -> results/measures_by_category.md: ratio vs length-normalised width error per garment type

Per garment, both meshes go to the unit cube (longest side 1) and are scored twice:
  "raw":     no alignment; the fine-tuned model is trained in the ground-truth frame, so this is the strict number
  "aligned": best of the 24 axis rotations + rigid ICP, so a model that only gets the pose wrong isn't punished
             (this is what makes the zero-shot comparison fair)
Metrics: Chamfer distance (L1 and L2, lower is better) and F-score at 0.01 / 0.02 / 0.05 (higher is better),
on 200k surface points each. A garment the model returned nothing for counts as F = 0 and is listed.
Shape measures (mg/shape_profile.py) are computed on the aligned prediction: the volume ratio Silhouette uses,
hem, length and max width over the reference width, depth over width, and the width curve.

The paper's numbers aren't directly comparable: its split, normalisation and Chamfer scaling aren't released.
The comparison that counts is zero-shot vs fine-tuned here, on the same split and the same code.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .common import load_split, load_yaml, log, n_cpus, prepared_dir, read_json, write_json

GEO_KEYS = ("cd_l1", "cd_l2", "fscore@0.01", "fscore@0.02", "fscore@0.05")
MEASURE_KEYS = ("width_curve_len_l1", "max_width_over_len_abs_err",
                "volume_abs_err", "volume_rel_err", "volume_lower_abs_err", "hem_over_ref_abs_err",
                "length_over_ref_abs_err", "max_width_over_ref_abs_err", "depth_over_width_abs_err", "width_curve_l1")


def score_one(task):
    import os

    os.environ["MG_KD_WORKERS"] = "1"
    import trimesh

    from . import geometry as geo

    geo.KD_WORKERS = 1
    from .shape_profile import compare, profile

    uid, pred_path, prep = task["uid"], Path(task["pred"]), Path(task["prepared"])
    meta = read_json(prep / uid / "meta.json")
    row = {"uid": uid, "category": meta["category"], "kind": meta["kind"]}
    if not pred_path.exists():
        row["empty"] = True
        return row
    gt = np.load(prep / uid / "gt_points.npz")["points"].astype(np.float64)
    mesh = trimesh.load(pred_path, force="mesh", process=False)
    if len(mesh.faces) == 0:
        row["empty"] = True
        return row
    pred, _ = geo.surface_points(mesh, len(gt), seed=0)
    gt_u = geo.unit_cube(gt)
    p_raw = geo.align(pred, gt, "none")
    raw = geo.chamfer_fscore(p_raw, gt_u)
    p_al = geo.align(pred, gt, "rot24+icp")
    al = geo.chamfer_fscore(p_al, gt_u)
    if raw["cd_l1"] <= al["cd_l1"]:   # never let alignment make an already-aligned shape worse
        p_al, al = p_raw, raw
    for tag, p, scores in (("raw", p_raw, raw), ("aligned", p_al, al)):
        row.update({f"{tag}/{k}": v for k, v in scores.items()})
        if tag == "aligned":
            pm = profile(p, meta["kind"]).measures
            gm = read_json(prep / uid / "measures.json")
            if "width_curve_len" not in gm:   # measures.json from before the length-normalised curve: add it
                gm = {**profile(gt, meta["kind"]).measures, **gm}
            row.update({f"measure/{k}": v for k, v in compare(pm, gm).items()})
            row["pred_volume"] = pm.get("volume")
            row["gt_volume"] = read_json(prep / uid / "measures.json").get("volume")
    return row


def summarize(rows, key_prefixes=("raw", "aligned")):
    def agg(rs):
        out = {"n": len(rs), "empty": sum(1 for r in rs if r.get("empty"))}
        for tag in key_prefixes:
            for k in GEO_KEYS:
                vals = [r.get(f"{tag}/{k}") for r in rs if not r.get("empty")]
                if k.startswith("fscore"):   # empties count as F = 0
                    vals = vals + [0.0] * out["empty"]
                vals = [v for v in vals if v is not None]
                out[f"{tag}/{k}"] = float(np.mean(vals)) if vals else None
        for k in MEASURE_KEYS:
            vals = [r[f"measure/{k}"] for r in rs if f"measure/{k}" in r and np.isfinite(r[f"measure/{k}"])]
            if vals:
                out[f"measure/{k}"] = float(np.mean(vals))
                if k == "volume_abs_err":
                    out["measure/volume_abs_err_median"] = float(np.median(vals))
        return out

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    return {"overall": agg(rows), "per_category": {c: agg(v) for c, v in sorted(by_cat.items())}}


def fmt(v, k):
    if v is None:
        return "–"
    return f"{v:.3f}" if k.startswith(("fscore", "measure")) else f"{v * 1000:.2f}"


def markdown(name, summ):
    lines = [f"# {name}", "", "Chamfer is ×1000 in the unit cube (lower is better); F-score higher is better.", ""]
    cols = ["aligned/cd_l1", "aligned/cd_l2", "aligned/fscore@0.01", "aligned/fscore@0.02", "raw/cd_l1",
            "raw/fscore@0.01", "measure/volume_abs_err"]
    lines.append("| | n | empty | " + " | ".join(cols) + " |")
    lines.append("|---" * (len(cols) + 3) + "|")
    for label, s in [("all", summ["overall"])] + list(summ["per_category"].items()):
        lines.append(f"| {label} | {s['n']} | {s['empty']} | " + " | ".join(fmt(s.get(c), c.split('/')[-1] if c.startswith(('aligned', 'raw')) else c) for c in cols) + " |")
    return "\n".join(lines) + "\n"


STAT_KEYS = ["aligned/cd_l1", "aligned/fscore@0.01", "aligned/fscore@0.02", "raw/cd_l1", "raw/fscore@0.01",
             "measure/width_curve_len_l1", "measure/max_width_over_len_abs_err",
             "measure/volume_abs_err", "measure/width_curve_l1"]


def significance(dirs, n_boot=None):
    """Paired bootstrap CIs and sign-flip p-values: every run against the first (the baseline)."""
    from .stats import N_BOOT, paired_stats
    n_boot = n_boot or N_BOOT
    base = Path(dirs[0]).name
    base_rows = read_json(Path(dirs[0]) / "metrics.json")["rows"]
    lines = ["# Significance", "",
             f"Paired over the test garments both runs scored. 95% bootstrap intervals ({n_boot} resamples, seed 0); "
             "p from a two-sided paired sign-flip test. 'wins' = share of garments where the run beats the baseline. "
             "Medians are shown too: a mean can move on a few garments the baseline got badly wrong.", ""]
    out = {}
    for d in dirs[1:]:
        name = Path(d).name
        rows = read_json(Path(d) / "metrics.json")["rows"]
        lines += [f"## {name} vs {base}", "",
                  f"| metric | n | {base} | {name} | difference | p | wins | median {base} | median {name} | median difference |",
                  "|---" * 10 + "|"]
        out[name] = []
        for k in STAT_KEYS:
            st = paired_stats(base_rows, rows, k, n_boot=n_boot)
            out[name].append(st)
            if "diff" not in st:
                lines.append(f"| {k} | {st['n']} | | | | | | | | |")
                continue
            short = k.split("/")[-1] if k.startswith(("aligned", "raw")) else k
            f = lambda v: fmt(v, short)
            ci = lambda c: f"[{f(c[0])}, {f(c[1])}]"
            lines.append(f"| {k} | {st['n']} | {f(st['mean_a'])} {ci(st['ci_a'])} | {f(st['mean_b'])} {ci(st['ci_b'])} | "
                         f"{f(st['diff'])} {ci(st['ci_diff'])} | {st['p']:.4f} | {st['b_better_frac']:.0%} | "
                         f"{f(st['median_a'])} | {f(st['median_b'])} | {f(st['median_diff'])} {ci(st['ci_median_diff'])} |")
        lines.append("")
    root = Path(dirs[0]).parent
    write_json(root / "significance.json", out)
    (root / "significance.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(f"done: {root / 'significance.md'}")


def seed_table(dirs):
    """Mean ± std over runs that differ only in training seed."""
    from .stats import seed_spread
    summs = [read_json(Path(d) / "metrics.json")["summary"]["overall"] for d in dirs]
    lines = ["# Over training seeds", "", "Runs: " + ", ".join(Path(d).name for d in dirs), "",
             "| metric | mean ± std |", "|---|---|"]
    for k in STAT_KEYS:
        vals = [s[k] for s in summs if s.get(k) is not None]
        if not vals:
            continue
        m, sd = seed_spread(vals)
        short = k.split("/")[-1] if k.startswith(("aligned", "raw")) else k
        lines.append(f"| {k} | {fmt(m, short)} ± {fmt(sd, short)} |")
    out = Path(dirs[0]).parent / "seeds.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(f"done: {out}")


def measures_by_category(dirs):
    """Per garment type: the reference-width ratio error and the length-normalised width error, for the first run
    (the baseline) and the mean of the others (seeds). For each measure: mean, median, max/median (how far one
    garment sticks out), and the spread over seeds of the per-type mean. A measure that generalises across types
    has a max/median near the other types' and a small seed spread in every type."""
    from .stats import seed_spread
    measures = (("ratio", "measure/width_curve_l1"), ("length", "measure/width_curve_len_l1"))
    runs = [(Path(d).name, read_json(Path(d) / "metrics.json")["rows"]) for d in dirs]
    base_name, base_rows = runs[0]
    seeds = runs[1:]

    def by_cat(rows, key):
        out = defaultdict(list)
        for r in rows:
            v = r.get(key)
            if v is not None and np.isfinite(v):
                out[r["category"]].append(float(v))
        return out

    def stats(v):
        v = np.asarray(v, float)
        med = float(np.median(v))
        return {"n": int(len(v)), "mean": float(v.mean()), "median": med,
                "max_over_median": float(v.max() / med) if med > 0 else float("inf")}

    result = {}
    lines = ["# Width measures per garment type", "",
             f"Baseline: {base_name}. Ours: mean over {', '.join(n for n, _ in seeds)}.",
             "max/med = largest garment error over the type's median error (one garment dominating shows as a big "
             "number). seed sd = spread of the type's mean error over the seed runs.", ""]
    for label, key in measures:
        base = by_cat(base_rows, key)
        per_seed = [by_cat(rows, key) for _, rows in seeds]
        cats = sorted(set(base) | set().union(*per_seed))
        lines += [f"## {label} ({key})", "",
                  f"| type | n | {base_name} mean | {base_name} max/med | ours mean | ours median | ours max/med | seed sd |",
                  "|---" * 8 + "|"]
        result[label] = {}
        for c in cats:
            b = stats(base[c]) if base.get(c) else None
            ss = [stats(ps[c]) for ps in per_seed if ps.get(c)]
            if ss:
                m, sd = seed_spread([x["mean"] for x in ss]) if len(ss) > 1 else (ss[0]["mean"], 0.0)
                med = float(np.mean([x["median"] for x in ss]))
                mx = float(np.mean([x["max_over_median"] for x in ss]))
            else:
                m = sd = med = mx = float("nan")
            result[label][c] = {"baseline": b, "ours_mean": m, "ours_median": med, "ours_max_over_median": mx,
                                "seed_sd": sd}
            f = lambda v: "" if v is None or not np.isfinite(v) else f"{v:.3f}"
            g = lambda v: "" if v is None or not np.isfinite(v) else f"{v:.1f}"
            lines.append(f"| {c} | {b['n'] if b else ''} | {f(b and b['mean'])} | {g(b and b['max_over_median'])} | "
                         f"{f(m)} | {f(med)} | {g(mx)} | {f(sd)} |")
        lines.append("")
    root = Path(dirs[0]).parent
    write_json(root / "measures_by_category.json", result)
    (root / "measures_by_category.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(f"done: {root / 'measures_by_category.md'}")
    return result


def compare_runs(dirs):
    runs = [(Path(d).name, read_json(Path(d) / "metrics.json")["summary"]) for d in dirs]
    keys = ["aligned/cd_l1", "aligned/cd_l2", "aligned/fscore@0.01", "aligned/fscore@0.02", "aligned/fscore@0.05",
            "raw/cd_l1", "raw/fscore@0.01", "measure/width_curve_len_l1", "measure/max_width_over_len_abs_err",
            "measure/volume_abs_err", "measure/volume_abs_err_median",
            "measure/hem_over_ref_abs_err", "measure/width_curve_l1"]
    lines = ["# Comparison", "", "Chamfer ×1000 in the unit cube. 'aligned' = best axis rotation + ICP; 'raw' = as generated.", "",
             "| metric | " + " | ".join(n for n, _ in runs) + " |", "|---" * (len(runs) + 1) + "|"]
    for k in keys:
        short = k.split("/")[-1] if k.startswith(("aligned", "raw")) else k
        lines.append(f"| {k} | " + " | ".join(fmt(s["overall"].get(k), short) for _, s in runs) + " |")
    cats = sorted(set().union(*[s["per_category"].keys() for _, s in runs]))
    lines += ["", "Per category, aligned F-score@0.01:", "", "| category | n | " + " | ".join(n for n, _ in runs) + " |",
              "|---" * (len(runs) + 2) + "|"]
    for c in cats:
        n = runs[0][1]["per_category"].get(c, {}).get("n", "")
        lines.append(f"| {c} | {n} | " + " | ".join(fmt(s["per_category"].get(c, {}).get("aligned/fscore@0.01"), "fscore") for _, s in runs) + " |")
    out = Path(dirs[0]).parent / "comparison.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(f"done: {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", help="results/<name> with meshes/ from infer.py")
    ap.add_argument("--compare", nargs="+")
    ap.add_argument("--bootstrap", action="store_true", help="with --compare: CIs and paired tests vs the first run")
    ap.add_argument("--n_boot", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", help="runs that differ only in training seed: mean ± std")
    ap.add_argument("--by-category", nargs="+", dest="by_category",
                    help="baseline run first, then seed runs: width measures per garment type")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    if args.seeds:
        return seed_table(args.seeds)
    if args.by_category:
        return measures_by_category(args.by_category)
    if args.compare:
        compare_runs(args.compare)
        if args.bootstrap:
            significance(args.compare, args.n_boot)
        return
    cfg = load_yaml(args.config)
    prepared = prepared_dir(cfg)
    pred_dir = Path(args.pred)
    uids = load_split(prepared, args.split)[: args.limit]
    tasks = [{"uid": u, "pred": str(pred_dir / "meshes" / f"{u}.ply"), "prepared": str(prepared)} for u in uids]
    workers = args.workers or max(1, n_cpus() - 1)
    with get_context("spawn").Pool(workers) as pool:
        rows = list(pool.imap(score_one, tasks, chunksize=2))
    summ = summarize(rows)
    write_json(pred_dir / "metrics.json", {"summary": summ, "rows": rows})
    md = markdown(pred_dir.name, summ)
    (pred_dir / "summary.md").write_text(md)
    print(md)
    o = summ["overall"]
    log(f"done: {pred_dir.name}: aligned CD-L1 {fmt(o['aligned/cd_l1'], 'cd')}, F@0.01 {fmt(o['aligned/fscore@0.01'], 'fscore')}, "
        f"{o['empty']} empty of {o['n']}")


if __name__ == "__main__":
    main()
