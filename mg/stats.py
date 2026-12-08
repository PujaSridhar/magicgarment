"""Error bars and a significance test for comparing two runs on the same test garments.

    python -m mg.evaluate --compare results/zeroshot results/lora_main --bootstrap   # -> results/significance.md

Both runs are scored on the same garments, so the comparison is paired: for each garment we take
(run B - run A), then
  - a 95% bootstrap confidence interval on the mean of each run and on the mean difference
    (garments resampled with replacement, 10,000 times, fixed seed so the numbers repeat), and
  - a two-sided paired sign-flip permutation test on the mean difference (no normality assumption).
Garments missing from either run are left out (n says how many are left); an empty
prediction counts as F = 0, as in the summary, and is left out of the other metrics. Numpy only.
"""

from __future__ import annotations

import numpy as np

N_BOOT = 10_000
LOWER_IS_BETTER = ("cd_l1", "cd_l2", "abs_err", "width_curve", "_err")


def lower_is_better(key: str) -> bool:
    return any(s in key for s in LOWER_IS_BETTER)


def row_value(r: dict, key: str):
    """A garment's value; an empty prediction counts as F = 0 (as in the summary) and is left out otherwise."""
    if r.get("empty"):
        return 0.0 if "fscore" in key else None
    return r.get(key)


def paired_values(rows_a: list[dict], rows_b: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Values of `key` for garments present (and finite) in both runs, matched by uid."""
    b = {r["uid"]: row_value(r, key) for r in rows_b}
    xa, xb = [], []
    for r in rows_a:
        va, vb = row_value(r, key), b.get(r["uid"])
        if va is None or vb is None:
            continue
        va, vb = float(va), float(vb)
        if np.isfinite(va) and np.isfinite(vb):
            xa.append(va)
            xb.append(vb)
    return np.asarray(xa), np.asarray(xb)


def bootstrap_ci(x: np.ndarray, n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95,
                 stat=np.mean) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = stat(x[idx], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def sign_flip_p(d: np.ndarray, n_perm: int = N_BOOT, seed: int = 0) -> float:
    """Two-sided p-value for mean(d) = 0 under random sign flips of the paired differences."""
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))


def paired_stats(rows_a: list[dict], rows_b: list[dict], key: str, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    xa, xb = paired_values(rows_a, rows_b, key)
    if len(xa) < 2:
        return {"key": key, "n": int(len(xa))}
    d = xb - xa
    better = -d if lower_is_better(key) else d
    return {
        "key": key, "n": int(len(xa)),
        "mean_a": float(xa.mean()), "ci_a": bootstrap_ci(xa, n_boot, seed),
        "mean_b": float(xb.mean()), "ci_b": bootstrap_ci(xb, n_boot, seed),
        "diff": float(d.mean()), "ci_diff": bootstrap_ci(d, n_boot, seed),
        "p": sign_flip_p(d, n_boot, seed),
        # medians: the mean of a heavy-tailed error can move on a handful of garments
        "median_a": float(np.median(xa)), "median_b": float(np.median(xb)),
        "median_diff": float(np.median(d)), "ci_median_diff": bootstrap_ci(d, n_boot, seed, stat=np.median),
        "b_better_frac": float(np.mean(better > 0)),   # share of garments where B beats A
    }


def seed_spread(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation over training seeds (for 'mean ± std over 3 seeds')."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
