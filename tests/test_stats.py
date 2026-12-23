"""CPU checks for the paired bootstrap and the significance report."""

import json

import numpy as np

from mg import evaluate
from mg.stats import bootstrap_ci, paired_stats, paired_values, seed_spread, sign_flip_p


def _rows(vals, key="aligned/fscore@0.01", empty=()):
    return [{"uid": f"g{i}", "category": "skirt", key: v, **({"empty": True} if i in empty else {})}
            for i, v in enumerate(vals)]


def test_ci_covers_mean_and_repeats():
    x = np.random.default_rng(1).normal(0.5, 0.1, 150)
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi and hi - lo < 0.05
    assert (lo, hi) == bootstrap_ci(x)          # fixed seed: same numbers every time


def test_sign_flip_detects_shift_and_not_noise():
    rng = np.random.default_rng(2)
    assert sign_flip_p(rng.normal(0.05, 0.05, 150)) < 0.001
    assert sign_flip_p(rng.normal(0.0, 0.05, 150)) > 0.01


def test_pairing_matches_uids_and_counts_empty_as_zero_f():
    a = _rows([0.5, 0.6, 0.7])
    b = list(reversed(_rows([0.9, 0.9, 0.9], empty=(2,))))
    xa, xb = paired_values(a, b, "aligned/fscore@0.01")
    assert xa.tolist() == [0.5, 0.6, 0.7] and xb.tolist() == [0.9, 0.9, 0.0]
    # Chamfer of an empty prediction is left out, not zero
    ca = _rows([0.01, 0.02, 0.03], key="aligned/cd_l1")
    cb = _rows([0.01, 0.01, 0.01], key="aligned/cd_l1", empty=(0,))
    xa, xb = paired_values(ca, cb, "aligned/cd_l1")
    assert len(xa) == 2


def test_direction_of_wins():
    a = _rows([0.02] * 10, key="aligned/cd_l1")
    b = _rows([0.01] * 9 + [0.03], key="aligned/cd_l1")
    st = paired_stats(a, b, "aligned/cd_l1", n_boot=500)
    assert abs(st["b_better_frac"] - 0.9) < 1e-9 and st["diff"] < 0
    assert st["median_diff"] == -0.01 and st["ci_median_diff"][1] <= 0


def test_mean_moves_on_outliers_but_median_does_not():
    # a baseline that fails badly on 5 of 100 garments, and a run that fixes those but is a bit worse elsewhere
    a = _rows([0.10] * 95 + [2.0] * 5, key="measure/width_curve_l1")
    b = _rows([0.11] * 95 + [0.10] * 5, key="measure/width_curve_l1")
    st = paired_stats(a, b, "measure/width_curve_l1", n_boot=500)
    assert st["diff"] < 0 and st["median_diff"] > 0 and st["b_better_frac"] == 0.05


def test_seed_spread():
    m, sd = seed_spread([1.0, 2.0, 3.0])
    assert m == 2.0 and abs(sd - 1.0) < 1e-12


def test_compare_with_bootstrap_writes_report(tmp_path):
    rng = np.random.default_rng(3)
    for name, shift in [("zeroshot", 0.0), ("lora_main", 0.05)]:
        rows = []
        for i in range(40):
            r = {"uid": f"g{i}", "category": "skirt" if i % 2 else "dress"}
            for tag in ("raw", "aligned"):
                r.update({f"{tag}/cd_l1": 0.012 - shift / 10 + rng.normal(0, 0.001), f"{tag}/cd_l2": 0.001,
                          f"{tag}/fscore@0.01": 0.6 + shift + rng.normal(0, 0.02),
                          f"{tag}/fscore@0.02": 0.8, f"{tag}/fscore@0.05": 0.95})
            r["measure/volume_abs_err"] = 0.1
            r["measure/width_curve_l1"] = 0.1
            rows.append(r)
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"summary": evaluate.summarize(rows), "rows": rows}))
    evaluate.main(["--compare", str(tmp_path / "zeroshot"), str(tmp_path / "lora_main"), "--bootstrap", "--n_boot", "500"])
    md = (tmp_path / "significance.md").read_text()
    assert "lora_main vs zeroshot" in md and "aligned/fscore@0.01" in md
    sig = json.loads((tmp_path / "significance.json").read_text())
    f = next(s for s in sig["lora_main"] if s["key"] == "aligned/fscore@0.01")
    assert f["p"] < 0.01 and f["ci_diff"][0] > 0
    evaluate.main(["--seeds", str(tmp_path / "zeroshot"), str(tmp_path / "lora_main")])
    assert "±" in (tmp_path / "seeds.md").read_text()


def test_length_curve_survives_a_strap_thin_reference():
    """A halter top's narrowest torso band is a strap: the width-over-reference curve explodes, the length one doesn't."""
    from mg.shape_profile import compare, measures_from_profile, profile
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 200_000)
    half = np.where((y > 0.45) & (y < 0.5), 0.004, 0.25)   # a thin strap across the waist band
    x = rng.uniform(-1, 1, y.size) * half
    z = rng.uniform(-0.05, 0.05, y.size)
    gt = profile(np.c_[x, y, z], "top").measures
    pred = profile(np.c_[x * 1.05, y, z], "top").measures   # 5% wider everywhere
    err = compare(pred, gt)
    assert err["width_curve_len_l1"] < 0.05


def test_by_category_flags_a_type_with_one_outlier(tmp_path):
    def run(name, ratio_vals, len_vals):
        rows = [{"uid": f"g{i}", "category": "halter_dress" if i < 4 else "skirt",
                 "measure/width_curve_l1": r, "measure/width_curve_len_l1": l}
                for i, (r, l) in enumerate(zip(ratio_vals, len_vals))]
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"summary": {}, "rows": rows}))
        return str(d)
    ratio = [0.1, 0.1, 0.1, 20.0, 0.1, 0.1, 0.1, 0.1]     # one strap-thin halter blows up the ratio
    length = [0.03] * 8
    dirs = [run("zs", ratio, length), run("s0", ratio, length), run("s1", [0.1] * 8, length)]
    res = evaluate.measures_by_category(dirs)
    assert res["ratio"]["halter_dress"]["baseline"]["max_over_median"] > 100
    assert res["length"]["halter_dress"]["baseline"]["max_over_median"] == 1.0
    assert res["ratio"]["halter_dress"]["seed_sd"] > 1 and res["length"]["skirt"]["seed_sd"] == 0.0
    assert (tmp_path / "measures_by_category.md").exists()
