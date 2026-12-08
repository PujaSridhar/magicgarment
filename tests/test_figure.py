"""CPU checks for the figure's garment picks and point renderer (numpy only)."""

import numpy as np

from mg.figure import KEY, pick, render_points


def _rows(errs, cats):
    return [{"uid": f"g{i}", "category": c, KEY: e, "aligned/fscore@0.01": 0.5} for i, (e, c) in enumerate(zip(errs, cats))]


def test_pick_covers_fixed_typical_worse_one_per_type():
    cats = [f"t{i}" for i in range(10)]
    a = _rows([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.8], cats)
    b = _rows([0.1, 0.11, 0.12, 0.1, 0.1, 0.1, 0.1, 0.1, 0.4, 0.1], cats)
    got = pick(a, b)
    reasons = [g["reason"].split(":")[0] for g in got]
    assert reasons == ["fixed", "fixed", "typical", "typical", "worse"]
    assert {g["uid"] for g in got if g["reason"].startswith("fixed")} == {"g0", "g9"}
    assert got[-1]["uid"] == "g8"
    assert len({g["category"] for g in got}) == len(got)


def test_render_draws_a_shaded_shape_on_white():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(20000, 3))
    p = 0.4 * p / np.linalg.norm(p, axis=1, keepdims=True)   # a sphere in the unit cube
    img = render_points(p, size=128)
    assert img.shape == (128, 128, 3) and img.dtype == np.uint8
    assert (img[0, 0] == 255).all()                           # background corner
    centre = img[54:74, 54:74].reshape(-1, 3)
    assert (centre < 250).all() and centre.std() < 40          # filled, smoothly shaded
