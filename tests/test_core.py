"""Fast checks of the CPU parts. Run: python -m pytest -q tests"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from synth import frustum, make_dataset, shirt  # noqa: E402

from mg import geometry as geo  # noqa: E402
from mg.shape_profile import compare, kind_for_category, profile  # noqa: E402


def _pts(mesh, n=60_000):
    return geo.surface_points(mesh, n, seed=0)[0]


def test_chamfer_identity_and_shift():
    p = _pts(frustum(0.3, 0.6, 1.0))
    m = geo.chamfer_fscore(p, p)
    assert m["cd_l1"] == 0 and m["fscore@0.01"] == 1.0
    far = geo.chamfer_fscore(p + np.array([0.5, 0, 0]), p)
    assert far["cd_l1"] > 0.1 and far["fscore@0.01"] < 0.2


def test_align_undoes_axis_rotation():
    mesh = shirt()
    gt = _pts(mesh)
    R = geo.ROTATIONS[7]
    pred = gt @ R.T * 3.0 + 1.0                     # rotated, scaled, moved
    raw = geo.chamfer_fscore(geo.align(pred, gt, "none"), geo.unit_cube(gt))
    fixed = geo.chamfer_fscore(geo.align(pred, gt, "rot24+icp"), geo.unit_cube(gt))
    assert fixed["fscore@0.01"] > 0.95 and fixed["cd_l1"] < raw["cd_l1"]


def test_volume_orders_skirts():
    a_line = profile(_pts(frustum(0.35, 0.8, 0.8)), "bottom").measures
    straight = profile(_pts(frustum(0.35, 0.37, 0.8)), "bottom").measures
    assert a_line["volume"] > 1.8 > 1.2 > straight["volume"] > 0.9
    errs = compare(a_line, straight)
    assert errs["volume_abs_err"] > 0.5


def test_volume_is_scale_free_and_shirt_ignores_sleeves():
    p = _pts(shirt(1.0))
    v1 = profile(p, "top").measures["volume"]
    v2 = profile(p * 2.7, "top").measures["volume"]
    assert abs(v1 - v2) < 0.02
    assert 0.9 < v1 < 1.3        # torso is a near-straight tube; sleeves must not count as width


def test_kinds_from_names():
    assert kind_for_category("A_Line_Skirt") == "bottom"
    assert kind_for_category("Wide_Leg_Trousers") == "bottom"
    assert kind_for_category("Shirt_Dress") == "dress"
    assert kind_for_category("T_Shirt") == "top"
    assert kind_for_category("Down_Jacket") == "outer"
    assert kind_for_category("Shirt_Dress", {"Shirt_Dress": "top"}) == "top"


def test_thin_shell_wraps_the_surface():
    m = frustum(0.3, 0.5, 0.8)
    from trimesh import Trimesh

    v, _, _ = geo.normalize(np.asarray(m.vertices), geo.CANON_HALF)
    m = Trimesh(v, m.faces, process=False)
    shell = geo.thin_shell(m, grid=128, dense_points=300_000)
    sp = _pts(shell, 40_000)
    d = geo.cKDTree(_pts(m, 200_000)).query(sp)[0]
    eps = geo.SHELL_EPS_UNIT * 2 * geo.CANON_HALF
    assert np.percentile(d, 95) < 2.5 * eps            # shell hugs the surface
    npz = geo.shell_surface_npz(shell, n=4096)
    assert npz["random_surface"].shape == (4096, 6) and npz["random_surface"].dtype == np.float16


def test_fps_torch_matches_greedy():
    from mg.hy3d import fps_torch

    torch.manual_seed(0)
    x = torch.randn(2 * 500, 3)
    batch = torch.arange(2).repeat_interleave(500)
    idx = fps_torch(x, batch, ratio=0.1, random_start=False)
    assert idx.shape == (100,)
    # cloud 0: greedy farthest point sampling by hand
    p = x[:500].numpy()
    sel = [0]
    d = np.linalg.norm(p - p[0], axis=1) ** 2
    for _ in range(49):
        j = int(d.argmax())
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(p - p[j], axis=1) ** 2)
    assert idx[:50].tolist() == sel
    assert (idx[50:] >= 500).all()


def test_surface_tensor_layout():
    from mg.hy3d import surface_tensor

    rs = np.random.default_rng(0)
    npz = {"random_surface": rs.normal(size=(1000, 6)).astype(np.float16),
           "sharp_surface": rs.normal(size=(1000, 6)).astype(np.float16)}
    s = surface_tensor(npz, {"pc_size": 300, "pc_sharpedge_size": 100, "point_feats": 4}, rs)
    assert s.shape == (400, 7)
    assert torch.allclose(s[:, 3:6].norm(dim=1), torch.ones(400), atol=1e-3)
    assert (s[:300, 6] == 0).all() and (s[300:, 6] == 1).all()


def test_flow_matching_loss_and_schedule():
    from mg.train import DEFAULTS, lr_at

    cfg = dict(DEFAULTS, lr=1e-4, warmup_steps=10, max_steps=110, min_lr_ratio=0.1)
    assert lr_at(0, cfg) == pytest.approx(1e-5)
    assert lr_at(9, cfg) == pytest.approx(1e-4)
    assert lr_at(110, cfg) == pytest.approx(1e-5)
    assert lr_at(60, cfg) == pytest.approx(0.55e-4)


def test_unpack_refuses_escaping_members(tmp_path):
    import zipfile

    from mg.unpack import _safe_target

    with pytest.raises(ValueError):
        _safe_target(tmp_path, "../evil.txt")
    assert _safe_target(tmp_path, "a/b.obj").name == "b.obj"
    z = tmp_path / "dl" / "part1.zip"
    z.parent.mkdir()
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("Skirt/g1/mesh.obj", "v 0 0 0\n")
    from mg import unpack

    import io

    sys.stdin = io.StringIO("\n")
    unpack.main([str(tmp_path / "dl"), str(tmp_path / "raw")])
    assert (tmp_path / "raw" / "part1" / "Skirt" / "g1" / "mesh.obj").exists()


@pytest.mark.parametrize("layout", ["garment-first", "modality-first"])
def test_discover_layouts(tmp_path, layout):
    from mg.layout import discover

    made = make_dataset(tmp_path, per_category=2, layout=layout)
    garments, report = discover(tmp_path)
    assert {g.uid: g.category for g in garments} == made
    assert all(len(g.images) == 3 for g in garments)
