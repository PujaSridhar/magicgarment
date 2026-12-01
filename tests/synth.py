"""Tiny fake MagicGarment-like folders for the tests: open garment surfaces plus RGBA 'renders'."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def frustum(r_top: float, r_bot: float, length: float, n_theta: int = 64, n_y: int = 24) -> trimesh.Trimesh:
    """An open tube from y=0 (top) to y=-length whose radius goes r_top -> r_bot: a skirt or a straight tube."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    ys = np.linspace(0, -length, n_y)
    verts = []
    for j, y in enumerate(ys):
        r = r_top + (r_bot - r_top) * j / (n_y - 1)
        verts += [[r * np.cos(t), y, 0.6 * r * np.sin(t)] for t in th]
    faces = []
    for j in range(n_y - 1):
        for i in range(n_theta):
            a, b = j * n_theta + i, j * n_theta + (i + 1) % n_theta
            c, d = a + n_theta, b + n_theta
            faces += [[a, c, b], [b, c, d]]
    return trimesh.Trimesh(np.array(verts), np.array(faces), process=False)


def shirt(width: float = 1.0, length: float = 1.4) -> trimesh.Trimesh:
    body = frustum(width / 2, width / 2 * 1.05, length)
    sleeve_l = frustum(0.15, 0.13, 0.6)
    sleeve_l.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.5, [0, 0, 1]))
    sleeve_l.apply_translation([-width / 2 - 0.02, -0.12, 0])
    sleeve_r = sleeve_l.copy()
    sleeve_r.apply_transform(trimesh.transformations.reflection_matrix([0, 0, 0], [1, 0, 0]))
    return trimesh.util.concatenate([body, sleeve_l, sleeve_r])


def render_rgba(mesh: trimesh.Trimesh, size: int = 256, angle: float = 0.0) -> np.ndarray:
    """A flat-shaded silhouette 'render' from the front, rotated about y by angle: enough for the pipeline code."""
    v = np.asarray(mesh.vertices) @ trimesh.transformations.rotation_matrix(angle, [0, 1, 0])[:3, :3].T
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    s = 0.8 * size / (hi - lo).max()
    img = np.zeros((size, size, 4), np.uint8)
    import cv2

    for f in np.asarray(mesh.faces):
        p = ((v[f, :2] - (lo + hi) / 2) * s + size / 2)
        p[:, 1] = size - p[:, 1]
        cv2.fillConvexPoly(img, p.astype(np.int32), (90, 60, 200, 255))
    return img


def make_dataset(root: Path, per_category: int = 4, layout: str = "garment-first", seed: int = 0) -> dict:
    import cv2

    rng = np.random.default_rng(seed)
    cats = {"A_Line_Skirt": "skirt", "Straight_Skirt": "tube", "T_Shirt": "shirt"}
    made = {}
    for cat, kind in cats.items():
        for i in range(per_category):
            gid = f"{cat.lower()}_{i:03d}"
            if kind == "skirt":
                m = frustum(0.35, 0.35 * rng.uniform(1.8, 2.4), rng.uniform(0.6, 1.0))
            elif kind == "tube":
                m = frustum(0.35, 0.35 * rng.uniform(1.0, 1.1), rng.uniform(0.6, 1.0))
            else:
                m = shirt(rng.uniform(0.9, 1.1))
            if layout == "garment-first":
                gdir = root / cat / gid
                (gdir / "rgb").mkdir(parents=True, exist_ok=True)
                (gdir / "normal").mkdir(parents=True, exist_ok=True)
                m.export(gdir / "mesh.obj")
                for k in range(3):
                    cv2.imwrite(str(gdir / "rgb" / f"{k:03d}.png"), render_rgba(m, angle=k * np.pi / 2))
                    cv2.imwrite(str(gdir / "normal" / f"{k:03d}.png"), np.zeros((8, 8, 3), np.uint8))
            else:
                (root / "mesh" / cat).mkdir(parents=True, exist_ok=True)
                m.export(root / "mesh" / cat / f"{gid}.obj")
                (root / "rgb" / cat / gid).mkdir(parents=True, exist_ok=True)
                for k in range(3):
                    cv2.imwrite(str(root / "rgb" / cat / gid / f"{k:03d}.png"), render_rgba(m, angle=k * np.pi / 2))
            made[gid] = cat
    return made
