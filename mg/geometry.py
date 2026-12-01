"""Mesh normalisation, the thin watertight shell the Hunyuan3D VAE needs, surface sampling, and the shape metrics.

Garments are open, thin surfaces. Hunyuan3D's shape VAE encodes a closed surface, so each garment becomes a thin
closed shell around its own surface: the eps-level set of its unsigned distance field. This is the same idea as
Hunyuan3D-2.1's own preprocessing (marching cubes on eps - |d| on a 256^3 grid, eps = 2/256 of the unit box). Two
things differ here:

* the unsigned distance comes from a k-d tree over a dense surface sample rather than an exact point-to-triangle
  query, which is much faster on 600k-face garments and accurate to well under eps;
* the shell is put in the centred cube [-0.98, 0.98]^3, the frame Hunyuan3D's own surface loader feeds its VAE
  (hy3dshape/surface_loaders.py, normalize_mesh), not the [0, 1] box its training tool writes.
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import trimesh
from scipy.spatial import cKDTree

CANON_HALF = 0.98            # garments live in [-0.98, 0.98]^3, longest side touching
SHELL_GRID = 256
SHELL_EPS_UNIT = 2.0 / 256   # Hunyuan3D's eps, in a box of side 1
KD_WORKERS = int(os.environ.get("MG_KD_WORKERS", "-1"))   # 1 inside multiprocessing workers


# ---------------------------------------------------------------------------------------------- frames
_UP_TO_Y = {
    "y": np.eye(3),
    "z": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),     # z-up -> y-up (front -y -> +z)
    "-z": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "x": np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float),
    "-y": np.diag([1.0, -1.0, -1.0]),
}


def to_y_up(vertices: np.ndarray, up_axis: str = "y") -> np.ndarray:
    if up_axis not in _UP_TO_Y:
        raise ValueError(f"up_axis must be one of {sorted(_UP_TO_Y)}, got {up_axis!r}")
    return vertices @ _UP_TO_Y[up_axis].T


def normalize(vertices: np.ndarray, half: float = CANON_HALF):
    """Centre the bounding box at the origin and scale the longest side to 2*half. Returns (v, center, scale)
    with v = (vertices - center) * scale."""
    lo, hi = vertices.min(0), vertices.max(0)
    center = (lo + hi) / 2
    scale = 2 * half / max(float((hi - lo).max()), 1e-12)
    return (vertices - center) * scale, center, scale


def load_mesh(path, up_axis: str = "y", max_faces: int | None = None) -> trimesh.Trimesh:
    """Load any trimesh-readable mesh (scenes are flattened), put it y-up and in the canonical cube."""
    m = trimesh.load(path, force="mesh", process=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"{path}: no triangle mesh found")
    v = to_y_up(np.asarray(m.vertices, float), up_axis)
    v, _, _ = normalize(v)
    m = trimesh.Trimesh(v, np.asarray(m.faces), process=False)
    m.remove_unreferenced_vertices()
    if max_faces and len(m.faces) > max_faces:
        m = decimate(m, max_faces)
    return m


def decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Quadric decimation if a backend is available; otherwise the mesh unchanged (only used to save space)."""
    try:
        return mesh.simplify_quadric_decimation(face_count=target_faces)
    except Exception:
        pass
    try:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces), preservetopology=True)
        out = ms.current_mesh()
        return trimesh.Trimesh(out.vertex_matrix(), out.face_matrix(), process=False)
    except Exception:
        return mesh


# ---------------------------------------------------------------------------------------------- shell
def surface_points(mesh: trimesh.Trimesh, n: int, seed: int | None = None):
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts), np.asarray(mesh.face_normals[fidx])


def thin_shell(mesh: trimesh.Trimesh, grid: int = SHELL_GRID, eps_unit: float = SHELL_EPS_UNIT,
               dense_points: int = 2_000_000, seed: int = 0) -> trimesh.Trimesh:
    """Closed shell around an open surface: marching cubes of eps - udf on a grid over the padded bounding box.

    eps is Hunyuan3D's 2/256 of the unit box, scaled to this mesh's longest side. The k-d tree query is capped at
    2*eps, so only the narrow band near the surface costs anything."""
    from skimage import measure

    v = np.asarray(mesh.vertices)
    lo, hi = v.min(0), v.max(0)
    side = float((hi - lo).max())
    eps = eps_unit * side * 1.01
    pad = 0.05 * (hi - lo) + 2 * eps
    lo, hi = lo - pad, hi + pad
    axes = [np.linspace(lo[i], hi[i], grid) for i in range(3)]
    spacing = np.array([a[1] - a[0] for a in axes])
    pts, _ = surface_points(mesh, dense_points, seed=seed)
    tree = cKDTree(pts)
    # only grid points in a narrow band around the surface can be inside the shell: find them from the voxels
    # the dense samples fall in, grown by the band width, and query just those (a few % of the grid)
    from scipy import ndimage

    vox = np.clip(np.floor((pts - lo) / spacing).astype(np.int64), 0, grid - 1)
    occ = np.zeros((grid, grid, grid), bool)
    occ[vox[:, 0], vox[:, 1], vox[:, 2]] = True
    r = int(np.ceil(2 * eps / spacing.min())) + 1
    band = ndimage.binary_dilation(occ, structure=ndimage.generate_binary_structure(3, 3), iterations=r)
    ii = np.nonzero(band)
    q = np.stack([axes[0][ii[0]], axes[1][ii[1]], axes[2][ii[2]]], 1)
    d_band, _ = tree.query(q, k=1, distance_upper_bound=2 * eps, workers=KD_WORKERS)
    d = np.full((grid, grid, grid), 2 * eps)
    d[ii] = np.where(np.isfinite(d_band), d_band, 2 * eps)
    field = (eps - d).astype(np.float32)
    if field.max() <= 0:
        raise ValueError("shell is empty: the surface is thinner than the grid can resolve")
    verts, faces, _, _ = measure.marching_cubes(field, level=0.0, spacing=tuple(spacing))
    verts = verts + lo
    shell = trimesh.Trimesh(verts, faces[:, ::-1], process=True)   # outward-facing normals
    return shell


def sharp_surface_points(mesh: trimesh.Trimesh, n: int, angle_cos: float = 0.985, rng=None):
    """Points on edges where the surface bends sharply (both end vertices have a face whose normal departs from the
    vertex normal by more than acos(angle_cos)). Falls back to uniform samples if there are none."""
    rng = np.random.default_rng() if rng is None else rng
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    FN, VN = np.asarray(mesh.face_normals), np.asarray(mesh.vertex_normals)
    vmin = np.ones(len(V))
    for c in range(3):
        np.minimum.at(vmin, F[:, c], np.einsum("ij,ij->i", VN[F[:, c]], FN))
    sharp = vmin < angle_cos
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    keep = sharp[a] & sharp[b]
    a, b = a[keep], b[keep]
    if a.size == 0:
        return surface_points(mesh, n)
    w = np.linalg.norm(V[b] - V[a], axis=1)
    if w.sum() <= 0:
        return surface_points(mesh, n)
    idx = rng.choice(len(a), size=n, p=w / w.sum())
    t = rng.random((n, 1))
    pts = t * V[a[idx]] + (1 - t) * V[b[idx]]
    nrm = t * VN[a[idx]] + (1 - t) * VN[b[idx]]
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    return pts, nrm


def shell_surface_npz(shell: trimesh.Trimesh, n: int = 124_928, seed: int = 0) -> dict:
    """The arrays Hunyuan3D's training data uses: random_surface and sharp_surface, (N, 6) xyz+normal, float16."""
    rng = np.random.default_rng(seed)
    p, nrm = surface_points(shell, n, seed=seed)
    sp, snrm = sharp_surface_points(shell, n, rng=rng)
    return {
        "random_surface": np.concatenate([p, nrm], 1).astype(np.float16),
        "sharp_surface": np.concatenate([sp, snrm], 1).astype(np.float16),
    }


# ---------------------------------------------------------------------------------------------- metrics
def unit_cube(points: np.ndarray) -> np.ndarray:
    """Centre the bounding box and scale the longest side to 1: the frame metrics are reported in."""
    lo, hi = points.min(0), points.max(0)
    return (points - (lo + hi) / 2) / max(float((hi - lo).max()), 1e-12)


def chamfer_fscore(pred: np.ndarray, gt: np.ndarray, thresholds=(0.01, 0.02, 0.05)) -> dict:
    """Symmetric Chamfer and F-scores between two point clouds already in the same frame.

    cd_l1 is the mean of the two directed mean nearest-neighbour distances; cd_l2 the same with squared
    distances. F-score@t is the harmonic mean of precision (pred points within t of gt) and recall."""
    d_pg, _ = cKDTree(gt).query(pred, k=1, workers=KD_WORKERS)
    d_gp, _ = cKDTree(pred).query(gt, k=1, workers=KD_WORKERS)
    out = {
        "cd_l1": 0.5 * (d_pg.mean() + d_gp.mean()),
        "cd_l2": 0.5 * ((d_pg ** 2).mean() + (d_gp ** 2).mean()),
    }
    for t in thresholds:
        p, r = (d_pg < t).mean(), (d_gp < t).mean()
        out[f"fscore@{t}"] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {k: float(v) for k, v in out.items()}


def _rotations24() -> list[np.ndarray]:
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                m[i, j] = s
            if np.linalg.det(m) > 0:
                mats.append(m)
    return mats


ROTATIONS = _rotations24()


def icp(src: np.ndarray, dst: np.ndarray, iters: int = 30, tol: float = 1e-6):
    """Rigid point-to-point ICP (no scale). Returns (R, t) with src @ R.T + t ~ dst."""
    tree = cKDTree(dst)
    R, t = np.eye(3), np.zeros(3)
    prev = np.inf
    cur = src.copy()
    for _ in range(iters):
        d, idx = tree.query(cur, k=1, workers=KD_WORKERS)
        m = dst[idx]
        mu_s, mu_d = cur.mean(0), m.mean(0)
        H = (cur - mu_s).T @ (m - mu_d)
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        dR = Vt.T @ D @ U.T
        dt = mu_d - mu_s @ dR.T
        cur = cur @ dR.T + dt
        R, t = dR @ R, dR @ t + dt
        err = d.mean()
        if abs(prev - err) < tol:
            break
        prev = err
    return R, t


def align(pred: np.ndarray, gt: np.ndarray, mode: str = "icp", n_fit: int = 20_000, seed: int = 0) -> np.ndarray:
    """Put pred in gt's frame (both are first put in the unit cube).

    mode "none": unit cube only. "icp": also ICP from the identity. "rot24+icp": try all 24 axis-aligned
    rotations, keep the best after a short ICP, then refine. Use rot24+icp for models that may come out in another
    canonical orientation (zero-shot); the fine-tuned model is trained in the ground-truth frame, so "icp" (or
    "none") measures it more strictly."""
    pred, gt = unit_cube(pred), unit_cube(gt)
    if mode == "none":
        return pred
    rng = np.random.default_rng(seed)
    ps = pred[rng.choice(len(pred), min(n_fit, len(pred)), replace=False)]
    gs = gt[rng.choice(len(gt), min(n_fit, len(gt)), replace=False)]
    cands = ROTATIONS if mode == "rot24+icp" else [np.eye(3)]
    best = None
    for R0 in cands:
        p0 = unit_cube(ps @ R0.T)
        R, t = icp(p0, gs, iters=10 if len(cands) > 1 else 30)
        d, _ = cKDTree(gs).query(p0 @ R.T + t, k=1)
        score = d.mean()
        if best is None or score < best[0]:
            best = (score, R0, R, t)
    _, R0, R, t = best
    p = unit_cube(pred @ R0.T)
    p = p @ R.T + t
    if len(cands) > 1:   # refine the winner properly
        R2, t2 = icp(p[rng.choice(len(p), min(n_fit, len(p)), replace=False)], gs, iters=30)
        p = p @ R2.T + t2
    return p
