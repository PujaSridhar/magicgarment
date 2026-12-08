"""Scale-free silhouette measures from a 3D garment, in the shape Silhouette uses.

Silhouette defines a garment's volume as garment width / body width in the garment's own zone
(src/silhouette/vision/volume.py). A standalone 3D garment has no body, so here the body width is stood in
for by the part of the garment that sits on the body:

* bottoms (skirts, trousers, shorts): the waistband, the top 8% of the garment's length;
* tops, outerwear and the upper part of dresses: the narrowest torso width between 25% and 60% of the length
  (the waist), measured on the torso only, with the sleeves cut away;
* dresses and jumpsuits: both of the above, one for each zone.

That stand-in assumes the waistband or waist fits the body. It is the assumption the real-photo test set is
there to check.

Everything is a ratio of lengths on the same garment, so it survives any rescaling: the metrics agree between
a ground-truth mesh normalised to a unit cube and a predicted mesh at whatever scale the model produced.

Frame: y is up, x runs left to right across the garment's front, z points out of the front. `prepare.py` puts
the ground truth in this frame, and the model is trained to produce it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

N_BANDS = 40
KINDS = ("top", "outer", "bottom", "dress", "jumpsuit")

# Category name -> kind. First match wins; matched against the lower-cased category name.
# configs/categories.yaml can override this per category.
DEFAULT_KIND_RULES: list[tuple[str, str]] = [
    (r"jumpsuit|romper|overall|playsuit|bodysuit|piece_set", "jumpsuit"),  # a two- or three-piece set: top and bottom
    (r"dress|gown|robe|qipao|cheongsam|hanfu", "dress"),
    (r"skirt|pant|trouser|short|jean|legging|culotte|bottom", "bottom"),
    (r"coat|jacket|blazer|parka|cardigan|outer|vest|waistcoat|cape|poncho|hood", "outer"),
]


def kind_for_category(category: str, overrides: dict[str, str] | None = None) -> str:
    if overrides and category in overrides:
        return overrides[category]
    name = category.lower()
    for pattern, kind in DEFAULT_KIND_RULES:
        if re.search(pattern, name):
            return kind
    return "top"


@dataclass
class Profile:
    kind: str
    length: float                      # in the mesh's own units; not scale-free, kept for debugging
    widths: np.ndarray                 # full x-extent per band, top to bottom
    torso_widths: np.ndarray           # x-extent of the central piece per band (sleeves and gaps cut away)
    depths: np.ndarray                 # z-extent per band
    valid: np.ndarray                  # band has enough points
    measures: dict = field(default_factory=dict)


def _band_index(y: np.ndarray, top: float, length: float, n: int) -> np.ndarray:
    t = (top - y) / max(length, 1e-9)                     # 0 at the top, 1 at the hem
    return np.clip((t * n).astype(int), 0, n - 1)


def _robust_extent(v: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> float:
    if v.size < 4:
        return float("nan")
    a, b = np.percentile(v, [lo, hi])
    return float(b - a)


def _central_piece(x: np.ndarray, center: float, gap: float) -> np.ndarray:
    """The run of x values (sorted, split wherever two neighbours are more than `gap` apart) that contains
    `center`, or the run nearest to it. Cuts hanging sleeves off a torso band."""
    xs = np.sort(x)
    cuts = np.where(np.diff(xs) > gap)[0]
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts, xs.size - 1]
    best, best_d = 0, np.inf
    for i, (s, e) in enumerate(zip(starts, ends)):
        lo, hi = xs[s], xs[e]
        d = 0.0 if lo <= center <= hi else min(abs(center - lo), abs(center - hi))
        if d < best_d:
            best, best_d = i, d
    return xs[starts[best]: ends[best] + 1]


def profile(points: np.ndarray, kind: str, n_bands: int = N_BANDS, min_pts: int = 30) -> Profile:
    """Width/depth profile of a garment point cloud (N, 3) in the y-up frame."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 3 or len(p) < n_bands * min_pts // 4:
        raise ValueError(f"need an (N, 3) point cloud with enough points, got {p.shape}")
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    top, bottom = np.percentile(y, 99.8), np.percentile(y, 0.2)
    length = float(top - bottom)
    center = float(np.median(x))
    gap = 0.02 * length
    band = _band_index(y, top, length, n_bands)

    widths = np.full(n_bands, np.nan)
    torso = np.full(n_bands, np.nan)
    depths = np.full(n_bands, np.nan)
    valid = np.zeros(n_bands, bool)
    for i in range(n_bands):
        m = band == i
        if m.sum() < min_pts:
            continue
        valid[i] = True
        widths[i] = _robust_extent(x[m])
        depths[i] = _robust_extent(z[m])
        piece = _central_piece(x[m], center, gap)
        torso[i] = _robust_extent(piece, 1.0, 99.0) if piece.size >= 4 else np.nan

    prof = Profile(kind=kind, length=length, widths=widths, torso_widths=torso, depths=depths, valid=valid)
    prof.measures = measures_from_profile(prof)
    return prof


def _zone(a: np.ndarray, f0: float, f1: float) -> np.ndarray:
    n = len(a)
    i0, i1 = int(np.floor(f0 * n)), max(int(np.ceil(f1 * n)), int(np.floor(f0 * n)) + 1)
    return a[i0:i1]


def _nanp(a: np.ndarray, q: float) -> float:
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def _nanmin(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.min()) if a.size else float("nan")


def measures_from_profile(prof: Profile) -> dict:
    """The scale-free numbers. `volume` is the one Silhouette reads; `volume_lower` only for dresses and
    jumpsuits (Silhouette's Garment.volume_lower)."""
    w, tw, d, L = prof.widths, prof.torso_widths, prof.depths, prof.length
    kind = prof.kind
    out: dict = {"kind": kind}

    waistband = _nanp(_zone(w, 0.0, 0.08), 50)                   # bottoms: top of the garment
    waist = _nanmin(_zone(tw, 0.25, 0.60))                       # tops/dresses: narrowest torso band
    upper_ref = waist
    if kind == "bottom":
        ref = waistband
        out["volume"] = _nanp(_zone(w, 0.15, 1.0), 90) / ref      # hip to hem, p90, as Silhouette's bottoms
        out["hem_over_ref"] = _nanp(_zone(w, 0.92, 1.0), 50) / ref
    else:
        ref = upper_ref
        if kind in ("dress", "jumpsuit"):
            # bodice: shoulder to waist; skirt/legs: below the waist to the hem
            out["volume"] = _nanp(_zone(tw, 0.05, 0.35), 90) / ref
            lower = w if kind == "jumpsuit" else tw
            out["volume_lower"] = _nanp(_zone(lower, 0.45, 1.0), 90) / ref
            out["hem_over_ref"] = _nanp(_zone(lower, 0.92, 1.0), 50) / ref
        else:
            out["volume"] = _nanp(_zone(tw, 0.10, 1.0), 90) / ref   # whole torso, sleeves cut away
            out["hem_over_ref"] = _nanp(_zone(tw, 0.90, 1.0), 50) / ref
    out["length_over_ref"] = L / ref
    out["max_width_over_ref"] = _nanp(w, 100) / ref
    out["depth_over_width"] = _nanp(d, 50) / max(_nanp(w, 50), 1e-9)
    out["ref_width"] = ref                                         # mesh units, for debugging only
    # 20-value width curve divided by the reference: the shape the numbers above summarise
    curve_src = w if kind in ("bottom", "jumpsuit") else tw
    curve = np.interp(np.linspace(0, len(curve_src) - 1, 20), np.arange(len(curve_src)),
                      np.where(np.isfinite(curve_src), curve_src, np.nanmedian(curve_src)))
    out["width_curve"] = (curve / ref).round(4).tolist()
    # The same curve over the garment's length instead of its reference width. The reference is the narrowest
    # torso band, which on a halter, a keyhole or a cut-out is a thin strap close to zero, and any ratio over it
    # explodes (errors of 20+ where 0.05 is typical). Length can't collapse, so this version is stable.
    out["width_curve_len"] = (curve / max(L, 1e-9)).round(4).tolist()
    out["max_width_over_len"] = _nanp(w, 100) / max(L, 1e-9)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


SCALAR_KEYS = ("volume", "volume_lower", "hem_over_ref", "length_over_ref", "max_width_over_ref",
               "depth_over_width", "max_width_over_len")


def compare(pred: dict, gt: dict) -> dict:
    """Absolute and relative errors between two measure dicts from `measures_from_profile`."""
    out = {}
    for k in SCALAR_KEYS:
        if k in gt and k in pred and np.isfinite(gt[k]) and np.isfinite(pred[k]):
            out[f"{k}_abs_err"] = abs(pred[k] - gt[k])
            out[f"{k}_rel_err"] = abs(pred[k] - gt[k]) / max(abs(gt[k]), 1e-6)
    if "width_curve" in pred and "width_curve" in gt:
        out["width_curve_l1"] = float(np.mean(np.abs(np.asarray(pred["width_curve"]) - np.asarray(gt["width_curve"]))))
    if "width_curve_len" in pred and "width_curve_len" in gt:
        out["width_curve_len_l1"] = float(np.mean(np.abs(np.asarray(pred["width_curve_len"]) - np.asarray(gt["width_curve_len"]))))
    return out


def measures_for_mesh(mesh, kind: str, n_points: int = 200_000, seed: int = 0) -> dict:
    """Sample a trimesh.Trimesh surface and measure it."""
    import trimesh  # noqa: F401  (only needed by callers that pass meshes)

    pts, _ = _sample(mesh, n_points, seed)
    return profile(pts, kind).measures


def _sample(mesh, n: int, seed: int):
    import trimesh

    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts), fidx
