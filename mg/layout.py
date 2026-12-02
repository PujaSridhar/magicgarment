"""Find each garment's mesh, its rendered views and masks, and its category, in the unpacked MagicGarment folder.

The dataset's file layout isn't documented, so this works it out from the files, for both common shapes:

* garment-first:  <root>/<category>/<garment>/{mesh.obj, rgb/000.png, mask/000.png, normal/..., ...}
* modality-first: <root>/mesh/<category>/<garment>.obj, <root>/rgb/<category>/<garment>/000.png, ...

A garment is identified by its mesh: the mesh file's stem, or its folder's name when the stem is generic
("mesh", "model", "garment", ...). Images belong to a garment when a folder on their path, or the start of their
file name, is that id. A folder name decides what an image is (RGB, mask, or something to ignore: normals, depth,
sketches, contours, patterns). `python -m mg.inspect_data` prints what was found before anything is written, and
configs/data.yaml can pin any of it if the guess is wrong.
"""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

MESH_EXT = (".obj", ".glb", ".gltf", ".ply", ".off", ".stl")
MESH_PREF = {".obj": 0, ".glb": 1, ".gltf": 2, ".off": 3, ".stl": 4, ".ply": 5}
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
GENERIC_STEMS = {"mesh", "model", "garment", "object", "obj", "scene", "geometry", "textured", "untextured",
                 "base", "cloth", "clothes", "asset", "final", "output", "watertight"}
MODALITY_WORDS = {
    "rgb": ("rgb", "image", "images", "img", "imgs", "render", "renders", "rendering", "renderings", "view",
            "views", "multiview", "multi_view", "multi-view", "color", "colour", "photo"),
    "mask": ("mask", "masks", "alpha", "seg", "segmentation", "silhouette"),
    "skip": ("normal", "normals", "depth", "depths", "sketch", "sketches", "contour", "contours", "pattern",
             "patterns", "edge", "edges", "uv", "texture", "textures", "albedo", "pbr", "pointcloud",
             "point_cloud", "pcd", "partial", "lineart", "line", "canny", "pose", "keypoint"),
    "mesh": ("mesh", "meshes", "obj", "objs", "model", "models", "geometry", "3d", "garment_mesh"),
}
POINTCLOUD_HINT = ("point", "pcd", "pointcloud", "partial", "complete")


def modality_of(parts: tuple[str, ...]) -> str | None:
    """The first modality word found walking up from the file (closest folder wins)."""
    for part in reversed(parts):
        low = part.lower()
        for mod, words in MODALITY_WORDS.items():
            if low in words or any(low.startswith(w + "_") or low.endswith("_" + w) for w in words):
                return mod
    return None


@dataclass
class Garment:
    uid: str
    mesh: Path
    category: str
    images: list[Path] = field(default_factory=list)
    masks: dict[str, Path] = field(default_factory=dict)      # image stem -> mask path

    def to_json(self, root: Path) -> dict:
        rel = lambda p: str(Path(p).relative_to(root)) if str(p).startswith(str(root)) else str(p)
        return {"uid": self.uid, "category": self.category, "mesh": rel(self.mesh),
                "images": [rel(p) for p in self.images], "masks": {k: rel(v) for k, v in self.masks.items()}}


def _walk(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "__MACOSX")))
        for f in sorted(filenames):
            if not f.startswith("."):
                yield Path(dirpath) / f


def _garment_id(mesh: Path) -> str:
    stem = mesh.stem
    if stem.lower() in GENERIC_STEMS or re.fullmatch(r"(mesh|model|garment)[_-]?\d*", stem.lower()):
        parent = mesh.parent
        if modality_of((parent.name,)) == "mesh":
            parent = parent.parent
        return parent.name
    return stem


def _looks_like_pointcloud(path: Path) -> bool:
    low = str(path).lower()
    if path.suffix.lower() != ".ply":
        return False
    if any(h in low for h in POINTCLOUD_HINT):
        return True
    try:  # a PLY header without faces is a point cloud
        with open(path, "rb") as f:
            head = f.read(2048).decode("latin-1")
        m = re.search(r"element face (\d+)", head)
        return m is None or int(m.group(1)) == 0
    except OSError:
        return True


def discover(root: str | os.PathLike, category_depth: int | None = None, mesh_glob: str | None = None,
             category_overrides: dict[str, str] | None = None) -> tuple[list[Garment], dict]:
    """Returns (garments, report). report has counts and anything that looked wrong."""
    root = Path(root).resolve()
    files = list(_walk(root))
    report: dict = {"root": str(root), "n_files": len(files),
                    "extensions": dict(Counter(p.suffix.lower() for p in files).most_common(20))}

    if mesh_glob:
        mesh_files = sorted(root.glob(mesh_glob))
    else:
        mesh_files = [p for p in files if p.suffix.lower() in MESH_EXT
                      and modality_of(p.relative_to(root).parts[:-1]) not in ("skip", "rgb", "mask")
                      and not _looks_like_pointcloud(p)]
    by_id: dict[str, list[Path]] = defaultdict(list)
    for m in mesh_files:
        by_id[_garment_id(m)].append(m)
    dup = {k: [str(p) for p in v] for k, v in by_id.items() if len({q.parent for q in v}) > 1}
    if dup:
        report["ids_with_meshes_in_several_folders"] = dict(list(dup.items())[:10])

    # image index: id-like path components and file-stem prefixes -> image files
    images = [p for p in files if p.suffix.lower() in IMG_EXT]
    comp_index: dict[str, list[Path]] = defaultdict(list)
    for p in images:
        rel = p.relative_to(root)
        for part in rel.parts[:-1]:
            comp_index[part].append(p)
        stem = p.stem
        for sep in ("_", "-", "."):
            if sep in stem:
                comp_index[stem.split(sep)[0]].append(p)
        comp_index[stem].append(p)

    garments: list[Garment] = []
    no_images = []
    for uid, meshes in sorted(by_id.items()):
        mesh = sorted(meshes, key=lambda p: (MESH_PREF.get(p.suffix.lower(), 9), len(str(p))))[0]
        rel_parts = mesh.relative_to(root).parts
        category = _category(rel_parts, uid, category_depth)
        if category_overrides and uid in category_overrides:
            category = category_overrides[uid]
        g = Garment(uid=uid, mesh=mesh, category=category)
        cands = sorted(set(comp_index.get(uid, [])))
        rgb, masks = [], {}
        for p in cands:
            mod = modality_of(p.relative_to(root).parts[:-1])
            if mod == "mask":
                masks[p.stem] = p
            elif mod in ("rgb", None):
                if not any(w in p.stem.lower() for w in ("mask", "normal", "depth", "sketch", "contour", "alpha")):
                    rgb.append(p)
                elif "mask" in p.stem.lower() or "alpha" in p.stem.lower():
                    masks[re.sub(r"[_-]?(mask|alpha)", "", p.stem, flags=re.I)] = p
        # if both "None"-modality and "rgb"-modality images exist, keep the rgb ones
        rgb_named = [p for p in rgb if modality_of(p.relative_to(root).parts[:-1]) == "rgb"]
        g.images = rgb_named or rgb
        g.masks = masks
        if not g.images:
            no_images.append(uid)
        garments.append(g)

    report["n_garments"] = len(garments)
    report["categories"] = dict(Counter(g.category for g in garments).most_common())
    report["views_per_garment"] = dict(Counter(len(g.images) for g in garments).most_common(10))
    report["masks_per_garment"] = dict(Counter(len(g.masks) for g in garments).most_common(10))
    report["mesh_extensions"] = dict(Counter(g.mesh.suffix.lower() for g in garments))
    if no_images:
        report["garments_without_images"] = {"count": len(no_images), "first": no_images[:10]}
    return garments, report


def _category(rel_parts: tuple[str, ...], uid: str, depth: int | None) -> str:
    """The folder that holds the garment (or its folder), skipping modality folders and the id itself.
    `depth` pins it: the index into the mesh's path parts below the root."""
    dirs = list(rel_parts[:-1])
    if depth is not None:
        return dirs[depth] if depth < len(dirs) else "unknown"
    cands = [d for d in dirs if d != uid and modality_of((d,)) is None
             and not re.fullmatch(r"(magicgarment|dataset|data|v\d+|magicgarment[_-]?v\d+)", d.lower())]
    if cands:
        return cands[-1]
    # MagicGarment names garments <type>_<number> (ls_coat_174, cheongsam_101): the type is the category
    # (a few carry a second number, ls_coat_052_1)
    m = re.fullmatch(r"(.+?)(?:[_-]\d+)+", uid)
    return m.group(1) if m else "unknown"
