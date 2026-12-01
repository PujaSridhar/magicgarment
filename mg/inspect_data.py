"""Look at the unpacked MagicGarment folder and print what prepare.py would use. Writes nothing but a report.

    python -m mg.inspect_data --root data/raw [--meshes 8]

Send the printed summary back if anything looks off: the category list should have about 17 names and each
garment should have several views.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import load_yaml, write_json
from .layout import discover


def tree(root: Path, depth: int = 3, width: int = 6) -> list[str]:
    lines = []

    def rec(p: Path, d: int, prefix: str):
        try:
            entries = sorted(p.iterdir(), key=lambda q: (q.is_file(), q.name))
        except OSError:
            return
        dirs = [e for e in entries if e.is_dir() and not e.name.startswith(".")]
        files = [e for e in entries if e.is_file() and not e.name.startswith(".")]
        for e in dirs[:width]:
            lines.append(f"{prefix}{e.name}/")
            if d < depth:
                rec(e, d + 1, prefix + "  ")
        if len(dirs) > width:
            lines.append(f"{prefix}... {len(dirs) - width} more folders")
        exts = Counter(f.suffix.lower() for f in files)
        if files:
            shown = ", ".join(f.name for f in files[:4])
            lines.append(f"{prefix}[{len(files)} files: {dict(exts)}; e.g. {shown}]")

    rec(root, 1, "  ")
    return lines


def archive_report(src: Path, sample: int = 6) -> list[str]:
    """What is inside each downloaded zip, read from its directory (no password needed, nothing extracted)."""
    import zipfile

    lines = []
    for z in sorted(src.glob("*.zip")):
        try:
            zf = zipfile.ZipFile(z)
        except (zipfile.BadZipFile, OSError) as e:
            lines.append(f"{z.name}: not readable yet ({e}); still downloading or broken")
            continue
        infos = [i for i in zf.infolist() if not i.is_dir()]
        total = sum(i.file_size for i in infos)
        enc = sorted({"AES" if i.compress_type == 99 else "zipcrypto" for i in infos if i.flag_bits & 1})
        lines.append(f"{z.name}: {z.stat().st_size / 2**30:.2f} GB zipped, {total / 2**30:.2f} GB unpacked, "
                     f"{len(infos)} files, encryption: {', '.join(enc) or 'none'}")
        by_ext: dict[str, list[int]] = {}
        for i in infos:
            e = Path(i.filename).suffix.lower() or "(none)"
            by_ext.setdefault(e, [0, 0])
            by_ext[e][0] += 1
            by_ext[e][1] += i.file_size
        for e, (n, b) in sorted(by_ext.items(), key=lambda kv: -kv[1][1])[:8]:
            lines.append(f"    {e:8s} {n:7d} files {b / 2**30:7.2f} GB")
        tops = Counter(i.filename.split("/")[0] for i in infos)
        lines.append(f"    top level: {len(tops)} entries, e.g. {', '.join(list(tops)[:5])}")
        depth = Counter(i.filename.count("/") for i in infos)
        lines.append(f"    path depth: {dict(sorted(depth.items()))}")
        step = max(1, len(infos) // sample)
        for i in infos[::step][:sample]:
            lines.append(f"    e.g. {i.filename}  ({i.file_size / 2**20:.1f} MB)")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--root", default=None, help="unpacked dataset folder (default: raw_root in the config)")
    ap.add_argument("--meshes", type=int, default=8, help="how many meshes to open for extents and face counts")
    ap.add_argument("--out", default="results/inspect.json")
    ap.add_argument("--archives", default="data/download", help="also list the zips waiting here")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config) if Path(args.config).exists() else {}
    root = Path(args.root or cfg.get("raw_root", "data/raw"))
    src = Path(args.archives)
    if src.is_dir() and any(src.glob("*.zip")):
        print(f"== archives in {src} ==")
        print("\n".join(archive_report(src)))
    if not root.exists() or not any(p for p in root.iterdir() if not p.name.startswith(".")):
        print(f"\n{root} is empty: nothing unpacked yet.")
        return

    print(f"== folder tree of {root} (3 levels) ==")
    print("\n".join(tree(root)))
    garments, report = discover(root, cfg.get("category_depth"), cfg.get("mesh_glob"))
    print("\n== what prepare.py would use ==")
    for k in ("n_files", "extensions", "n_garments", "mesh_extensions", "categories", "views_per_garment",
              "masks_per_garment", "garments_without_images", "ids_with_meshes_in_several_folders"):
        if k in report:
            print(f"{k}: {report[k]}")
    print("\n== three example garments ==")
    for g in garments[:: max(1, len(garments) // 3)][:3]:
        j = g.to_json(root.resolve())
        j["images"] = j["images"][:4] + ([f"... {len(j['images']) - 4} more"] if len(j["images"]) > 4 else [])
        j["masks"] = dict(list(j["masks"].items())[:2])
        print(j)

    if args.meshes:
        import trimesh

        print(f"\n== {args.meshes} meshes opened (extent per axis, before any rotation) ==")
        rng = np.random.default_rng(0)
        picks = rng.choice(len(garments), min(args.meshes, len(garments)), replace=False) if garments else []
        ext_rows = []
        for i in picks:
            g = garments[int(i)]
            try:
                m = trimesh.load(g.mesh, force="mesh", process=False)
                e = np.ptp(np.asarray(m.vertices), axis=0)
                ext_rows.append(e / e.max())
                print(f"{g.category:>20} {g.uid:>24}  faces={len(m.faces):>8}  extent xyz={np.round(e, 3)}")
            except Exception as ex:  # noqa: BLE001
                print(f"{g.uid}: could not open {g.mesh.name}: {ex}")
        if ext_rows:
            mean = np.mean(ext_rows, 0)
            print(f"mean relative extent x/y/z = {np.round(mean, 2)} (garments hang down: the up axis is usually "
                  f"the long one for dresses and trousers; set up_axis in configs/data.yaml if it isn't y)")
            report["mean_relative_extent_xyz"] = mean.round(3).tolist()
    report["examples"] = [g.to_json(root.resolve()) for g in garments[:5]]
    write_json(args.out, report)
    print(f"\nreport written to {args.out}")


if __name__ == "__main__":
    main()
