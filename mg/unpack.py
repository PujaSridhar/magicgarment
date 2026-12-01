"""Unpack the MagicGarment download into data/raw without the password ever appearing on a command line.

    python -m mg.unpack data/download data/raw          # asks for the password (input hidden)
    python -m mg.unpack data/download data/raw --delete-archives
    python -m mg.unpack data/download data/raw --only Mesh --include '*.obj'      # just some members

Handles .zip (including AES-encrypted, via pyzipper), .7z (py7zr) and .tar/.tar.gz. Each archive goes into its
own folder under data/raw named after it. Members that would land outside that folder are refused. Anything
else (for example .rar) is listed with the command to unpack it by hand; 7z then asks for the password itself.
"""

from __future__ import annotations

import argparse
import fnmatch
import getpass
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

from .common import log

ARCHIVE_SUFFIXES = (".zip", ".7z", ".tar", ".tar.gz", ".tgz")


def _safe_target(root: Path, name: str) -> Path:
    t = (root / name).resolve()
    if not str(t).startswith(str(root.resolve()) + "/") and t != root.resolve():
        raise ValueError(f"refusing archive member outside the target folder: {name}")
    return t


def _stem(p: Path) -> str:
    n = p.name
    for s in (".tar.gz", ".tgz", ".zip", ".7z", ".tar"):
        if n.endswith(s):
            return n[: -len(s)]
    return p.stem


def wanted(name: str, include: list[str], exclude: list[str]) -> bool:
    """Glob patterns match the member's full path or its file name, e.g. '*.obj' or '*/view_00*'."""
    base = name.rsplit("/", 1)[-1]
    hit = lambda pats: any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(base, p) for p in pats)
    return (not include or hit(include)) and not hit(exclude)


def zip_plan(path: Path, include: list[str], exclude: list[str]):
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir() and wanted(i.filename, include, exclude)]
    return [i.filename for i in infos], sum(i.file_size for i in infos)


def _extract(zf, members: list[str], dst: Path, label: str):
    for k, n in enumerate(members, 1):
        _safe_target(dst, n)
        zf.extract(n, dst)
        if k % 2000 == 0 or k == len(members):
            log(f"  {label}: {k}/{len(members)} files")


def unzip(path: Path, dst: Path, pwd: bytes | None, members: list[str]):
    for n in members:
        _safe_target(dst, n)
    try:
        with zipfile.ZipFile(path) as zf:
            if pwd:
                zf.setpassword(pwd)
            _extract(zf, members, dst, path.name)
        return
    except NotImplementedError:
        pass   # AES encryption: needs pyzipper
    except RuntimeError as e:
        if "Bad password" in str(e) or ("password" in str(e).lower() and pwd is None):
            raise SystemExit(f"{path.name}: wrong or missing password")
        raise
    import pyzipper

    with pyzipper.AESZipFile(path) as zf:
        if pwd:
            zf.setpassword(pwd)
        try:
            _extract(zf, members, dst, path.name)
        except RuntimeError as e:
            if "password" in str(e).lower():
                raise SystemExit(f"{path.name}: wrong or missing password")
            raise


def un7z(path: Path, dst: Path, pwd: str | None):
    import py7zr

    with py7zr.SevenZipFile(path, mode="r", password=pwd) as z:
        for n in z.getnames():
            _safe_target(dst, n)
        z.extractall(path=dst)


def untar(path: Path, dst: Path):
    with tarfile.open(path) as t:
        for m in t.getmembers():
            _safe_target(dst, m.name)
            if m.issym() or m.islnk():
                raise ValueError(f"refusing link in archive: {m.name}")
        t.extractall(dst)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="folder with the downloaded archives (searched recursively)")
    ap.add_argument("dst", help="where to unpack, e.g. data/raw")
    ap.add_argument("--delete-archives", action="store_true", help="delete each archive once it unpacked")
    ap.add_argument("--only", nargs="+", default=[], help="archive names to unpack, e.g. RGB Mesh (default: all)")
    ap.add_argument("--include", action="append", default=[], help="only zip members matching this glob (repeatable)")
    ap.add_argument("--exclude", action="append", default=[], help="skip zip members matching this glob (repeatable)")
    args = ap.parse_args(argv)
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    archives = sorted(p for p in src.rglob("*") if p.is_file() and p.name.lower().endswith(ARCHIVE_SUFFIXES))
    if args.only:
        archives = [a for a in archives if _stem(a) in args.only]
        missing = set(args.only) - {_stem(a) for a in archives}
        if missing:
            raise SystemExit(f"not downloaded: {', '.join(sorted(missing))}")
    others = sorted(p for p in src.rglob("*") if p.is_file() and not p.name.lower().endswith(ARCHIVE_SUFFIXES))
    if not archives:
        log(f"no .zip/.7z/.tar archives under {src}")
    pwd = None
    if archives:
        if sys.stdin.isatty():
            pwd = getpass.getpass("MagicGarment extraction password (from the access form; press Enter if none): ")
        else:
            pwd = sys.stdin.readline().rstrip("\n")
        pwd = pwd or None
    for a in archives:
        target = dst / _stem(a)
        if (target / ".unpacked").exists():
            log(f"{a.name}: already unpacked")
            continue
        target.mkdir(parents=True, exist_ok=True)
        log(f"unpacking {a.name} ({a.stat().st_size / 2**30:.2f} GB) -> {target}")
        n = a.name.lower()
        if n.endswith(".zip"):
            members, size = zip_plan(a, args.include, args.exclude)
            free = shutil.disk_usage(dst).free
            log(f"  {len(members)} files, {size / 2**30:.2f} GB unpacked; {free / 2**30:.0f} GB free")
            if size + 2 * 2**30 > free:
                raise SystemExit(f"not enough space to unpack {a.name}: needs {size / 2**30:.1f} GB, "
                                 f"{free / 2**30:.1f} GB free. Nothing was deleted.")
            unzip(a, target, pwd.encode() if pwd else None, members)
        elif n.endswith(".7z"):
            un7z(a, target, pwd)
        else:
            untar(a, target)
        (target / ".unpacked").write_text("ok\n")
        if args.delete_archives:
            a.unlink()
    rest = [p for p in others if p.suffix.lower() in (".rar", ".001", ".002", ".z01")]
    for p in rest:
        log(f"not unpacked automatically: {p.name}. Unpack by hand with: 7z x '{p}' -o'{dst / _stem(p)}' (7z asks for the password)")
    loose = [p for p in others if p not in rest]
    if loose:
        log(f"{len(loose)} files under {src} are not archives and were left where they are. If they are the data "
            f"itself, set raw_root in configs/data.yaml to {src}")
    log(f"done: unpacked {len(archives)} archives into {dst}")


if __name__ == "__main__":
    main()
