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


def check_password(path: Path, pwd: bytes | None) -> None:
    """Decrypt the archive's smallest file in memory, so a wrong password stops us before anything is written."""
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if not infos or not any(i.flag_bits & 1 for i in infos):
            return
        small = min(infos, key=lambda i: i.compress_size)
        try:
            if small.compress_type == 99:
                import pyzipper

                with pyzipper.AESZipFile(path) as az:
                    az.setpassword(pwd or b"")
                    az.read(small.filename)
            else:
                zf.read(small.filename, pwd=pwd or b"")
        except (RuntimeError, zipfile.BadZipFile) as e:
            raise SystemExit(f"{path.name}: wrong or missing password ({e})")


def unzip_fast(path: Path, dst: Path, pwd: bytes | None, patterns: list[str], exclude: list[str], n_files: int):
    """Info-ZIP's unzip (C, about 50x faster than Python on ZipCrypto). The password is typed into unzip's own
    prompt through a pseudo-terminal, so it never appears on a command line or in a file."""
    import os
    import pty
    import select
    import signal

    cmd = ["unzip", "-o", str(path), *patterns]
    if exclude:
        cmd += ["-x", *exclude]
    cmd += ["-d", str(dst)]
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(cmd[0], cmd)
    buf, done, prompts, tail = b"", 0, 0, b""
    while True:
        try:
            r, _, _ = select.select([fd], [], [], 60)
            if not r:
                continue
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        tail = (tail + chunk)[-4000:]
        if b"password" in buf.lower() and buf.rstrip().endswith(b":"):
            prompts += 1
            if prompts > 1 or pwd is None:
                os.kill(pid, signal.SIGTERM)
                raise SystemExit(f"{path.name}: unzip rejected the password")
            os.write(fd, pwd + b"\n")
            buf = b""
            continue
        lines = buf.split(b"\n")
        buf = lines[-1]
        for ln in lines[:-1]:
            if ln.strip().startswith((b"inflating:", b"extracting:")):
                done += 1
                if done % 2000 == 0:
                    log(f"  {path.name}: {done}/{n_files} files")
    _, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
    if code not in (0, 1, 11):   # 1 = warnings, 11 = a pattern matched nothing
        raise SystemExit(f"{path.name}: unzip failed (exit {code}):\n{tail.decode(errors='replace')[-1500:]}")
    log(f"  {path.name}: {done} files written")
    if done < n_files:
        raise SystemExit(f"{path.name}: expected {n_files} files, unzip wrote {done}:\n{tail.decode(errors='replace')[-1500:]}")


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


def _daemonize(logfile: Path) -> None:
    """Carry on in the background (survives the ssh session ending), writing to logfile."""
    import os

    logfile.parent.mkdir(parents=True, exist_ok=True)
    if os.fork() > 0:
        print(f"unpacking in the background; watch {logfile}", flush=True)
        os._exit(0)
    os.setsid()
    if os.fork() > 0:
        os._exit(0)
    out = os.open(str(logfile), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.dup2(out, 1)
    os.dup2(out, 2)
    sys.stdout = os.fdopen(1, "w", buffering=1)
    sys.stderr = os.fdopen(2, "w", buffering=1)


def _lock(dst: Path) -> None:
    import os

    lock = dst / ".unpack.pid"
    if lock.exists():
        try:
            other = int(lock.read_text().strip())
            os.kill(other, 0)
            raise SystemExit(f"an unpack is already running (process {other}); watch its log")
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    lock.write_text(f"{os.getpid()}\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="folder with the downloaded archives (searched recursively)")
    ap.add_argument("dst", help="where to unpack, e.g. data/raw")
    ap.add_argument("--delete-archives", action="store_true", help="delete each archive once it unpacked")
    ap.add_argument("--only", nargs="+", default=[], help="archive names to unpack, e.g. RGB Mesh (default: all)")
    ap.add_argument("--include", action="append", default=[], help="only zip members matching this glob (repeatable)")
    ap.add_argument("--exclude", action="append", default=[], help="skip zip members matching this glob (repeatable)")
    ap.add_argument("--background", metavar="LOG", help="check the password, then carry on in the background")
    ap.add_argument("--python-only", action="store_true", help="don't use the system unzip (slow)")
    args = ap.parse_args(argv)
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    archives = sorted(p for p in src.rglob("*") if p.is_file() and p.name.lower().endswith(ARCHIVE_SUFFIXES))
    if args.only:
        archives = [a for a in archives if _stem(a) in args.only]
        missing = set(args.only) - {_stem(a) for a in archives}
        if missing:
            raise SystemExit(f"not downloaded: {', '.join(sorted(missing))}")
    archives = [a for a in archives if not (dst / _stem(a) / ".unpacked").exists()] + \
               [a for a in archives if (dst / _stem(a) / ".unpacked").exists()]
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
    bpwd = pwd.encode() if pwd else None
    plans = {}
    for a in archives:
        if a.name.lower().endswith(".zip") and not (dst / _stem(a) / ".unpacked").exists():
            check_password(a, bpwd)
            plans[a] = zip_plan(a, args.include, args.exclude)
    need = sum(size for _, size in plans.values())
    free = shutil.disk_usage(dst).free
    log(f"password OK; {sum(len(m) for m, _ in plans.values())} files to unpack, {need / 2**30:.1f} GB; "
        f"{free / 2**30:.0f} GB free")
    if args.background:
        _daemonize(Path(args.background))
    _lock(dst)
    fast = shutil.which("unzip") is not None and not args.python_only
    for a in archives:
        target = dst / _stem(a)
        if (target / ".unpacked").exists():
            log(f"{a.name}: already unpacked")
            continue
        target.mkdir(parents=True, exist_ok=True)
        log(f"unpacking {a.name} ({a.stat().st_size / 2**30:.2f} GB) -> {target}")
        n = a.name.lower()
        if n.endswith(".zip"):
            members, size = plans[a]
            free = shutil.disk_usage(dst).free
            log(f"  {len(members)} files, {size / 2**30:.2f} GB unpacked; {free / 2**30:.0f} GB free")
            if size + 2 * 2**30 > free:
                raise SystemExit(f"not enough space to unpack {a.name}: needs {size / 2**30:.1f} GB, "
                                 f"{free / 2**30:.1f} GB free. Nothing was deleted.")
            # a zip whose files all sit under one folder named like the zip goes straight into dst
            out = dst if members and all(m.startswith(_stem(a) + "/") for m in members) else target
            for m in members:
                _safe_target(out, m)
            if fast:
                pats = [p for p in args.include if any(wanted(m, [p], []) for m in members)] if args.include else []
                if args.include and not pats:
                    log(f"  nothing in {a.name} matches the include patterns")
                else:
                    unzip_fast(a, out, bpwd, pats, args.exclude, len(members))
            else:
                unzip(a, out, bpwd, members)
        elif n.endswith(".7z"):
            un7z(a, target, pwd)
        else:
            untar(a, target)
        (target / ".unpacked").write_text("ok\n")
        if args.delete_archives:
            a.unlink()
            log(f"  deleted {a.name}")
    (dst / ".unpack.pid").unlink(missing_ok=True)
    rest = [p for p in others if p.suffix.lower() in (".rar", ".001", ".002", ".z01")]
    for p in rest:
        log(f"not unpacked automatically: {p.name}. Unpack by hand with: 7z x '{p}' -o'{dst / _stem(p)}' (7z asks for the password)")
    loose = [p for p in others if p not in rest]
    if loose:
        log(f"{len(loose)} files under {src} are not archives and were left where they are. If they are the data "
            f"itself, set raw_root in configs/data.yaml to {src}")
    log(f"unpack finished: {len(archives)} archives in {dst}")

if __name__ == "__main__":
    main()
