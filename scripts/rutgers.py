#!/usr/bin/env python3
"""Drive the MagicGarment fine-tuning on the Rutgers CS GPU cluster (Slurm) from your Mac. Steps in docs/RUN.md.

You log in once, in your own terminal (password and Duo stay with you); every other command reuses that
connection. Run from the repo folder:

    export RUTGERS_NETID=YOUR_NETID
    python3 scripts/rutgers.py connect              # YOU: password + Duo, connection kept for 8 hours
    python3 scripts/rutgers.py push                 # copy the code (never the data) to /common/users/$USER/magicgarment
    python3 scripts/rutgers.py setup env            # venv + Hunyuan3D-2.1 code on the login node, ~10 min
    python3 scripts/rutgers.py weights              # Hunyuan3D-2.1 shape model + DINOv2 into the cluster cache
    python3 scripts/rutgers.py data                 # the MagicGarment zips training needs (~49 GB), in the background
    python3 scripts/rutgers.py unpack               # asks for the extraction password here, unpacks on the cluster
    python3 scripts/rutgers.py inspect              # what the data looks like; check before preparing
    python3 scripts/rutgers.py submit prepare       # then encode, zeroshot, pilot, main
    python3 scripts/rutgers.py wait JOBID
    python3 scripts/rutgers.py fetch                # results, metrics and the best adapters back to the Mac

Nothing here stores a password or a token. The extraction password and HF_TOKEN (if you use one) travel over
the SSH connection's stdin to the one command that needs them; they are never written to a file or put on a
command line. The dataset stays on the cluster: push never sends data/, fetch never brings it back.
Add --dry-run before the command to print what would run without connecting.
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTROL_PATH = os.path.expanduser("~/.ssh/cm-magicgarment-%C")
DEFAULT_HOST = "ilab1.cs.rutgers.edu"
DEFAULT_ROOT = "/common/users/$USER/magicgarment"   # expanded on the cluster; override with MG_ROOT
PUSH_EXCLUDES = [".git/", "data/", "runs/", "results/", "slurm-logs/", "logs/", "models/", "third_party/",
                 ".venv/", "venv/", "__pycache__/", ".pytest_cache/", "*.pyc", "photos/", "my_photos/"]
OUTPUT_MARKER = "__magicgarment_output__"
SLURM_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                "PREEMPTED", "NODE_FAIL", "OUT_OF_MEMORY", "SUSPENDED", "REQUEUED", "RESIZING", "BOOT_FAIL",
                "DEADLINE", "STOPPED", "SIGNALING", "STAGE_OUT", "REVOKED", "SPECIAL_EXIT", "RESV_DEL_HOLD",
                "REQUEUE_FED", "REQUEUE_HOLD"}


def strip_banner(stdout: str) -> str:
    """What a remote script printed after OUTPUT_MARKER; the login banner comes before it."""
    lines = stdout.splitlines(keepends=True)
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() == OUTPUT_MARKER:
            return "".join(lines[i + 1:])
    return stdout


class Cluster:
    def __init__(self, host: str, user: str | None, root: str | None, dry_run: bool = False):
        self.target = f"{user}@{host}" if user else host
        self.root_setting = root
        self.dry_run = dry_run
        self._root: str | None = None

    # -- ssh plumbing -------------------------------------------------------------------------------------
    def ssh_cmd(self, *, interactive: bool = False) -> list[str]:
        opts = ["-o", f"ControlPath={CONTROL_PATH}"]
        if not interactive:
            # Reuse the connection `connect` opened; fail fast instead of prompting for a password.
            # LogLevel=QUIET keeps ssh's own notices out of output that is parsed (like the job id).
            opts += ["-o", "ControlMaster=no", "-o", "BatchMode=yes", "-o", "LogLevel=QUIET"]
        return ["ssh", *opts]

    def _run(self, argv: list[str], *, stdin: str | None = None, capture: bool = False,
             check: bool = True, show: str | None = None, capture_stderr: bool = False) -> subprocess.CompletedProcess:
        if self.dry_run:
            print("+", show or " ".join(shlex.quote(a) for a in argv))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        try:
            return subprocess.run(argv, input=stdin, text=True, check=check,
                                  stdout=subprocess.PIPE if capture else None,
                                  stderr=subprocess.PIPE if capture_stderr else None)
        except subprocess.CalledProcessError as e:
            if e.returncode == 255 and argv[0] == "ssh":
                sys.exit("SSH failed. If the connection expired, run `python3 scripts/rutgers.py connect` again "
                         "in your own terminal.")
            raise

    def remote(self, script: str, *, stdin: str | None = None, capture: bool = False,
               check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
        """Run a bash script on the login node, with MG_ROOT set and the profile loaded.

        The iLab login profile prints a system-info banner on every login shell. With capture=True, stdout holds
        only what the script printed (everything before a marker line is dropped). quiet=True also captures
        stderr, for polls whose banner would otherwise repeat on screen."""
        root = self.root_setting or DEFAULT_ROOT
        marker = f"echo {OUTPUT_MARKER}; " if capture else ""
        full = f'export MG_ROOT="{root}"; {marker}{script}'
        argv = [*self.ssh_cmd(), self.target, "bash -lc " + shlex.quote(full)]
        out = self._run(argv, stdin=stdin, capture=capture, check=check, capture_stderr=quiet,
                        show=f"ssh {self.target} {shlex.quote(full)}")
        if capture and out.stdout is not None:
            out.stdout = strip_banner(out.stdout)
        return out

    def show(self, script: str) -> subprocess.CompletedProcess:
        """Run a script and print its output without the login banner; errors still reach the screen."""
        out = self.remote(script, capture=True, check=False)
        if out.stdout:
            print(out.stdout, end="" if out.stdout.endswith("\n") else "\n")
        return out

    @property
    def root(self) -> str:
        """MG_ROOT with $USER expanded on the cluster (rsync paths need it spelled out)."""
        if self._root is None:
            if self.dry_run:
                self._root = self.root_setting or DEFAULT_ROOT
            else:
                out = self.remote('mkdir -p "$MG_ROOT/repo" && echo "$MG_ROOT"', capture=True)
                self._root = out.stdout.strip().splitlines()[-1]
        return self._root

    @property
    def repo(self) -> str:
        return f"{self.root}/repo"

    def in_repo(self, script: str) -> str:
        return f'cd "$MG_ROOT/repo" && {script}'

    def rsync(self, src: str, dst: str, extra: list[str] | None = None, check: bool = True):
        ssh = " ".join(shlex.quote(a) for a in self.ssh_cmd())
        progress = "-v" if self.dry_run or not _rsync_has_info() else "--info=progress2"
        argv = ["rsync", "-az", progress, "-e", ssh,
                *(extra or []), src, dst]
        return self._run(argv, check=check)


def _rsync_has_info() -> bool:
    try:
        out = subprocess.run(["rsync", "--version"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        sys.exit("rsync is not installed on this computer.")
    first = out.splitlines()[0] if out else ""
    return "version 3" in first


def parse_job_id(stdout: str) -> int | None:
    """The job id from `sbatch --parsable` output ("1234" or "1234;cluster").

    A login shell can print a banner on stdout too (iLab prints a line of dashes), so take the last line that is
    a job id rather than simply the last line."""
    for line in reversed(stdout.splitlines()):
        m = re.fullmatch(r"\s*(\d+)(;\S+)?\s*", line)
        if m:
            return int(m.group(1))
    return None


def job_state(stdout: str | None) -> str:
    """A Slurm state word (PENDING, RUNNING, COMPLETED, CANCELLED by ...) from squeue/sacct output, or ''."""
    for line in (stdout or "").splitlines():
        words = line.split()
        if words and words[0] in SLURM_STATES:
            return words[0]
    return ""


# -- commands ---------------------------------------------------------------------------------------------
# The partition everyone can use ("unlimited") has one A100 node (4 GPUs, usually busy); the 96 GB Blackwell cards sit
# in lab partitions. rlab7's seven 48 GB A6000s are the best open choice for the 4-GPU jobs.
# Override per command with --gpu (e.g. --gpu a100:4) or for every command with RUTGERS_GPU_TYPE=a100.
# Any free GPUs schedule far faster than a named type (the A6000 and A100 nodes queue for hours), and every
# GPU type here runs inference and training (16 GB cards train one garment at a time; see mg/train.py).
# RUTGERS_GPU_TYPE=a6000 (or --gpu a6000:4) pins a type.
_T = os.environ.get("RUTGERS_GPU_TYPE")
GPU4 = f"{_T}:4" if _T else "4"
JOBS = {
    # name: (sbatch file, default -G value or None for CPU-only, extra sbatch args, env)
    "prepare": ("slurm/prepare.sbatch", None, ["--array=0-15%4"], {}),  # at most 4 at once
    "encode": ("slurm/encode.sbatch", "a4500:1", [], {}),   # small: fits a 20 GB card on the ilab machines
    "zeroshot": ("slurm/infer.sbatch", GPU4, [], {"ADAPTER": "none", "NAME": "zeroshot"}),
    "pilot": ("slurm/train.sbatch", GPU4, [], {"CONFIG": "configs/train_pilot.yaml"}),
    "main": ("slurm/train.sbatch", GPU4, [], {"CONFIG": "configs/train_main.yaml"}),
    # the main run again with training seeds 1 and 2, for mean ± std over 3 seeds in the paper
    "main_s1": ("slurm/train.sbatch", GPU4, [], {"CONFIG": "configs/train_main_s1.yaml"}),
    "main_s2": ("slurm/train.sbatch", GPU4, [], {"CONFIG": "configs/train_main_s2.yaml"}),
    "infer": ("slurm/infer.sbatch", GPU4, [], {}),
    "figure": ("slurm/figure.sbatch", None, [], {}),   # CPU: the paper's qualitative figure
    "evaluate": ("slurm/evaluate.sbatch", None, [], {}),   # CPU: re-score every finished run with the current metrics
}


def cmd_connect(c: Cluster, args) -> None:
    if not sys.stdin.isatty() and not c.dry_run:
        sys.exit("Run `python3 scripts/rutgers.py connect` yourself in a terminal: it asks for your password "
                 "and Duo approval, which only you should answer.")
    Path(CONTROL_PATH).parent.mkdir(mode=0o700, exist_ok=True)
    argv = [*c.ssh_cmd(interactive=True), "-o", "ControlMaster=yes", "-o", f"ControlPersist={args.hours}h",
            "-fN", c.target]
    c._run(argv)
    if not c.dry_run:
        print(f"Connected to {c.target} for {args.hours} hours. The other commands now run without a password.")


def cmd_check(c: Cluster, args) -> None:
    c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "check", c.target])
    c.show(c.in_repo("bash slurm/setup.sh check") + ' 2>/dev/null || echo "code not pushed yet"')


def cmd_disconnect(c: Cluster, args) -> None:
    c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "exit", c.target], check=False)


def cmd_push(c: Cluster, args) -> None:
    excludes = [f"--exclude={p}" for p in PUSH_EXCLUDES]
    c.rsync(f"{REPO}/", f"{c.target}:{c.repo}/", excludes)
    c.show(c.in_repo("bash slurm/setup.sh check"))


def cmd_push_data(c: Cluster, args) -> None:
    """Fallback when the Drive download can't run on the cluster: send a folder you downloaded on the Mac."""
    src = Path(args.folder).expanduser()
    if not src.is_dir():
        sys.exit(f"{src} is not a folder")
    c.remote('mkdir -p "$MG_ROOT/repo/data/download"')
    c.rsync(f"{src}/", f"{c.target}:{c.repo}/data/download/", ["--partial"])
    print("Sent. The licence allows one site's copy: once `unpack` has worked on the cluster, delete the Mac copy.")


def cmd_setup(c: Cluster, args) -> None:
    c.remote(c.in_repo(f"bash slurm/setup.sh {shlex.quote(args.what)}"))


def cmd_weights(c: Cluster, args) -> None:
    token = os.environ.get("HF_TOKEN", "")
    # The token (optional; only needed if Hugging Face asks for one) travels on stdin.
    c.remote(c.in_repo('IFS= read -r t; [ -n "$t" ] && export HF_TOKEN="$t"; unset t; bash slurm/setup.sh weights'),
             stdin=token + "\n")


def cmd_data(c: Cluster, args) -> None:
    parts = " ".join(shlex.quote(p) for p in args.parts)
    # Only the nohup command goes to the background, with every stream pointed at the log, so ssh returns at once.
    # A download that is already running is left alone (its log isn't touched). The [s]/[g] brackets and the quoted
    # "data" keep pgrep from matching this command line itself.
    c.show(c.in_repo(
        'if pgrep -u "$(id -un)" -f "[s]etup.sh data|[g]down.*data/download" >/dev/null; then '
        'echo "a download is already running on $(hostname); watch it with tail"; '
        f'else mkdir -p logs; nohup bash slurm/setup.sh "data" {parts} > logs/data-download.log 2>&1 < /dev/null & '
        'echo "download started on $(hostname) in the background"; fi'))
    print("Watch it with:  python3 scripts/rutgers.py tail logs/data-download.log")


def cmd_tail(c: Cluster, args) -> None:
    c.show(c.in_repo(f"tail -n {int(args.lines)} {shlex.quote(args.file)} 2>/dev/null || echo 'no such file yet'"))


def cmd_unpack(c: Cluster, args) -> None:
    pwd = "" if c.dry_run else getpass.getpass("MagicGarment extraction password (input hidden): ")
    extra = " --delete-archives" if args.delete_archives else ""
    if args.only:
        extra += " --only " + " ".join(shlex.quote(o) for o in args.only)
    extra += "".join(f" --include {shlex.quote(g)}" for g in args.include)
    extra += "".join(f" --exclude {shlex.quote(g)}" for g in args.exclude)
    c.remote(c.in_repo(f'mkdir -p logs && source slurm/env.sh && "$VENV/bin/python" -m mg.unpack data/download '
                       f'data/raw{extra} --background logs/unpack.log'),
             stdin=pwd + "\n")
    print("Watch it with:  python3 scripts/rutgers.py tail logs/unpack.log   (done when it says `unpack finished`)")


def cmd_inspect(c: Cluster, args) -> None:
    c.show(c.in_repo(f'source slurm/env.sh && "$VENV/bin/python" -m mg.inspect_data --config configs/data.yaml '
                     f'--meshes {int(args.meshes)} --out results/inspect.json'))


def cmd_gpus(c: Cluster, args) -> None:
    c.show('sinfo -o "%18P %25N %10T %30G %10l" | sort -u; echo; '
           'echo "partitions you can use:"; sacctmgr -nP show assoc user=$USER format=partition,qos 2>/dev/null | sort -u')


def _sbatch(c: Cluster, sbatch_args: list[str], env: dict, file: str) -> int:
    exports = "--export=ALL" + "".join(f",{k}={v}" for k, v in env.items())
    script = c.in_repo(f"mkdir -p slurm-logs && sbatch --parsable {shlex.join(sbatch_args)} {shlex.quote(exports)} {file}")
    out = c.remote(script, capture=True, check=False)
    if c.dry_run:
        return 0
    job_id = parse_job_id(out.stdout)
    if out.returncode != 0 or job_id is None:
        if out.stdout.strip():
            print(out.stdout.strip())
        sys.exit(f"sbatch did not submit {file} (exit code {out.returncode}); see the error above.")
    return job_id


def cmd_submit(c: Cluster, args) -> None:
    file, gpu, extra, env = JOBS[args.job]
    env = dict(env)
    gpu = args.gpu or gpu
    if args.limit:
        env["LIMIT"] = str(int(args.limit))
    if args.job == "infer":
        if not args.adapter or not args.name:
            sys.exit("submit infer needs --adapter runs/<run>/adapter_best.pt (or none) and --name")
        env.update({"ADAPTER": args.adapter, "NAME": args.name})
    if args.no_eval:
        env["RUN_EVAL"] = "0"
    for k, v in env.items():
        if not re.fullmatch(r"[A-Za-z0-9_./:-]+", v):
            sys.exit(f"unexpected characters in {k}={v!r}")
    sb = list(extra) + (["-G", gpu] if gpu and gpu != "none" else [])
    job = _sbatch(c, sb, env, file)
    print(f"submitted {args.job} as job {job}")
    if args.job == "prepare":
        split_job = _sbatch(c, [f"--dependency=afterany:{job}"], {**env, "SPLITS_ONLY": "1"}, file)
        print(f"  job {split_job} writes splits.json once every array task has ended")
        job = split_job
    print(f"  watch it:  python3 scripts/rutgers.py wait {job}")
    print(f"  log:       python3 scripts/rutgers.py logs {job}")


def cmd_status(c: Cluster, args) -> None:
    if args.job_id:
        c.show(f"squeue -j {int(args.job_id)} -o '%.14i %.12j %.8T %.10M %.6D %R'; "
               f"sacct -j {int(args.job_id)} -X -o JobID%16,JobName%12,State,Elapsed,ExitCode,AllocTRES%40")
    else:
        c.show("squeue -u $USER -o '%.14i %.12j %.8T %.10M %.6D %R'")


def _job_log(job_id: int) -> str:
    return (f'ls -t "$MG_ROOT"/repo/slurm-logs/*-{job_id}.out "$MG_ROOT"/repo/slurm-logs/*-{job_id}_*.out '
            f'2>/dev/null | head -1')


def cmd_logs(c: Cluster, args) -> None:
    job = int(args.job_id)
    show = f'grep -n -e {shlex.quote(args.grep)} "$f"' if args.grep else f'tail -n {int(args.lines)} "$f"'
    c.show(f'f=$({_job_log(job)}); if [ -n "$f" ]; then echo "== $f"; {show}; '
           f'else echo "no log yet for job {job} (still pending?)"; fi')


def cmd_wait(c: Cluster, args) -> None:
    job = int(args.job_id)
    last = None
    misses = 0
    while True:
        out = c.remote(f"squeue -h -j {job} -o %T 2>/dev/null; echo __asked__", capture=True, check=False, quiet=True)
        if not c.dry_run and "__asked__" not in (out.stdout or ""):
            # the question never reached Slurm (connection dropped or the login node refused a process):
            # that says nothing about the job, so ask again rather than call it ended
            misses += 1
            if misses >= 5:
                sys.exit(f"Can't reach the cluster to check job {job}. Run `python3 scripts/rutgers.py connect`, "
                         f"then `wait {job}` again; the job itself keeps going.")
            time.sleep(30)
            continue
        misses = 0
        state = job_state(out.stdout)
        if c.dry_run or not state:
            break
        if state != last:
            print(f"{time.strftime('%H:%M:%S')} job {job}: {state}", flush=True)
            last = state
        time.sleep(args.every)
    final = c.remote(f"sacct -j {job} -X -n -o State%20", capture=True, check=False, quiet=True)
    state = job_state(final.stdout) or "UNKNOWN"
    if state == "UNKNOWN":   # no accounting: every job script ends its log with a "done:" line
        log = c.remote(f'f=$({_job_log(job)}); tail -n 1 "$f" 2>/dev/null', capture=True, check=False, quiet=True)
        state = "COMPLETED" if (log.stdout or "").startswith("done:") else "UNKNOWN"
    print(f"job {job} ended: {state}")
    args.lines = 40
    cmd_logs(c, args)
    if not c.dry_run and state != "COMPLETED":
        sys.exit(1)


def cmd_cancel(c: Cluster, args) -> None:
    c.remote(f"scancel {int(args.job_id)}")


def cmd_fetch(c: Cluster, args) -> None:
    """Scores, summaries, training curves and job logs; the best adapters with --adapters. Never the dataset.
    The generated test meshes are made from the dataset's images, so they stay on the cluster unless --meshes
    (they're for looking at on this Mac, not for sharing)."""
    pats = ["results/*.md", "results/*.json", "results/*/*.json", "results/*/*.md", "runs/*/metrics.jsonl",
            "runs/*/config.json", "slurm-logs/*.out"]
    if args.adapters:
        pats.append("runs/*/adapter_best.pt")
    if args.meshes:
        pats.append("results/*/meshes")
    if args.figures:   # the .json is already in results/*/*.json; naming a file twice makes tar store a hardlink
        pats += ["results/figures/*.png", "results/figures/*.pdf"]
    # tar on the cluster, untar here: works with macOS's own rsync/openrsync quirks out of the way
    script = c.in_repo("shopt -s nullglob; files=(" + " ".join(pats) + "); "
                       '[ ${#files[@]} -gt 0 ] && tar czf - "${files[@]}"')
    # a plain (non-login) shell: the login profile prints a banner on stdout, which would corrupt the tar stream
    argv = [*c.ssh_cmd(), c.target, "bash -c " + shlex.quote(f'export MG_ROOT="{c.root_setting or DEFAULT_ROOT}"; {script}')]
    if c.dry_run:
        print("+", " ".join(shlex.quote(a) for a in argv), "| tar xzf - -C", REPO)
        return
    ssh = subprocess.Popen(argv, stdout=subprocess.PIPE)
    untar = subprocess.run(["tar", "xzf", "-", "-C", str(REPO)], stdin=ssh.stdout)
    ssh.wait()
    if untar.returncode != 0:
        sys.exit("fetch failed (nothing to fetch yet, or the connection expired: run connect again)")
    cmp = REPO / "results" / "comparison.md"
    print(cmp.read_text() if cmp.exists() else "fetched into results/, runs/ and slurm-logs/")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("RUTGERS_HOST", DEFAULT_HOST))
    ap.add_argument("--user", default=os.environ.get("RUTGERS_NETID"), help="your NetID; env RUTGERS_NETID")
    ap.add_argument("--root", default=os.environ.get("MG_ROOT"), help=f"default {DEFAULT_ROOT}; env MG_ROOT")
    ap.add_argument("--dry-run", action="store_true", help="print the commands instead of running them")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("connect", help="log in once (password + Duo, in your terminal)")
    p.add_argument("--hours", type=int, default=8)
    p.set_defaults(fn=cmd_connect)
    sub.add_parser("check", help="connection up? what is on the cluster").set_defaults(fn=cmd_check)
    sub.add_parser("disconnect").set_defaults(fn=cmd_disconnect)
    sub.add_parser("push", help="copy the code to the cluster (never data/)").set_defaults(fn=cmd_push)
    p = sub.add_parser("push-data", help="fallback: send a dataset folder downloaded on the Mac")
    p.add_argument("folder")
    p.set_defaults(fn=cmd_push_data)
    p = sub.add_parser("setup", help="environments on the login node")
    p.add_argument("what", choices=["env", "check"])
    p.set_defaults(fn=cmd_setup)
    sub.add_parser("weights", help="Hunyuan3D-2.1 shape model + DINOv2 into the cluster cache").set_defaults(fn=cmd_weights)
    p = sub.add_parser("data", help="download the MagicGarment zips training needs, on the cluster (background)")
    p.add_argument("parts", nargs="*", help="default: cameras Mask RGB Mesh (about 49 GB)")
    p.set_defaults(fn=cmd_data)
    p = sub.add_parser("tail", help="show the end of a file in the repo on the cluster")
    p.add_argument("file")
    p.add_argument("-n", "--lines", type=int, default=30)
    p.set_defaults(fn=cmd_tail)
    p = sub.add_parser("unpack", help="unpack data/download into data/raw (asks for the password here)")
    p.add_argument("--delete-archives", action="store_true", help="delete each archive once unpacked (saves space)")
    p.add_argument("--only", nargs="+", default=[], help="archives to unpack, e.g. RGB Mask")
    p.add_argument("--include", action="append", default=[], help="only members matching this glob")
    p.add_argument("--exclude", action="append", default=[], help="skip members matching this glob")
    p.set_defaults(fn=cmd_unpack)
    p = sub.add_parser("inspect", help="what is in the downloaded zips and the unpacked data")
    p.add_argument("--meshes", type=int, default=8)
    p.set_defaults(fn=cmd_inspect)
    sub.add_parser("gpus", help="nodes and GPU type names").set_defaults(fn=cmd_gpus)
    p = sub.add_parser("submit", help="sbatch a job: " + ", ".join(JOBS))
    p.add_argument("job", choices=list(JOBS))
    p.add_argument("--gpu", default=os.environ.get("RUTGERS_GPU"), help="value for sbatch -G, e.g. 6000_Blackwell:4 or a100:4")
    p.add_argument("--limit", type=int, help="only the first N garments (quick end-to-end test)")
    p.add_argument("--adapter", help="for infer: runs/<run>/adapter_best.pt or none")
    p.add_argument("--name", help="for infer: results/<name>")
    p.add_argument("--no-eval", action="store_true", help="for pilot/main: train only")
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("status")
    p.add_argument("job_id", nargs="?", type=int)
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("logs")
    p.add_argument("job_id", type=int)
    p.add_argument("-n", "--lines", type=int, default=60)
    p.add_argument("--grep", help="show only the lines of the whole log that match this text")
    p.set_defaults(fn=cmd_logs)
    p = sub.add_parser("wait", help="poll until the job ends, then show the log tail")
    p.add_argument("job_id", type=int)
    p.add_argument("--every", type=int, default=120)
    p.set_defaults(fn=cmd_wait)
    p = sub.add_parser("cancel")
    p.add_argument("job_id", type=int)
    p.set_defaults(fn=cmd_cancel)
    p = sub.add_parser("fetch", help="results and training curves back to the Mac")
    p.add_argument("--adapters", action="store_true", help="also the best adapters (tens to hundreds of MB each)")
    p.add_argument("--meshes", action="store_true", help="also the generated test meshes")
    p.add_argument("--figures", action="store_true",
                   help="also results/figures (dataset garments: for the paper only, never git or a release)")
    p.set_defaults(fn=cmd_fetch)

    args = ap.parse_args(argv)
    args.fn(Cluster(args.host, args.user, args.root, dry_run=args.dry_run), args)


if __name__ == "__main__":
    main()
