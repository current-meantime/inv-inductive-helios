"""Common checks for the two-site Markets 12 evaluation bridge. Default closed."""

import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "private"
M = Path("work/M12")
WAVES = {"A": ("joint", "clean", "Yeval", "D"), "B": ("post", "rank")}


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def sha(p):
    # The submit host can have Python 3.9. Only compute nodes need the ARM venv.
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def encode(x):
    # Dict order is part of the frozen endpoint cursor. Never sort these keys.
    return (json.dumps(x, allow_nan=False, separators=(",", ":")) + "\n").encode()


def save(path, data, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, bytes):
        data = encode(data)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        if replace:
            os.replace(temp, path)
        else:
            try:
                os.link(temp, path)
            except FileExistsError:
                check(path.read_bytes() == data, f"conflicting record {path}")
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def lock(path, wait=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield f


def commit():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    check(not git("status", "--porcelain", "--untracked-files=all"), "uncommitted source")
    return git("rev-parse", "HEAD")


def safe(name):
    p = Path(name)
    check(not p.is_absolute() and ".." not in p.parts and str(p) == name and name != ".", name)
    return p
