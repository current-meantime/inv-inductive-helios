"""Private per-panel filesystem and verified recovery records."""

import os, time, io, hashlib, shutil, tempfile, json
from pathlib import Path
from dataclasses import dataclass
import numpy as np

HOME = Path(__file__).resolve().parents[1]
PANEL = os.environ.get("QN_PANEL", "pythia")
ROOT = Path("runs/qnative10")
DOC = Path("tracking/qnative10")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class Unit:
    cursor: int
    total: int
    state: dict
    metric: dict
    force: bool = True


def atomic(path, data, immutable=False):
    """Flush file and directory before making its path eligible for a ledger commit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if tmp.stat().st_size != len(data) or digest(tmp) != sha(data):
            raise OSError(f"write verification failed for {path}")
        if immutable and path.exists():
            if digest(path) != sha(data):
                raise FileExistsError(path)
            return
        os.replace(tmp, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def parse(p):
    return json.loads(Path(p).read_text())


def dump(v):
    return json.dumps(v, allow_nan=False, default=lambda x: x.tolist())


def write(p, v):
    atomic(p, dump(v))


def save_np(path, **arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    atomic(path, buf.getvalue())
    return dict(path=str(path), hash=digest(path))


def verify(ref):
    require(digest(ref["path"]) == ref["hash"], "corrupt artifact " + ref["path"])
    return Path(ref["path"])


GRAPH = {"v": ("", "AUDIT", 2), "preflight": ("v", "PREFLIGHT", 4)}


def branch(tag, dependency, times):
    for stage, t in zip(("teachers", "gate", "students", "score"), times):
        task = tag + "-" + stage
        GRAPH[task] = (dependency, task.upper(), t)
        dependency = task


for b in ("ac", "ap"):
    branch(b, "v", [6, 6, 47, 190])
for j in range(1, 5):
    GRAPH[f"d{j}-score"] = ("v", f"D{j}", 12)
for b in ("d5", "d6"):
    GRAPH[b + "-parent"] = ("v", b.upper() + "-PARENT", 3)
    branch(b, b + "-parent", [3, 5, 20, 12])
GRAPH["select"] = ("", "SELECTED", 1)
GRAPH["o-parent"] = ("preflight", "O-PARENT", 55)
GRAPH["o-pilot"] = ("o-parent", "O-PILOT", 35)
branch("o", "o-pilot", [65, 210, 390, 1700])
branch("h", "select", [8, 8, 56, 460])
GRAPH["report"] = ("", "DECISION", 5)


def seed(*keys):
    return int(hashlib.sha256(dump([1018019, *keys]).encode()).hexdigest()[:15], 16)


def opaque(*keys):
    return f"{seed(*keys):015x}"


def result(k):
    return parse(DOC / (k + ".json"))


def shard(k, i):
    return ROOT / f"{k}-{i}.json"


def saved(k, i):
    return parse(shard(k, i))


def commit(path, i, n, row, label):
    write(path, row)
    return Unit(i, n, dict(path=str(path), hash=digest(path)), dict(progress=label), force=True)


def unit(k, i, n, row, label):
    return commit(shard(k, i), i, n, row, label)


def finish(k, n, row, lines):
    atomic(
        DOC / (GRAPH[k][1] + ".md"),
        f"# QNative 10 · {k}\n\n" + "\n\n".join(lines) + f"\n\n[Stage data]({k}.json)\n",
    )
    return commit(DOC / (k + ".json"), n, n, row, row.get("held", "complete"))
