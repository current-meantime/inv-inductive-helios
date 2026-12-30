"""Bounded Git files with verified streaming reassembly. Original data stay private."""

import gzip, sys
from .n10_plan import *

LIMIT = 90_000_000


def pack(file, dest, limit=LIMIT):
    src = Path(file)
    require(0 < limit <= LIMIT and src.is_file(), "invalid chunk or missing input")
    folder = Path(dest) / src.name
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    original = digest(src)
    with tempfile.TemporaryFile() as tmp:
        with (
            gzip.GzipFile(fileobj=tmp, mode="wb", mtime=0, compresslevel=5) as z,
            src.open("rb") as f,
        ):
            shutil.copyfileobj(f, z)
        tmp.seek(0)
        while block := tmp.read(limit):
            name = f"{len(parts):05d}.part"
            atomic(folder / name, block)
            parts.append([name, len(block), sha(block)])
    require(digest(src) == original, "source changed while packing")
    write(
        folder / "index.json",
        dict(file=src.name, size=src.stat().st_size, sha256=original, parts=parts),
    )
    return folder


def restore(folder, dest):
    folder = Path(folder)
    m = parse(folder / "index.json")
    require(Path(m["file"]).name == m["file"] and m["file"] not in (".", ".."), "unsafe name")
    path = Path(dest) / m["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as tmp:
        for i, (name, size, h) in enumerate(m["parts"]):
            require(name == f"{i:05d}.part" and size <= LIMIT, "invalid part")
            b = (folder / name).read_bytes()
            require(len(b) == size and sha(b) == h, "corrupt part " + name)
            tmp.write(b)
        tmp.seek(0)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            staged = Path(out.name)
            try:
                with gzip.GzipFile(fileobj=tmp, mode="rb") as f:
                    shutil.copyfileobj(f, out)
                out.flush()
                require(
                    staged.stat().st_size == m["size"] and digest(staged) == m["sha256"],
                    "reassembly failed",
                )
                if path.exists():
                    require(digest(path) == m["sha256"], "refusing overwrite")
                else:
                    staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
    return path


def bundle(panel, doc):
    target = HOME / "share" / panel
    files = [
        "combined.json",
        "summary.json",
        "analysis.json",
        "results.tex",
        "methods.tex",
        "DECISION.md",
        "recompute.py",
    ]
    for name in files:
        p = doc / name
        if name.endswith(".json") and name != "summary.json" or p.stat().st_size >= LIMIT:
            pack(p, target)
        else:
            atomic(target / name, p.read_bytes())
    for p in (doc / "plots").glob("*"):
        require(p.stat().st_size < LIMIT, "oversize plot")
        atomic(target / "plots" / p.name, p.read_bytes())
    with tempfile.TemporaryDirectory() as d:
        for n in ("combined.json", "analysis.json"):
            require(digest(restore(target / n, d)) == digest(doc / n), "transfer verification")
    write(target / "verified.json", {n: digest(doc / n) for n in files})


if __name__ == "__main__":
    op, source, dest = sys.argv[1:]
    print(dict(pack=pack, restore=restore)[op](source, dest))
