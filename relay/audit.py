"""Read-only rehearsal against existing B200 evidence. No jobs, test draws or output summaries."""

import io
import zipfile
from pathlib import Path

from . import M, check, read, sha
from .plan import ORIGIN, rank_cells, registered
from .results import taglist, validate


def main():
    src = Path(ORIGIN["project"])
    jobs = registered(src)
    counts = 0
    for j in jobs:
        if j["branch"] != "rank":
            continue
        parent = src / M / j["parent"]
        old = read(parent / "seal.json")
        cells = rank_cells(j, old)
        check(len({n for c in cells for n in c}) == 10, "rank endpoint reuse")
        for row in old["rows"][2:]:
            meta = read(parent / (row["name"] + ".json"))
            check(
                meta["safe"] == row["safe"]
                and (not row["safe"] or meta["weights"] == row["weights"]),
                "neutral disagreement",
            )
        counts += 1
    print("Rank groups validated", counts)
    for job in [
        "e1-joint-olmo-3",
        "e1-joint-llama-65",
        "e1-clean-p1-26",
        "e1-D-p1-21",
        "e1-Yeval-p1-19",
    ]:
        j = next(j for j in jobs if j["id"] == job)
        branch = j["branch"]
        d = src / M / job
        n = next(iter(j["refs"]))
        task = [job, n, "c", 0, 1]
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as f:
            for tag in taglist(branch, task):
                row = read(d / (tag + ".json"))
                check(row["path"] == tag + ".npz" and sha(d / row["path"]) == row["hash"], job)
                if branch == "joint":
                    import numpy as np

                    from .evidence import pack

                    with np.load(d / row["path"]) as data:
                        rows = dict(data)
                    pack(d / "runs/qnative10", tag, rows, False)
                    buf = io.BytesIO()
                    np.savez_compressed(buf, **rows)
                    f.writestr(row["path"], buf.getvalue())
                else:
                    f.write(d / row["path"], row["path"])
        validate({"groups": {job: {"branch": branch}}}, task, z.getvalue())
        print("Evidence validated", job, len(z.getvalue()), "bytes")


if __name__ == "__main__":
    main()
