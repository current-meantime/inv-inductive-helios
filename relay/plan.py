"""Translate frozen physical IDs into non-overlapping tasks; never draw new tests or fits."""

from collections import Counter
from pathlib import Path

from . import ROOT, WAVES, M, check, read, safe, sha

ORIGIN = read(ROOT / "origin.json")
BASES = "tracking/qnative11_market/BASES-expanded.json"
E = M / "extension-v1"
T = M / "transfer-v1"


def registered(src):
    for p, h in {**ORIGIN["files"], **ORIGIN["code"]}.items():
        check(sha(src / p) == h, "changed original " + p)
    for folder in (E, T, M / "completion-v1"):
        r = read(src / folder / "lock.json")
        for f, h in r.get("files", r).items():
            check(sha(f) == h, "changed locked input " + f)
    return read(src / E / "jobs.json") + read(src / T / "jobs.json")


def ledger(src, j):
    p = src / M / j["id"] / "ledger.json"
    return read(p) if p.exists() else {"status": "pending"}


def choose(src, jobs, wave, park):
    held = set(read(src / "control.json")["m12_hold"])
    chosen = []
    for j in jobs:
        if j["branch"] not in WAVES[wave] or j["id"] in held:
            continue
        s = ledger(src, j)["status"]
        if s == "pending" or (park and s == "running" and j["branch"] == "joint"):
            chosen.append(j)
    return chosen


def common(src, models):
    files = {p: h for p, h in ORIGIN["files"].items() if not p.startswith("work/M12/")}
    for k in sorted(models):
        for f, h in read(src / BASES)[k]["files"].items():
            files["models/" + k + "/" + f] = h
    return files


def rank_cells(j, old):
    # Exactly transfer.rank's ordering, including the shared neutral pair.
    s = j["names"]
    ix = [i ^ j["coins"][i // 2] for i in range(4)]
    return [
        [s[i] for i in ix],
        [s[i + 8] for i in ix[:2]] + [s[i] for i in ix[2:]],
        [s[i + 6] for i in ix[:2]] + [old["rows"][i]["name"] for i in ix[2:]],
    ]


def prefix(src, j, preview):
    """Only take over a joint job parked at the end of a complete episode."""
    folder = src / M / j["id"]
    s = ledger(src, j)["status"]
    if s == "pending":
        check(
            not folder.exists() or not any(folder.iterdir()),
            "unresolved job directory " + str(folder),
        )
        return 0
    check(
        j["branch"] == "joint" and (s == "paused" or preview and s == "running"), "unsafe takeover"
    )
    cursor = read(folder / "progress.json")
    names = list(j["refs"])
    n = cursor["i"]
    check(cursor["n"] == len(names) * 256 and 0 <= n <= cursor["n"], "unexpected cursor")
    if not preview:
        check(ledger(src, j)["detail"] == "administrative pause", "unexpected pause")
        for i in range(len(names) * 256):
            f = folder / f"{names[i // 256]}{'cp'[i // 128 % 2]}{i % 128}.json"
            check(f.exists() == (i < n), "non-contiguous prefix " + str(f))
            if i < n:
                r = read(f)
                check(
                    r["path"] == f.with_suffix(".npz").name
                    and sha(folder / r["path"]) == r["hash"],
                    f,
                )
    return n


def build(src, jobs, wave, preview=False):
    """Emit a private manifest. All references are relative to one rsync root."""
    check(jobs and len({j["id"] for j in jobs}) == len(jobs), "empty or duplicate assignment")
    models = {j["model"] for j in jobs}
    files = common(src, models)
    folder = M / "assay" if wave == "A" else E
    seal = folder / ("sealed.json" if wave == "A" else "bank.json")
    if wave == "B":
        check(ledger(src, {"id": "e1-post-seal-all"})["status"] == "succeeded", "bank not sealed")
    signed = read(src / seal)
    check(
        {"c.json", "p.json"} <= set(signed) and (wave == "A" or "roster.json" in signed),
        "incomplete seal",
    )
    for p, h in signed.items():
        check(sha(src / folder / safe(p)) == h, p)
        if p in ("c.json", "p.json"):
            files[str(folder / p)] = h
    roster = read(src / E / "roster.json") if wave == "B" else {}
    tasks = []
    groups = {}

    def ref(r):
        if r is None:
            return None
        name = str(Path(r["path"]).relative_to(src))
        check(safe(name).parts[0] == "work" and Path(name).suffix in (".pt", ".m12d"), name)
        check(files.setdefault(name, r["hash"]) == r["hash"], name)
        return dict(r, path=name)

    for j in jobs:
        b, k, key = j["branch"], j["model"], j["id"]
        check(
            b in WAVES[wave]
            and j["fits"] == 0
            and not j["cpu"]
            and j["revision"] == read(src / BASES)[k]["revision"],
            key,
        )
        skip = prefix(src, j, preview)
        g = groups[key] = {
            "branch": b,
            "model": k,
            "skip": skip,
            "subjects": {},
            "paths": [],
            "status": "succeeded",
        }
        subjects = g["subjects"]
        if b == "rank":
            if j["source"] not in roster:
                g["status"] = "held"
                continue
            old = read(src / M / j["parent"] / "seal.json")
            cells = rank_cells(j, old)
            for i, cell in enumerate(cells):
                for n, name in enumerate(cell):
                    if name in subjects:
                        continue
                    if i == 2 and n >= 2:
                        row = next(r for r in old["rows"] if r["name"] == name)
                        meta = read(src / M / j["parent"] / (name + ".json"))
                        check(meta["safe"] == row["safe"], "neutral safety")
                        if row["safe"]:
                            check(meta["weights"] == row["weights"], "neutral identity")
                            subjects[name] = {
                                "kind": "dense",
                                "ref": dict(
                                    row["weights"],
                                    path=str(src / M / j["parent"] / row["weights"]["path"]),
                                ),
                            }
                    elif name in roster[j["source"]]:
                        subjects[name] = roster[j["source"]][name]
                if all(n in subjects for n in cell):
                    g["paths"].append([i, cell])
            if not g["paths"]:
                g["status"] = "held"
        elif b == "post" and not j["old"]:
            subjects.update(roster.get(j["source"], {}))
            if not subjects:
                g["status"] = "held"
        else:
            subjects.update(
                {
                    n: {"kind": "Y" if b == "Yeval" and r else "dense", "ref": r}
                    for n, r in j["refs"].items()
                }
            )
        for i, (name, record) in enumerate(subjects.items()):
            check(safe(name).name == name and len(name) >= 15, name)
            r = dict(record, ref=ref(record["ref"]))
            if r["kind"] == "adapter":
                meta = M / j["source"] / (name + ".json")
                check(sha(src / meta) == r["metadata"], meta)
                rec = read(src / meta)
                check(
                    rec["safe"] and rec["adapter"]["hash"] == r["ref"]["hash"],
                    "adapter endpoint mismatch",
                )
                # Only the initialization seed and verified adapter are needed to merge.
                r = dict(r, seed=rec["identity"]["seed"])
            subjects[name] = r
            if b == "post":
                tasks.append([key, name, "cp", 0, 128])
                continue
            for t, domain in enumerate("cp"):
                # Use small joint work units so Slurm timeouts lose bounded work.
                stride = 16 if b in ("joint", "rank") else 128
                start = max(0, skip - i * 256 - t * 128)
                for a in range(start, 128, stride):
                    tasks.append([key, name, domain, a, min(128, a + stride)])
        for cell, _ in g["paths"]:
            for domain in "cp":
                tasks.append([key, str(cell), domain, -1, 0])
    # Post closure precedes rank. Within a phase distribute models across workers.
    tasks.sort(
        key=lambda t: (
            groups[t[0]]["branch"] == "rank",
            groups[t[0]]["branch"] != "joint",
            t[3],
            t[2],
        )
    )
    return {"wave": wave, "seal": sha(src / seal), "groups": groups, "tasks": tasks, "files": files}


def describe(src, plan):
    tasks = plan["tasks"]
    g = plan["groups"]
    sizes = {p: (src / p).stat().st_size for p in plan["files"]}
    print("Jobs", Counter(r["branch"] for r in g.values()), "tasks", len(tasks))
    print(
        "Transfer GB",
        round(sum(sizes.values()) / 1e9, 3),
        "including models",
        round(sum(v for p, v in sizes.items() if p.startswith("models/")) / 1e9, 3),
    )
    print(
        "Joint episodes",
        Counter(
            g[j]["model"]
            for j, n, d, a, b in tasks
            for _ in range(b - a)
            if a >= 0 and g[j]["branch"] in ("joint", "rank")
        ),
    )
