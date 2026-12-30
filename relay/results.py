"""Validate scientific evidence and publish original-format files. No pickle or arbitrary extraction."""

import hashlib
import io
import time
import zipfile

from . import M, P, check, commit, read, safe, save, sha

KEYS = [f"0_{n}_{a}" for n in (4, 8, 16, 32, 64) for a in (0, 1)] + ["1_16_0", "-1_16_0"]


def taglist(b, task):
    _, name, domains, start, end = task
    for d in domains:
        if start < 0:
            for i in range(2):
                yield f"{d}-{name}-{i}"
        elif b == "post":
            yield name + d
        else:
            if b == "Yeval":
                yield name + d + "-market"
            for i in range(start, end):
                yield f"{name}-{d}-{i}" if b == "rank" else name + d + str(i)


def token(tag, k):
    return hashlib.sha256(("M12/" + tag + k).encode()).hexdigest()[:24]


def validate(plan, task, data, target=None):
    """Both ends verify the complete expected key set before acknowledging the task."""
    import numpy as np

    check(0 < len(data) < 100_000_000, "unexpected shard size")
    b = plan["groups"][task[0]]["branch"]
    expected = set()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        check(
            len(z.namelist()) == len(set(z.namelist()))
            and all(m.compress_type == zipfile.ZIP_STORED for m in z.infolist()),
            "invalid evidence archive",
        )
        for tag in taglist(b, task):
            p = tag + ".npz"
            check(safe(p).name == p, p)
            expected.add(p)
            raw = z.read(p)
            with np.load(io.BytesIO(raw), allow_pickle=False) as q:
                if task[3] < 0:
                    check(q["values"].shape == (4, 11, 128, 2, 2, 12, 14), "path dimensions")
                elif b == "post" or tag.endswith("-market"):
                    for k in ("A", "B", "normalized_cost"):
                        check(q[k].shape[0] == 128 and np.isfinite(q[k]).all(), k)
                    if b == "post":
                        check(q["preference"].shape[0] == 128, "post head")
                elif b == "D":
                    check(q["order"].shape == (8, 3), "order dimensions")
                    if task[2] == "p":
                        check(q["correction"].shape[0] == 24, "dose controls")
                else:
                    joint = b in ("joint", "rank")
                    for k in KEYS:
                        a = q[k]
                        check(
                            a.shape == (4 if joint else 2, 256 if k.startswith("0_") else 384)
                            and np.isfinite(a).all(),
                            k,
                        )
                    if joint:
                        from .evidence import verify

                        verify(q, tag, b == "rank")
            if target:
                save(target / p, raw)
                save(target / (tag + ".json"), {"path": p, "hash": hashlib.sha256(raw).hexdigest()})
        check(set(z.namelist()) == expected, "unexpected or missing files")


def selection(plan, wave, post_only):
    # All post scores return first. This opens independent local channel and
    # scale work while Helios completes rank on exactly the same bank.
    check(not post_only or wave == "B", "post is a B-only return")
    phase = "post" if post_only else "rank"
    ids = [k for k, g in plan["groups"].items() if wave == "A" or g["branch"] == phase]
    chosen = set(ids)
    tasks = {i: t for i, t in enumerate(plan["tasks"]) if t[0] in chosen}
    check(ids, "no groups in this return")
    return ids, tasks


def export(wave, post_only=False):
    from .pool import authority

    plan, digest = authority(wave)
    base = P / wave
    records = {}
    _, tasks = selection(plan, wave, post_only)
    for i in tasks:
        row = read(base / "done" / f"{i}.json")
        p = base / "return" / f"{i}.zip"
        check(row["task"] == i and row["release"] == digest and row["hash"] == sha(p), i)
        records[str(i)] = row
    path = base / ("return/post.json" if post_only else "return/index.json")
    save(path, {"release": digest, "records": records})
    print("Return digest", sha(path))


def accept(src, wave, digest, holds, post_only=False):
    from .plan import ledger, prefix, registered

    plan = read(P / f"{wave}.json")
    check(
        plan["commit"] == commit() and plan["allocation"] == sha(P / "allocation.json"),
        "release mismatch",
    )
    folder = P / wave / "return"
    marker = "B.post" if post_only else wave
    if wave == "B" and not post_only:
        check((P / "B.post.accepted").exists(), "accept post first")
    ids, tasks = selection(plan, wave, post_only)
    path = folder / ("post.json" if post_only else "index.json")
    check(sha(path) == digest, "unauthenticated return")
    meta = read(path)
    release = sha(P / f"{wave}.json")
    check(
        meta["release"] == release and set(meta["records"]) == set(map(str, tasks)),
        "wrong result set",
    )
    held = set(read(src / "control.json")["m12_hold"])
    if not held.intersection(ids):
        # Crash between the control update and receipt publication.
        check(all(ledger(src, {"id": k}).get("receipt") == digest for k in ids), "lost ownership")
        save(P / (marker + ".accepted"), release.encode())
        return
    check(set(ids) <= held, "missing local holds")
    jobs = {j["id"]: j for j in registered(src)}
    # Save the checked prefix before the first local write. A restart can then
    # replay verified identical bytes without replacing an earlier result.
    receipt = P / (marker + ".importing")
    if not receipt.exists():
        for key in ids:
            g = plan["groups"][key]
            check(prefix(src, jobs[key], False) == g["skip"], "local cursor changed")
            save(P / "previous" / (key + ".json"), ledger(src, jobs[key]))
        save(receipt, {"index": digest})
    check(read(receipt)["index"] == digest, "return changed during import")
    for i, task in tasks.items():
        key = task[0]
        dest = src / M / key
        rec = meta["records"][str(i)]
        file = folder / f"{i}.zip"
        check(rec["task"] == i and rec["release"] == release and sha(file) == rec["hash"], file)
        state = ledger(src, jobs[key])
        check(
            state == read(P / "previous" / (key + ".json")) or state.get("remote") == release,
            "local writer conflict",
        )
        validate(plan, task, file.read_bytes(), dest)
        save(dest / "helios" / f"{i}.json", rec)
    for key in ids:
        g = plan["groups"][key]
        dest = src / M / key
        prev = read(P / "previous" / (key + ".json"))
        current = ledger(src, jobs[key])
        if current.get("remote") == release:
            continue
        check(
            current == prev and key in read(src / "control.json")["m12_hold"],
            "ownership changed " + key,
        )
        now = time.time()
        save(dest / "helios" / "previous.json", prev)
        message = (
            "held: no complete eligible comparison"
            if g["status"] == "held"
            else "verified Helios evaluation"
        )
        save(
            dest / "ledger.json",
            {
                "status": g["status"],
                "detail": message,
                "updated": now,
                "end": now,
                "remote": release,
                "receipt": digest,
                "local_prefix": g["skip"],
            },
            replace=True,
        )
    holds(ids, False)
    save(P / (marker + ".accepted"), meta["release"].encode())
