"""Original server CLI. Preview and bootstrap are read-only against Markets 12.

Reserve only after the owner coordinates with the original supervisor. The optional
park switch requests a normal checkpoint pause only on long joint measurements.
"""

import argparse
import subprocess
import time

from . import WAVES, M, P, check, commit, lock, read, save, sha
from .plan import (
    BASES,
    ORIGIN,
    Path,
    build,
    choose,
    common,
    describe,
    ledger,
    registered,
)

SRC = Path(ORIGIN["project"])
CONTROL = SRC / "control.json"


def sendlist(dst, files):
    for name in files:
        check((SRC / name).is_file(), name)
    save(dst, ("".join(n + "\n" for n in sorted(files))).encode())


def holds(ids, adding):
    # The host supervisor reads a whole control file on each poll. Preserve all
    # other settings. Operators must serialize manual edits with the handoff.
    stamp = sha(CONTROL)
    c = read(CONTROL)
    old = c["m12_hold"]
    if adding:
        check(not set(old).intersection(ids), "already held")
        c["m12_hold"] = old + ids
    else:
        check(set(ids) <= set(old), "lost hold")
        c["m12_hold"] = [i for i in old if i not in ids]
    check(sha(CONTROL) == stamp, "concurrent control edit")
    save(CONTROL, c, replace=True)


def reserve(jobs, park):
    check(not (P / "allocation.json").exists(), "allocation exists")
    chosen = {w: [j["id"] for j in choose(SRC, jobs, w, park)] for w in WAVES}
    ids = chosen["A"] + chosen["B"]
    check(chosen["A"] and len(chosen["B"]) == 545, "wrong campaign phase")
    save(
        P / "allocation.json",
        {"commit": commit(), "jobs": chosen, "park": park, "time": time.time()},
    )
    holds(ids, True)
    print(
        "Holds requested",
        len(ids),
        "Wait for 2 supervisor refreshes and all affected workers to exit.",
    )


def assert_held(ids):
    check(set(ids) <= set(read(CONTROL)["m12_hold"]), "missing local hold")
    for key in ids:
        check(
            ledger(SRC, {"id": key})["status"] in ("pending", "paused"),
            "job still active or closed " + key,
        )


def release(jobs, wave, hours, cap):
    a = read(P / "allocation.json")
    check(a["commit"] == commit() and time.time() - a["time"] >= 20, "commit or settle time")
    check(0 < hours and 1 <= cap <= 256, "invalid approval")
    ids = a["jobs"][wave]
    if wave == "B":
        check((P / "A.accepted").exists(), "A not imported")
    assert_held(ids)
    # A supervisor that read an old control before the change must have
    # finished that pass. An idle lease is also sufficient.
    try:
        with lock(SRC / M / "scheduler.lock", False):
            pass
    except BlockingIOError:
        check((SRC / "queue.md").stat().st_mtime > a["time"] + 10, "no fresh supervisor heartbeat")
    byid = {j["id"]: j for j in jobs}
    plan = build(SRC, [byid[k] for k in ids], wave)
    describe(SRC, plan)
    plan.update(
        commit=commit(), max_hours=hours, max_workers=cap, allocation=sha(P / "allocation.json")
    )
    assert_held(ids)
    sendlist(P / f"{wave}.files", plan["files"])
    path = P / f"{wave}.json"
    save(path, plan)
    print("Convey independently", wave, sha(path))


def closed(j, index):
    # A held calibration precludes its children. A held sender by itself
    # still permits the receiver's dense-bank comparison (extension.state).
    s = ledger(SRC, j)["status"]
    if s in ("held", "succeeded"):
        return True
    if s != "pending":
        return False
    deps = [j["dep"]]
    if j.get("sender"):
        deps.append(index[j["sender"]]["dep"])
    return any(d and ledger(SRC, index[d])["status"] == "held" for d in deps)


def seal_and_wait(jobs):
    """Retain the original lease through remote post scoring so transfer cannot exit early."""
    ids = read(P / "allocation.json")["jobs"]
    index = {j["id"]: j for j in jobs}
    with lock(SRC / M / "scheduler.lock", False) as lease:
        assert_held(ids["B"])
        check((P / "A.accepted").exists(), "return A before sealing")
        for j in jobs:
            if j["id"].startswith("e1-") and j["branch"] not in ("post", "post-seal"):
                check(closed(j, index), "unresolved first phase " + j["id"])
        key = "e1-post-seal-all"
        check(
            read(CONTROL)["dispatch"] == "run" and key not in read(CONTROL)["m12_hold"],
            "administrative hold",
        )
        status = ledger(SRC, index[key])["status"]
        if status == "pending":
            (SRC / M / key).mkdir(exist_ok=True)
            import os

            env = dict(
                os.environ,
                M12_JOB=key,
                CUDA_VISIBLE_DEVICES="",
                QN_PANEL="pythia",
                OPENBLAS_NUM_THREADS="1",
            )
            now = time.time()
            save(
                SRC / M / key / "ledger.json",
                {"status": "running", "start": now, "updated": now, "gpu": "cpu"},
            )
            subprocess.run(
                [SRC / ".venv/bin/python", "-m", "M12.extension", key],
                cwd=SRC,
                env=env,
                check=True,
                pass_fds=(lease.fileno(),),
            )
        check(ledger(SRC, index[key])["status"] == "succeeded", "seal did not succeed")
        print(
            "Bank sealed. Release B in another terminal. Waiting for verified return.", flush=True
        )
        while not (P / "B.post.accepted").exists():
            time.sleep(20)
        check(
            all(
                ledger(SRC, index[k])["status"] in ("succeeded", "held")
                for k in ids["B"]
                if index[k]["branch"] == "post"
            ),
            "incomplete B",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["bootstrap", "preview", "reserve", "release", "seal", "accept"]
    )
    parser.add_argument("--wave", choices=WAVES)
    parser.add_argument("--park-joint", action="store_true")
    parser.add_argument("--hours", type=int)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--digest")
    parser.add_argument("--post-only", action="store_true")
    args = parser.parse_args()
    jobs = registered(SRC)
    if args.action == "bootstrap":
        files = common(SRC, set(read(SRC / BASES)))
        save(P / "bootstrap.json", files)
        sendlist(P / "bootstrap.files", files)
        print("Bootstrap", sha(P / "bootstrap.json"))
        return
    if args.action == "preview":
        a = build(SRC, choose(SRC, jobs, "A", args.park_joint), "A", preview=True)
        describe(SRC, a)
        print(
            "B candidates", len(choose(SRC, jobs, "B", False)), "conditional on later sealed roster"
        )
        # Pre-stage existing endpoints to shorten the eventual sync. No assignments or post-test data.
        files = {**a["files"], **common(SRC, set(read(SRC / BASES)))}
        for j in jobs:
            if j["branch"] == "post" and j["old"]:
                for r in j["refs"].values():
                    if r:
                        files[str(Path(r["path"]).relative_to(SRC))] = r["hash"]
        save(
            P / "prestage.files", ("".join(n + "\n" for n in sorted(files))).encode(), replace=True
        )
        print("Prestage GB", sum((SRC / p).stat().st_size for p in files) / 1e9)
        return
    if args.action == "seal":
        return seal_and_wait(jobs)
    with lock(P / "local.lock"):
        if args.action == "reserve":
            return reserve(jobs, args.park_joint)
        check(args.wave, "--wave required")
        if args.action == "release":
            check(args.hours and args.cap, "explicit per-wave approval required")
            return release(jobs, args.wave, args.hours, args.cap)
        from .results import accept

        accept(SRC, args.wave, args.digest, holds, args.post_only)


if __name__ == "__main__":
    main()
