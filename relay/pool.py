"""One worker per GH200. An inherited task lock protects output until the child exits.

Slurm reservations count full requested GPU time. A hard kill releases claims
only once all holders exit. A scientific or integrity failure requires review.
"""

import argparse
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time

from . import ROOT, WAVES, P, check, commit, lock, read, safe, save, sha
from .plan import ORIGIN


def authorize(wave, digest):
    path = P / f"{wave}.json"
    check(sha(path) == digest, "wrong independent release digest")
    plan = read(path)
    check(plan["wave"] == wave and plan["commit"] == commit(), "wrong wave or revision")
    for f, h in plan["files"].items():
        check(sha(ROOT / safe(f)) == h, "invalid input " + f)
    for f, h in ORIGIN["code"].items():
        check(sha(ROOT / f) == h, "changed solver " + f)
    models = {g["model"] for g in plan["groups"].values()}
    fixtures = {}
    for k in sorted(models):
        receipts = sorted(P.glob("bench-" + k + "-*.json"))
        check(receipts, "missing commissioning " + k)
        r = read(receipts[-1])
        check(
            r["commit"] == plan["commit"]
            and r["key"] == k
            and "GH200" in r["hardware"]["model"]
            and len(r["episode"]) == 2
            and min(r["episode"]) > 0,
            "wrong fixture " + k,
        )
        fixtures[k] = sha(receipts[-1])
    check(shutil.which("zstd"), "missing zstd")
    check(len(set(map(tuple, plan["tasks"]))) == len(plan["tasks"]), "duplicate tasks")
    check(all(g["branch"] in WAVES[wave] for g in plan["groups"].values()), "invalid scope")
    if wave == "B":
        check(
            read(P / "A.json")["allocation"] == plan["allocation"]
            and (P / "A/return/index.json").is_file(),
            "A release not closed",
        )
    save(P / wave / "approved.json", {"release": digest, "fixtures": fixtures})
    print("Verified. Set control and submit a pilot separately.", len(plan["tasks"]))


def authority(wave):
    digest = read(P / wave / "approved.json")["release"]
    path = P / f"{wave}.json"
    check(sha(path) == digest, "release changed")
    plan = read(path)
    check(plan["wave"] == wave and plan["commit"] == commit(), "source mismatch")
    return plan, digest


def control(wave):
    c = read(P / wave / "control.json")
    check(
        c["dispatch"] in ("run", "drain") and type(c["cap"]) == int and c["cap"] > 0,
        "invalid controls",
    )
    check(
        c["capacity_checked"] <= time.time() < c["capacity_checked"] + 6 * 3600,
        "refresh scratch and budget check",
    )
    return c


def submit(wave, n, minutes):
    plan, digest = authority(wave)
    base = P / wave
    with lock(base / "submit.lock"):
        c = control(wave)
        check(
            c["dispatch"] == "run"
            and 0 < n <= c["cap"] <= plan["max_workers"]
            and 1 <= minutes <= 2880,
            "allocation outside approval",
        )
        budget = base / "budget.json"
        rows = read(budget) if budget.exists() else {}
        check(
            sum(r["reserved"] for r in rows.values()) + n * minutes <= plan["max_hours"] * 60,
            "GPU budget exhausted",
        )
        check(
            n + sum(r["workers"] for r in rows.values() if "closed" not in r) <= c["cap"],
            "too many outstanding workers",
        )
        if not rows:
            check(n == 1, "one pilot first")
        token = secrets.token_hex(12)
        # Debit before sbatch. A scheduler timeout is ambiguous. Never free
        # that reservation until Slurm accounting resolves submission.
        rows[token] = {"workers": n, "minutes": minutes, "reserved": n * minutes, "release": digest}
        save(budget, rows, replace=True)
        job = (
            subprocess.check_output(
                [
                    "sbatch",
                    "--parsable",
                    f"--array=0-{n - 1}",
                    f"--time={minutes}",
                    "slurm/job.sbatch",
                    "worker",
                    wave,
                    token,
                ],
                text=True,
            )
            .strip()
            .split(";")[0]
        )
        check(job.isdecimal(), "unrecognized sbatch response")
        rows[token]["array"] = job
        save(budget, rows, replace=True)
        print(job, token, "reserved GPU-minutes", sum(r["reserved"] for r in rows.values()))


def close(wave, job):
    """Only credit unused minutes after every array element is terminal."""
    base = P / wave
    with lock(base / "submit.lock"):
        budget = base / "budget.json"
        rows = read(budget)
        r = next(r for r in rows.values() if r.get("array") == job)
        check("closed" not in r, "already closed")
        out = subprocess.check_output(
            [
                "sacct",
                "-X",
                "-nP",
                "-j",
                job,
                "--format=JobIDRaw,JobID%50,State%30,ElapsedRaw,Restarts",
            ],
            text=True,
        )
        receipts = {}
        for line in out.splitlines():
            _raw, name, state, elapsed, restarts = line.split("|")
            check(
                state.split()[0]
                in ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL")
                and int(restarts) == 0,
                "active or restarted array",
            )
            check(name not in receipts, "duplicate Slurm record")
            receipts[name] = max(1, (int(elapsed) + 59) // 60)
        check(
            set(receipts) == {f"{job}_{i}" for i in range(r["workers"])},
            "incomplete array accounting",
        )
        r.update(closed=receipts, reserved=sum(receipts.values()))
        save(budget, rows, replace=True)
        print(
            "Cumulative GPU-minutes charged or reserved", sum(x["reserved"] for x in rows.values())
        )


def worker(wave, token):
    plan, digest = authority(wave)
    base = P / wave
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    r = read(base / "budget.json")[token]
    for _ in range(60):
        if "array" in r:
            break
        time.sleep(1)
        r = read(base / "budget.json")[token]
    check(
        r.get("array") == job
        and 0 <= index < r["workers"]
        and r["release"] == digest
        and "closed" not in r,
        "unauthorized allocation",
    )
    check(
        os.environ["SLURM_JOB_PARTITION"] == "plgrid-gpu-gh200"
        and not int(os.environ.get("SLURM_RESTART_COUNT", "0")),
        "wrong partition or requeue",
    )
    check("M12_JOB" not in os.environ, "inherited local queue environment")
    stop = False

    def drain(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGUSR1, drain)
    todo = list(range(len(plan["tasks"])))
    # Keep a rolling window of unresolved tasks. Avoid scanning every output
    # on Lustre for every episode group.
    cursor = 0
    waiting = set()
    while (cursor < len(todo) or waiting) and not stop:
        c = read(base / "control.json")
        if c["dispatch"] == "drain" or time.time() >= c["capacity_checked"] + 6 * 3600:
            print("Draining on control or expired capacity check", flush=True)
            return
        control(wave)
        check(shutil.disk_usage(base).free > 100 * 10**9, "filesystem pressure")
        waiting = {i for i in waiting if not (base / "done" / f"{i}.json").exists()}
        while cursor < len(todo) and len(waiting) < plan["max_workers"] + 16:
            if not (base / "done" / f"{cursor}.json").exists():
                waiting.add(cursor)
            cursor += 1
        if not waiting:
            return
        pending = sorted(waiting)
        # Every post task must commit before starting rank. Do not silently
        # skip an upstream failure or issue a second claim on an active task.
        post = plan["groups"][plan["tasks"][pending[0]][0]]["branch"] == "post"
        claimed = False
        for i in pending:
            task = plan["tasks"][i]
            g = plan["groups"][task[0]]
            if post and g["branch"] == "rank":
                break
            if (base / "failed" / f"{i}.json").exists():
                continue
            done = base / "done" / f"{i}.json"
            from contextlib import ExitStack

            with ExitStack() as stack:
                try:
                    f = stack.enter_context(lock(base / "claims" / str(i), False))
                except BlockingIOError:
                    continue
                if done.exists() or (base / "failed" / f"{i}.json").exists():
                    continue
                claimed = True
                k = g["model"]
                env = dict(os.environ, QN_PANEL="pythia" if k.startswith("p") else k)
                print("Claim", i, task, flush=True)
                ret = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "relay.pool",
                        "child",
                        wave,
                        str(i),
                        token,
                        str(f.fileno()),
                    ],
                    check=False,
                    env=env,
                    pass_fds=(f.fileno(),),
                )
                if ret.returncode:
                    save(
                        base / "failed" / f"{i}.json",
                        {"job": job, "index": index, "code": ret.returncode, "task": task},
                    )
                    raise RuntimeError(f"review failed task {i}")
                check(done.exists(), "missing commit")
                break
        if not claimed:
            if post and any(
                plan["groups"][plan["tasks"][x][0]]["branch"] == "rank" for x in pending
            ):
                if any((base / "failed" / f"{x}.json").exists() for x in pending):
                    raise RuntimeError("unresolved post failure")
                time.sleep(20)
            else:
                return


def child(wave, i, token, fd):
    plan, digest = authority(wave)
    base = P / wave
    row = read(base / "budget.json")[token]
    check(
        row["array"] == os.environ["SLURM_ARRAY_JOB_ID"]
        and "closed" not in row
        and row["release"] == digest,
        "stale allocation",
    )
    check(
        os.path.samestat(os.fstat(fd), (base / "claims" / str(i)).stat()), "missing inherited claim"
    )
    # Recheck small inputs on every launch. The frozen loaders verify the
    # multi-GB weights for each subject independently.
    for p, h in plan["files"].items():
        if not p.startswith("models/") and not p.endswith((".pt", ".m12d")):
            check(sha(ROOT / safe(p)) == h, p)
    from .science import device, execute

    device()
    result = execute(plan, i)
    save(
        base / "done" / f"{i}.json",
        dict(result, release=digest, job=os.environ["SLURM_JOB_ID"], task=i),
    )


def status(wave):
    from collections import Counter

    plan, _digest = authority(wave)
    base = P / wave
    counts = Counter()
    times = Counter()
    for i, task in enumerate(plan["tasks"]):
        b = plan["groups"][task[0]]["branch"]
        counts[b, "total"] += 1
        path = base / "done" / f"{i}.json"
        if path.exists():
            counts[b, "done"] += 1
            seconds = read(path)["seconds"]
            if seconds is not None:
                times[b] += seconds
                counts[b, "timed"] += 1
        if (base / "failed" / f"{i}.json").exists():
            counts[b, "failed"] += 1
    rows = [
        "# Markets 12 on Helios",
        time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "",
        "Branch | Complete | Total | Failed | Mean seconds per completed task",
        "---|---:|---:|---:|---:",
    ]
    for b in WAVES[wave]:
        n = counts[b, "done"]
        rows.append(
            f"{b} | {n} | {counts[b, 'total']} | {counts[b, 'failed']} | {round(times[b] / counts[b, 'timed'], 1) if counts[b, 'timed'] else '–'}"
        )
    # ETA is conditional on the requested number of active workers. Avoid
    # extrapolating from an unrelated branch before its first timing sample.
    cap = read(base / "control.json")["cap"]
    for b in WAVES[wave]:
        left = counts[b, "total"] - counts[b, "done"]
        if left and counts[b, "timed"]:
            hours = times[b] / counts[b, "timed"] * left / 3600
            rows.append(
                f"\n{b} remaining estimate {hours:.1f} GPU-hours or {hours / cap:.1f} h at {cap} active GPUs. Task types and model mix can change."
            )
    print("\n".join(rows))
    save(base / "QUEUE.md", ("\n".join(rows) + "\n").encode(), replace=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["verify", "submit", "close", "worker", "child", "status", "export", "export-post"],
    )
    parser.add_argument("wave", choices=WAVES)
    parser.add_argument("values", nargs="*")
    args = parser.parse_args()
    w = args.wave
    v = args.values
    if args.action == "verify":
        authorize(w, *v)
    elif args.action == "submit":
        submit(w, *map(int, v))
    elif args.action == "close":
        close(w, *v)
    elif args.action == "worker":
        worker(w, *v)
    elif args.action == "child":
        child(w, int(v[0]), v[1], int(v[2]))
    elif args.action == "status":
        status(w)
    else:
        from .results import export

        export(w, args.action == "export-post")


if __name__ == "__main__":
    main()
