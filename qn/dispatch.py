"""One Linux supervisor. Each child inherits the lease and sees exactly one allocated GPU."""

import sys, subprocess, signal, fcntl, datetime, traceback
from .stage import *
from .share import bundle

CONTROL = HOME / "control.json"
WORK = HOME / "work"
CPU = {"select", "report"}
DONE = {"succeeded", "failed", "canceled", "excluded"}
JOBS = {}
for panel in PANELS:
    for k, (dep, page, minutes) in GRAPH.items():
        branch = k.split("-")[0]
        if panel == "pythia" and branch not in (
            "d5",
            "d6",
            "h",
            "select",
            "report",
        ):
            continue
        if panel != "pythia" and branch not in ("preflight", "o", "report"):
            continue
        deps = [] if dep in ("", "v") else [panel + "/" + dep]
        if k == "select":
            deps = [panel + f"/d{i}-score" for i in range(5, 7)]
        if k == "report":
            deps = [x for x in JOBS if x.startswith(panel + "/")]
        JOBS[panel + "/" + k] = (branch.upper() if panel == "pythia" else panel, deps, minutes)


def config():
    cfg = parse(CONTROL)
    expected = {b for k, (b, d, t) in JOBS.items() if k.split("/")[1] not in CPU}
    require(
        cfg["dispatch"] in ("run", "pause", "drain") and set(cfg["branches"]) == expected,
        "invalid control branches or dispatch",
    )
    for ids in [cfg["allowed_gpus"], *cfg["branches"].values()]:
        require(
            isinstance(ids, list)
            and all(type(i) == int and 0 <= i <= 7 for i in ids)
            and len(ids) == len(set(ids)),
            "GPU IDs must be unique integers 0..7",
        )
    for k in ["max_jobs_per_gpu", "min_free_vram_mib", "disk_reserve_gib"]:
        require(type(cfg[k]) == int and cfg[k] > 0, "invalid " + k)
    for k in ["hold_jobs", "cancel_jobs"]:
        require(isinstance(cfg[k], list) and set(cfg[k]) <= set(JOBS), "unknown job")
    return cfg


def route(cfg, name):
    ids = cfg["branches"][JOBS[name][0]]
    visible = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(8)))).split(",")
    return [i for i in ids if i in cfg["allowed_gpus"] and str(i) in visible]


def statefile(name):
    panel, k = name.split("/")
    return WORK / panel / "ledger" / (k + ".json")


def read(name):
    f = statefile(name)
    return parse(f) if f.exists() else dict(status="pending", cursor=0, total=None, seconds=0)


def save(name, row, **changes):
    row.update(changes, stamp=time.time())
    write(statefile(name), row)


def availability(cfg, name, rows):
    panel, k = name.split("/")
    b, deps, _ = JOBS[name]
    if name in cfg["cancel_jobs"]:
        return "canceled", "revoked"
    if name in cfg["hold_jobs"]:
        return "held", "manual"
    if not (WORK / panel / DOC / "manifest.sha256").exists():
        return "held", "prepare panel"
    if k not in CPU and any(rows[j]["status"] in DONE - {"succeeded"} for j in deps):
        return "excluded", "dependency unavailable"
    if any(rows[j]["status"] not in DONE for j in deps):
        return "waiting", "dependencies"
    if k == "select" and not (HOME / "share/discovery/ready.json").is_file():
        return "held", "await local D1–D4 measurements"
    if cfg["dispatch"] != "run":
        return "held", cfg["dispatch"]
    if k not in CPU and not route(cfg, name):
        return "held", "no GPU assigned"
    if shutil.disk_usage(HOME).free < cfg["disk_reserve_gib"] * 2**30:
        return "held", "disk reserve"
    return "ready", ""


def child(name):
    panel, k = name.split("/")
    os.environ["QN_PANEL"] = panel
    os.chdir(WORK / panel)
    row = read(name)
    before = row["seconds"]
    start = time.monotonic()
    stop = []

    def pause(*args):
        stop.append(True)

    signal.signal(signal.SIGTERM, pause)
    signal.signal(signal.SIGINT, pause)
    try:
        lock = parse(DOC / "manifest.sha256")
        require(
            lock["code"] == codehash() and lock["panel"] == panel,
            "locked source or software changed",
        )
        for p, h in lock["files"].items():
            require(digest(p) == h, "changed input " + p)
        if k not in CPU:
            import torch

            require(torch.cuda.device_count() == 1, "expected exactly one GPU")
            for key, source in lock["models"].items():
                require(check(key) == source, "model changed")
        records = {n.split("/")[1]: read(n) for n in JOBS if n.startswith(panel + "/")}
        if panel == "pythia" and k in CPU:
            from .handoff import receive

            records.update(receive(k == "select"))
        for dep in JOBS[name][1]:
            r = read(dep)
            if r["status"] == "succeeded":
                verify(r["state"])
        if k.startswith("h-"):
            verify(records["select"]["state"])
            require(
                digest(DOC / "SELECTED.md") == result("select")["commitment"], "selection changed"
            )
        for ref in row.get("commits", []):
            verify(ref)
        import importlib

        mod = (
            "report"
            if k in CPU
            else "olmo"
            if k in ("preflight", "o-pilot")
            else "fit"
            if k.endswith(("-teachers", "-students"))
            else "score"
        )
        run = importlib.import_module("qn.n10_" + mod).run
        for u in run(records, k, row["cursor"]):
            verify(u.state)
            row.setdefault("commits", []).append(u.state)
            final = u.cursor == u.total
            if final and k == "report":
                bundle(panel, DOC)
            status = "succeeded" if final else "running"
            if not final:
                try:
                    cfg = config()
                    if name in cfg["cancel_jobs"]:
                        status = "canceled"
                    elif (
                        stop
                        or cfg["dispatch"] == "pause"
                        or name in cfg["hold_jobs"]
                        or row["gpu"] not in route(cfg, name)
                        or shutil.disk_usage(HOME).free < cfg["disk_reserve_gib"] * 2**30
                    ):
                        status = "paused"
                except Exception:
                    status = "paused"
            save(
                name,
                row,
                status=status,
                cursor=u.cursor,
                total=u.total,
                state=u.state,
                seconds=before + time.monotonic() - start,
                reason=u.metric["progress"],
            )
            if status != "running":
                return
        raise RuntimeError("missing final commit")
    except BaseException as exc:
        save(name, row, status="failed", reason=str(exc), seconds=before + time.monotonic() - start)
        raise


def render(rows, error=""):
    now = time.time()
    lines = [
        "# QNative 10 cluster",
        datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        + f" · {shutil.disk_usage(HOME).free / 2**30:.1f} GiB free · {sum(r['seconds'] for r in rows.values()) / 3600:.2f} committed job hours",
        error,
        "[Routing](control.json) · [Recovery](AGENTS.md) · [Exports](share/)",
        "Estimates are per stage. Concurrent durations overlap. Scientific holds can finish successfully with a hold reason.",
        "Job | Status | GPU | Cursor | Active min | Est. min left | Updated | Detail | Dependencies",
        "---|---|---|---|---|---|---|---|---",
    ]
    for name, r in rows.items():
        panel, k = name.split("/")
        seconds = r["seconds"] + (max(0, now - r["stamp"]) if r["status"] == "running" else 0)
        i, n = r["cursor"], r["total"]
        left = (
            0 if r["status"] in DONE else (n - i) * seconds / i / 60 if i and n else JOBS[name][2]
        )
        stamp = time.strftime("%m-%d %H:%M", time.localtime(r["stamp"])) if "stamp" in r else "-"
        dependencies = ", ".join(JOBS[name][1]) or "-"
        msg = r.get("reason", "").replace("|", "/").replace("\n", " ")[:180]
        lines.append(
            f"[{name}](work/{panel}/tracking/qnative10/{GRAPH[k][1]}.md) | {r['status']} | {r.get('gpu', '-')} | {i}/{n or '?'} | {seconds / 60:.1f} | {left:.1f} | {stamp} | {msg} | {dependencies}"
        )
    atomic(HOME / "QUEUE.md", "\n\n".join(lines[:5]) + "\n\n" + "\n".join(lines[5:]) + "\n")


def inventory():
    """Join compute PIDs by UUID because nvidia-smi process rows omit the index."""
    def query(fields):
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        return [line.split(",") for line in raw.splitlines() if line.strip()]

    cards = {}
    free = {}
    for index, uuid, mib in query("gpu=index,uuid,memory.free"):
        cards[uuid.strip()] = int(index)
        free[int(index)] = int(mib)
    require(free, "no GPUs reported")
    processes = {i: set() for i in free}
    for uuid, pid in query("compute-apps=gpu_uuid,pid"):
        processes[cards[uuid.strip()]].add(int(pid))
    return free, processes


def choose_gpu(cfg, ids, active, free, processes):
    """Treat every compute PID outside this supervisor as another user's job."""
    choices = []
    for i in ids:
        if i not in free or free[i] < cfg["min_free_vram_mib"]:
            continue
        own = {p.pid for p, gpu in active.values() if gpu == i}
        # Wait for CUDA initialization before admitting a second job on this card.
        if len(own) >= cfg["max_jobs_per_gpu"] or not own <= processes[i]:
            continue
        choices.append((bool(processes[i] - own), len(own), -free[i], i))
    return min(choices)[-1] if choices else None


def main(plan=False):
    WORK.mkdir(exist_ok=True)
    guard = (WORK / "scheduler.lock").open("a")
    if not plan:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = {}
    stop = []

    def shutdown(*args):
        stop.append(True)
        for proc, gpu in active.values():
            proc.terminate()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    while True:
        rows = {name: read(name) for name in JOBS}
        for name, (proc, gpu) in list(active.items()):
            if proc.poll() is not None:
                del active[name]
                rows[name] = read(name)
                if rows[name]["status"] == "running":
                    save(
                        name,
                        rows[name],
                        status="failed",
                        reason=f"worker exit {proc.returncode}, inspect log",
                    )
        try:
            cfg = config()
        except Exception as e:
            render(rows, "Invalid control. Dispatch suspended. " + str(e))
            if plan or not active:
                raise
            time.sleep(5)
            continue
        free = None
        waiting = False
        error = ""
        for name, row in rows.items():
            if name in active or row["status"] in DONE:
                continue
            if plan and row["status"] == "running":
                continue
            state, why = availability(cfg, name, rows)
            row.update(status=state, reason=why)
            if state in DONE and not plan:
                save(name, row)
            if state != "ready" or stop or plan:
                continue
            panel, k = name.split("/")
            gpu = "cpu"
            if k not in CPU:
                if free is None:
                    try:
                        free, processes = inventory()
                        error = "GPU snapshot (free MiB / compute processes) · " + " · ".join(
                            f"{i}: {free[i]} / {len(processes[i])}"
                            for i in cfg["allowed_gpus"] if i in free
                        )
                    except Exception as e:
                        free, processes = {}, {}
                        error = "GPU inventory failed " + str(e)
                        print(error, file=sys.stderr, flush=True)
                gpu = choose_gpu(cfg, route(cfg, name), active, free, processes)
                if gpu is None:
                    waiting = True
                    row["reason"] = "waiting for assigned GPU capacity"
                    continue
                free[gpu] = 0  # allow process memory accounting to settle before co-location
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="" if gpu == "cpu" else str(gpu),
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                QN_PANEL=panel,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                TOKENIZERS_PARALLELISM="false",
            )
            log = WORK / (name.replace("/", "-") + ".log")
            save(name, row, status="running", gpu=gpu, attempt=row.get("attempt", 0) + 1)
            with log.open("a") as f:
                p = subprocess.Popen(
                    [sys.executable, "-u", "-m", "qn.dispatch", "child", name],
                    cwd=HOME,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    pass_fds=(guard.fileno(),),
                )
            active[name] = (p, gpu)
        render(rows, error)
        if plan or not active and (not waiting or stop):
            break
        time.sleep(8)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "child":
        child(args[1])
    elif args in (["run"], ["plan"]):
        main(args == ["plan"])
    else:
        raise SystemExit("run | plan")
