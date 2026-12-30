"""Estimate remaining GPU demand from the live M12 planner and optional GH200 timings.

The old ETA schedules large groups in registry order. Here we pool independent
episode blocks and preserve phase barriers. This is a lower bound before Slurm
waits, retry, validation, staging, idle tails and incomplete local saturation.
"""

import argparse
import sys

from . import P, check, read
from .plan import ORIGIN, Path, choose, ledger, registered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--speed",
        type=float,
        required=True,
        help="assumed speedup over local worker for unbenchmarked operations",
    )
    parser.add_argument("--gpus", type=int, nargs="+", default=[24, 48, 64, 96])
    parser.add_argument("--olmo", type=float, help="measured seconds per complete joint episode")
    parser.add_argument("--llama", type=float)
    parser.add_argument("--pythia", type=float)
    parser.add_argument("--local", type=int, default=13, help="effective local workers")
    args = parser.parse_args()
    src = Path(ORIGIN["project"])
    # Load the original estimator with its own HOME, never the Helios code copy.
    sys.path.insert(0, str(src))
    from M12.eta import workload

    from M12.common import W, parse

    jobs = registered(src)
    sources = {j["id"]: j["branch"] for j in jobs}
    check(args.local > 0 and args.speed > 0 and min(args.gpus) > 0, "positive capacity required")
    if (P / "allocation.json").exists():
        remote = set(read(P / "allocation.json")["jobs"]["A"])
        print("Original host ledgers only. Use Helios status for unimported progress.")
    else:
        remote = {j["id"] for j in choose(src, jobs, "A", True)}
    categories = {k: 0.0 for k in ("A", "local", "post", "rank", "transfer", "tail")}
    measurements = {"olmo": args.olmo, "llama": args.llama}
    for j in jobs + parse(W / "completion-v1/jobs.json"):
        b = j["branch"]
        k = j["model"]
        cat = (
            "A"
            if j["id"] in remote
            else b
            if b in ("rank", "post")
            else "local"
            if j["id"].startswith("e1-")
            else "transfer"
            if b in ("channel", "scales")
            else "tail"
        )
        n = workload(j, sources) / 60
        if cat in ("A", "post", "rank"):
            n /= args.speed
            seconds = measurements.get(k, args.pythia)
            if seconds and b in ("rank", "joint") and n:
                episodes = 256 * (10 if b == "rank" else len(j["refs"]))
                if ledger(src, j)["status"] == "running":
                    episodes -= parse(W / j["id"] / "progress.json")["i"]
                n = episodes * seconds / 3600 + (40 / 60 / args.speed if b == "rank" else 0)
        categories[cat] += n
    print(
        "Remote GPU-hours and local worker-hours", {k: round(v, 1) for k, v in categories.items()}
    )
    print("Remote GPUs | phase A with local workers | post + rank | local tail | total h")
    for count in args.gpus:
        first = max(categories["local"] / args.local, categories["A"] / count)
        second = categories["post"] / count + max(
            categories["rank"] / count, categories["transfer"] / args.local
        )
        tail = categories["tail"] / args.local
        print(
            count, *[round(x, 1) for x in (first, second, tail, first + second + tail)], sep=" | "
        )


if __name__ == "__main__":
    main()
