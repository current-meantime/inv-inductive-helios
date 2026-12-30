"""Set a reviewed scratch allowance and concurrency limit, or drain at task boundaries.

The site quota is shared with Dynamics. Pass remaining GB after subtracting
other planned writes. Check hpc-fs and hpc-grants before each refresh.
"""

import argparse
import time

from . import P, check, read, save
from .pool import authority


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("wave", choices=["A", "B"])
    a.add_argument("action", choices=["run", "drain"])
    a.add_argument("--cap", type=int)
    a.add_argument("--gb", type=int)
    a.add_argument("--inodes", type=int)
    r = a.parse_args()
    p = P / r.wave / "control.json"
    if r.action == "drain":
        save(p, dict(read(p), dispatch="drain"), replace=True)
        return
    plan, _ = authority(r.wave)
    check(r.cap and 0 < r.cap <= plan["max_workers"], "cap outside release")
    # Inputs have been staged already. Use the enforced per-task size cap
    # and reserve temporary space for active workers, logs and receipts.
    remaining = len(plan["tasks"]) - len(list((p.parent / "done").glob("*.json")))
    check(r.gb and r.gb >= 100 + remaining * 0.1 + 2 * r.cap, "insufficient additional GB")
    check(r.inodes and r.inodes >= 10000 + 4 * remaining + 3000 * r.cap, "insufficient inodes")
    save(
        p,
        {
            "cap": r.cap,
            "dispatch": "run",
            "gb": r.gb,
            "inodes": r.inodes,
            "capacity_checked": time.time(),
        },
        replace=True,
    )


if __name__ == "__main__":
    main()
