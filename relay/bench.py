"""Time a public, disposable joint episode twice, including reset, signs and full readouts."""

import os
import shutil
import sys
import tempfile
import time

from . import P, check, commit, save


def main(k):
    from pathlib import Path
    from unittest.mock import patch

    import numpy as np
    import torch

    from M12 import followup, readout
    from qn import n10_fit as fit
    from qn import n10_measure as measure

    from .science import device, encode, subject

    hardware = device()
    check(shutil.which("zstd"), "zstd is required")
    g = {"model": k, "branch": "joint", "subjects": {"fixture": {"kind": "dense", "ref": None}}}
    with tempfile.TemporaryDirectory() as tmp:
        head = commit()
        os.chdir(tmp)
        start = time.monotonic()
        d = subject("fixture", g, "fixture")
        base = fit.drift(d)
        e = next(readout.classify(321, "c"))
        times = []
        result = []
        load = time.monotonic() - start
        for i in range(2):
            folder = Path(str(i))
            folder.mkdir()
            t = time.monotonic()
            with patch.object(measure, "ROOT", folder):
                result.append(
                    followup.clean(d, "c", e, "commission", base, lambda x: encode(d, x), True)
                )
            torch.cuda.synchronize()
            times.append(time.monotonic() - t)
        check(len(result[0]) == 12, "missing controls")
        for key, x in result[0].items():
            check(
                np.isfinite(x).all() and np.array_equal(x, result[1][key]),
                "restart mismatch " + key,
            )
        receipt = {
            "commit": head,
            "key": k,
            "hardware": hardware,
            "load": load,
            "episode": times,
            "peak": torch.cuda.max_memory_allocated(),
            "probe": {s: v[:3, :3].tolist() for s, v in result[0].items()},
        }
        print(receipt)
        save(P / f"bench-{k}-{os.environ['SLURM_JOB_ID']}.json", receipt)


if __name__ == "__main__":
    main(sys.argv[1])
