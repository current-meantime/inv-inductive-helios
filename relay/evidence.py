"""Pack scientific observations once per episode and verify every reset log before discarding scratch.

qn.n10_measure writes four resumable path records per solve and copies their
numerical logs into the solver record. The solver also contains polarity-aligned
paths. Compare exact bits before using those to represent raw paths. Preserve
rank's additional named arrays for existing readers. Never retain step weights.
"""

import json

import numpy as np

from . import check, read, sha
from .results import KEYS, token

SIGNS = ("-0-0", "-0-1", "-1-0", "-1-1")


def pack(folder, tag, rows, rank):
    audit = {}
    for k in KEYS:
        t = token(tag, k)
        record = read(folder / (t + ".json"))
        file = folder / (t + ".npz")
        check(sha(file) == record["raw"]["hash"], "solver archive mismatch")
        with np.load(file, allow_pickle=False) as z:
            fields = {key: z[key] for key in z.files}
        check(set(fields) == {"pred", "paths", "gap", "labels"}, "unexpected solver payload")
        for field, x in fields.items():
            rows[t + "-" + field] = x
        check(
            np.array_equal(fields["pred"], rows[k][:-1])
            and np.array_equal(fields["labels"], rows[k][-1]),
            "episode mismatch",
        )
        receipts = []
        for i, suffix in enumerate(SIGNS):
            stem = t + suffix
            trajectory = read(folder / (stem + ".trajectory"))
            raw = trajectory.pop("raw")
            check(trajectory == record["logs"][i], "unique path metadata")
            p = folder / (stem + ".npz")
            check(sha(p) == raw["hash"], "path checksum")
            with np.load(p, allow_pickle=False) as z:
                check(z.files == ["logits"], "unexpected trajectory payload")
                logits = z["logits"]
            aligned = fields["paths"][i // 2, i % 2]
            restored = -aligned if i % 2 else aligned
            check(
                restored.dtype == logits.dtype
                and restored.shape == logits.shape
                and restored.tobytes() == logits.tobytes(),
                "path reconstruction failed",
            )
            if rank:
                rows[stem + "-logits"] = logits
            receipts.append(raw)
        audit[t] = {"record": record, "trajectory_sources": receipts}
    # uint8 inside the existing lossless NPZ needs no pickle, separate inodes
    # or second copy of the full episode. Digests refer to original scratch objects.
    rows["audit_json"] = np.frombuffer(
        json.dumps(audit, separators=(",", ":"), allow_nan=False).encode(), dtype=np.uint8
    )


def verify(q, tag, rank):
    audit = json.loads(q["audit_json"].tobytes())
    check(set(audit) == {token(tag, k) for k in KEYS}, "missing audit")
    for k in KEYS:
        t = token(tag, k)
        payload = audit[t]
        record = payload["record"]
        check(
            len(payload["trajectory_sources"]) == len(record["logs"]) == 4,
            "incomplete recovery evidence",
        )
        paths = q[t + "-paths"]
        check(
            paths.shape == (2, 2, 6, q[k].shape[-1]) and np.isfinite(paths).all(),
            "invalid predictions",
        )
        check(
            np.array_equal(q[t + "-pred"], q[k][:-1])
            and np.array_equal(q[t + "-labels"], q[k][-1]),
            "target mismatch",
        )
        check(q[t + "-gap"].shape == q[k][-1].shape, "native gap dimensions")
        for i, suffix in enumerate(SIGNS):
            log = record["logs"][i]
            check(
                log["reset"] and log["cursor"] == len(log["loss"]) == len(log["norm"]) == 12,
                "missing reset evidence",
            )
            if rank:
                x = paths[i // 2, i % 2]
                check(
                    q[t + suffix + "-logits"].tobytes() == (-x if i % 2 else x).tobytes(),
                    "raw trajectory",
                )
