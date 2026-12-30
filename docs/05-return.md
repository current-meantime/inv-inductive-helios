# Returning results

Each task yields a checked ZIP below 100 MB, including predictions and continuous evidence. Weights and optimizers never return. Use a compute allocation to hash large result sets when required by site policy. Run these commands on Helios in order, at the end of each indicated phase, from the checkout using the appropriate venv.

| When | Helios command | Index |
|---|---|---|
| A fully closed | `python -m relay.pool export A` | A/return/index.json |
| B post fully closed | `python -m relay.pool export-post B` | B/return/post.json |
| B rank fully closed | `python -m relay.pool export B` | B/return/index.json |

Send each printed index digest separately to the B200 operator, with the release hash, Git commit, actual GPU consumption, incidents and active queue state. Do not open scientific conclusions from incomplete groups.

On the original server run each pair only when its index is ready. Set the private sync variables as described in [B200 operations](03-original.md). Check project bytes and inodes before importing. Allow both incoming transport and expanded evidence. There is no automatic data deletion.

```bash
py=../inv-inductive/.venv/bin/python
bash slurm/sync.sh return-A
"$py" -m relay.local accept --wave A --digest "$A_RETURN_SHA256"

# After the separate seal and B release
bash slurm/sync.sh return-B
"$py" -m relay.local accept --wave B --post-only --digest "$POST_RETURN_SHA256"

# Once rank is complete
bash slurm/sync.sh return-B
"$py" -m relay.local accept --wave B --digest "$RANK_RETURN_SHA256"
```

The B post import releases the coordinator. Verify the original transfer waiter starts channel and scale jobs. If it already exited, inspect the lease and logs, confirm post closure and absence of an active supervisor, then restart the original command from inv-inductive with `.venv/bin/python -u -m M12.transfer_queue`. Keep rank IDs held through the last import. The existing completion waiter requires all 292 dispositions. Verify the completion transition and investigate execution failures before interpreting results.

Each index binds to a single approved release. The importer validates exact expected task coverage, digests, membership, shapes, reset evidence and untouched prefixes. It installs observations before publishing terminal ledgers. Repeating an interrupted import with identical bytes is supported. Preserve previous ledgers, manifest and checksums, including the count of earlier local episodes for each mixed-device job. Never alter original committed prefix files. Matching held groups remain held. Review exclusions, longitudinal trajectories, ARM versus B200 consistency and all paired uncertainty before the final report.

For the new episode format, the original task keys, raw labels and arrays remain available. Full joint solver metadata is inside audit_json. For a given original task key k, use token(tag,k) from relay.results. The stored paths have axes updating, polarity, time, query. Multiply the second polarity by −1 to recover its raw logits. Rank retains the original named logits arrays too. Historical local joint prefixes still use runs/qnative10 sidecars. Do not treat paths inside original scratch receipts as current filenames.

```python
import json
import numpy as np
with np.load(episode_path, allow_pickle=False) as data:
    audit = json.loads(data["audit_json"].tobytes())
    for name, row in audit.items():
        logs = row["record"]["logs"]
        paths = data[name + "-paths"]
```
