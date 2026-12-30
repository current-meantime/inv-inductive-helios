# Helios operator

Use one trusted submit operator. Confirm the B200 holds and clean main commit, owner-approved wave budget and cap, independent digest, available quota and actual model access. The first release is private/A.json, the second private/B.json. No token, private key or grant authorization is stored in Git. Each SHA-256 must come independently from the authenticated B200 operator. A digest supplied only with a file cannot authenticate it.

On login use the lightweight submit environment created in commissioning. This keeps the ARM venv off the login CPU. Run full verification on a compute node before each wave. Bill verification separately.

```bash
py=private/submit/bin/python
w=A
sbatch slurm/job.sbatch verify "$w" "$INDEPENDENT_RELEASE_SHA256"
```

Check the actual Slurm exit and private/$w/approved.json. Compare with the independent hash and bench receipts. Check hpc-fs, hpc-grants, squeue and other project reservations. Set AVAILABLE_GB and AVAILABLE_INODES to the **additional** headroom after inputs, Dynamics planned writes and other commitments. The capacity check budgets the maximum 100 MB per remaining task and a shared margin. Underlying filesystem free bytes alone cannot establish quota headroom.

```bash
"$py" -m relay.control "$w" run --cap 1 --gb "$AVAILABLE_GB" --inodes "$AVAILABLE_INODES"
"$py" -m relay.pool submit "$w" 1 180
"$py" -m relay.pool status "$w"
squeue -u "$USER" -p plgrid-gpu-gh200
```

Each submission requests N additional one-GPU tasks for the stated minutes. One worker per GPU. Check the first committed task, signed evidence, memory, throughput, interruption behavior and other workload impact before increasing the cap. Only ramp within grant approval and sustained eligible backlog, for example to 4, then 8, 16, 32 and onward as justified. A cap is specific to this project. Include the other agent's consumption separately. Use the same control command with the new cap and refreshed headroom, then submit only the additional slots needed. Prefer 3–6 hour waves, allowing at least one full longest shard plus drain margin. Refresh the capacity check within six hours or workers drain. To drain sooner use

```bash
"$py" -m relay.control "$w" drain
```

Review private/$w/QUEUE.md after each status refresh, Slurm outputs and private/$w/{done,failed,budget.json}. The ETA uses completed task seconds divided by the requested cap. Report running and pending counts separately. Do not equate array size with active GPUs. After each full array terminates reconcile with Slurm, including array element IDs. The wrapper reserves full minutes before submission and credits only verified terminal unused time, conservatively rounded up. Recheck actual grant debits. A rejected or ambiguous submission keeps its reservation for manual reconciliation. Never issue a replacement until the job ID is resolved. No unapproved extension of the cap.

```bash
"$py" -m relay.pool close "$w" "$ARRAY_JOB_ID"
```

Task locks are kernel leases inherited by children. SIGUSR1 requests drain. A hard timeout leaves a finished archive recoverable or an uncommitted independent task eligible for replay. A nonzero child exit writes a failure record and halts that worker. Other eligible tasks can continue. Rank waits for post closure. Investigate every failed task. For a confirmed infrastructure-only interruption, drain, verify all related allocations are terminal and the claim is free, preserve logs and move only that failed marker into a dated incident directory with the reason and owner review. Re-submit through the wrapper. A changed input, numerical check failure or scientific hold never qualifies for automatic retry. Review any code change as a coordinated successor release.

For B use w=B and the new digest, approval and limits. Check inputs again. As soon as post is closed, follow [the separate return instructions](05-return.md). Keep scratch until verified acceptance and archival disposition.
