# B200 operator

Run these commands from the **companion root** on the original server. The helper uses the pinned sibling path and original virtual environment. Read-only setup does not reserve anything.

```bash
umask 077
py=../inv-inductive/.venv/bin/python
"$py" -m relay.audit
"$py" -m relay.local bootstrap
"$py" -m relay.local preview --park-joint
"$py" -m relay.forecast --speed 2
```

Set M12_HOST to the authorized user@transfer-host, M12_DATA to the absolute Helios scratch project path and M12_REPO to the absolute Helios clone path. Confirm the host fingerprint independently and check directories with the agent. Use the operator's approved SSH route, never copy keys. Set permissions privately. Review private/bootstrap.files and private/prestage.files. The latter is optional and saves time during commissioning. It includes existing trained weights for evaluation, so coordinate private access and capacity first.

```bash
bash slurm/sync.sh bootstrap
bash slurm/sync.sh prestage
```

Send the bootstrap SHA-256 separately. No production authorization accompanies a file list. The code pins the input manifests and the staged bytes are checked on Helios. No automatic transfer or deletion. Rerunning the same sync resumes partial transfers. Investigate checksum mismatches and correct the exact destination object through the authorized route.

## Only after coordination

Confirm owner authority for the specific GPU budgets and concurrency. Keep one operator editing control.json. Confirm the original extension, transfer waiter and completion waiter are healthy and set to run. Inspect the current queue. Use the following once when ownership is ready. The park switch requests normal episode-boundary pauses on active joint evaluations only. Omit it to leave active joint workers entirely local, with potentially several extra days of delay.

```bash
"$py" -m relay.local reserve --park-joint
```

This adds the full proposed A and B identifiers to m12_hold, preserving other fields. Do not manually clear holds. Wait at least two fresh queue refreshes and verify that affected children have exited, including final ledger and progress timestamps. A race, an unexpected completion or a gap in a parked prefix blocks release. Before any release exists the B200 operator may reconcile a race by documenting the offending IDs and reverting only this allocation's holds under exclusive control, preserving the allocation under a new audit name, then reserving afresh. After release never reclaim ownership based on elapsed time. Require documented remote shutdown, no live or queued workers, a result inventory and explicit ownership reconciliation before any reassignment.

```bash
"$py" -m relay.local release --wave A --hours "$APPROVED_A_HOURS" --cap "$APPROVED_A_GPUS"
bash slurm/sync.sh A
```

Send the release hash, commit and owner-approved limits through the independent operator channel. Preserve the original checkout and manifests until complete. Do not change the companion commit during a release. Never run an unguarded post-seal while holds are active.

## The seal

The stock extension exits when only held work remains. It skips post scoring when m12_hold is nonempty. The transfer waiter, in turn, checks post closure as soon as the bank exists and the scheduler lease is free. To prevent early exit, import A as in [return](05-return.md), let all local first-phase jobs finish, verify the extension has exited, and run the following in a persistent original-host session.

```bash
"$py" -u -m relay.local seal
```

The coordinator checks every first-phase disposition and holds the original lease through the post return. It invokes only the locked CPU post-seal job. Unresolved failures block it. Once it reports a sealed bank, in another shell release B. Keep the coordinator running.

```bash
py=../inv-inductive/.venv/bin/python
"$py" -m relay.local release --wave B --hours "$APPROVED_B_HOURS" --cap "$APPROVED_B_GPUS"
bash slurm/sync.sh B
```

Return post first, then rank. If the coordinator is interrupted, verify its lease and the actual post-seal ledger before resuming the same command. An already successful bank is reused. Investigate a nonterminal CPU seal before taking any further action. Never draw replacement entropy.
