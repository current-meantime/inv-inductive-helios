# Markets 12 on Helios

This repository runs selected downstream evaluations of the inductive-bias campaign. Scientific ownership stays with the original B200 supervisor until it holds exact job IDs and releases a pinned manifest. There is no grant authorization in this repository.

| Read in order | Purpose |
|---|---|
| [Campaign and split](docs/01-scope.md) | Scientific question, scope, known limitations and dependencies |
| [Helios commissioning](docs/02-commission.md) | Private clone, allowed transfers, ARM setup, test and time the real solver |
| [B200 operations](docs/03-original.md) | Prepare inputs, reserve ownership, release and seal |
| [Helios operations](docs/04-production.md) | Verified admission, Slurm arrays, budget, controls, monitoring and recovery |
| [Return and audit](docs/05-return.md) | Two checkpoints in wave B, result-only import and final local dependencies |
| [Capacity and ETA](docs/06-capacity.md) | Benchmarks, scheduling scenarios and storage choices |
| [Message for the new agent](START_HERE.md) | Initial instructions ready to send |

Use a private repository. The original source fingerprint is in [origin.json](origin.json). The science modules are byte-matched copies of the dependencies used here. All new execution and transfer code is in `relay/` and `slurm/`. Never run the legacy supervisors from this clone. Model data, production test sets, job assignments, logs, receipts, Slurm output and results are excluded from Git. The private rsync transfer is required.

This is separate from Dynamics on Helios. Do not copy its environment, modify its allocation, or touch its scratch directory.
