# Commission on Helios

Follow [Cyfronet's Helios guide](https://docs.hpc.cyfronet.pl/supercomputers/helios). Login and GPU architectures differ. Use login only for setup, scheduling and lightweight metadata. Run numerical work, checksumming large collections and installation in suitable allocations. Obtain a separate Markets 12 commissioning allowance first.

On login, from the private clone at the following path, as the grant user, run

```bash
umask 077
export PROJECT_ROOT="$PLG_GROUPS_STORAGE/plgguseby/plgkaem/inv-inductive"
cd "$PROJECT_ROOT"
git status --short
git rev-parse HEAD
bash slurm/layout.sh
python3 -m venv private/submit
hpc-grants
hpc-fs
scontrol show partition plgrid-gpu-gh200
sacctmgr show assoc where user="$USER" format=Account%48,Partition%32,QOS%48,MaxJobs,MaxSubmit,GrpTRES
```

Return the printed absolute scratch path, checkout path and an approved transfer host. Use a private subdirectory with mode 0700. Keep the checkout and small private bootstrap manifest on group storage. Bulk data and returns use $SCRATCH/inv-inductive. No dependency on Dynamics files. Check current scratch expiry rules and retain verified evidence outside expiring scratch before expiry.

After receiving the bootstrap from the original server, independently compare the supplied checksum. Stage native uv under private/tooling/bin, or use a verified installed ARM binary. Make zstd available there too. Use an approved wheelhouse if necessary. A clean clone contains the frozen uv.lock. Preserve the original package pins. A missing ARM wheel or module is a blocker to report.

```bash
srun -A plgevalfm-gpu-gh200 -p plgrid-gpu-gh200 -N1 -n1 -c12 --mem=90G --gres=gpu:1 -t 00:45:00 --pty bash -l
cd "$PLG_GROUPS_STORAGE/plgguseby/plgkaem/inv-inductive"
bash slurm/setup.sh
source slurm/env.sh
.venv/bin/python -m relay.bootstrap "$INDEPENDENT_BOOTSTRAP_SHA256"
.venv/bin/python -m M12.readout
.venv/bin/python Instructions/markets12_checks.py
exit
```

Verify Git is clean after setup. Run disposable benchmarks via sbatch from the checkout. Use one job first. The exact model keys are olmo, llama, p1 through p9, gemma270 and gemma1b. Gemma1b is only required if included in B. Each fixture performs the complete joint evaluation twice, with a fresh solver directory, a reset check, and full sign checks. It does not read a production test bank. A fixture is a same-process replay. Also repeat a short fixture in another allocation to check fresh-process behavior. Record actual times and compare probes across repeats. A missing deterministic result requires diagnosis.

```bash
sbatch --time=00:30:00 slurm/job.sbatch bench olmo
sbatch --time=00:30:00 slurm/job.sbatch bench llama
sbatch --time=00:30:00 slurm/job.sbatch bench p6
```

Commission the remaining keys before their release. Stage only explicitly allowed models and use the exact B200 bytes, including converted seeds. No HF token is required. Validate cross-node exclusive flock on both the group filesystem and scratch with two separate nodes competing for one disposable lock. Confirm interrupt and reclaim after both process and child exit. Verify atomic hard-link creation and directory fsync. Validate an adapter restore, zstd decode, one representative peak, and task duration versus walltime. Inspect sacct output for an array before scaling. Benchmarks and verification allocations are charged separately from production reservations. Do not spend the Dynamics budget.
