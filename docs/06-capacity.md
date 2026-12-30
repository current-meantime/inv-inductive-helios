# Capacity and elapsed time

Planning snapshot 2026-12-30 around 22:38 UTC. The owner supplied a working four-GPU Dynamics run with four more pending. The [Helios hardware guide](https://docs.hpc.cyfronet.pl/supercomputers/helios) lists 330 four-GH200 nodes. Neither that count nor the approval for up to 24 Dynamics GPUs establishes spare grant capacity, queue latency or Markets 12 throughput. Use hpc-grants and hpc-fs again. Athena is a contingency requiring separate verified hours, x86 calibration and a disjoint allocation. Do not run these release files on both sites.

## Timing assumptions

The original registry planner assigns roughly 2,270 local worker-hours to A, 583 to post, 2,163 to rank and about 449 to the remaining original-server work. Two local workers share each eligible B200. Worker-hours are not billed GPU-hours. The inherited planner assumes 9 seconds per OLMo solve and 11 per Llama solve, with material variability on the shared server. A full joint episode has 12 solves. There are up to 41,472 extension joint episodes before local progress and 79,360 rank episodes before safety exclusions. The four active joint groups already had several hundred committed episodes at the snapshot.

The following idealized totals assume 13 effective local workers, a constant number of active additional GH200s, and uniform speedup versus a local worker. These are sensitivity scenarios, not measurements. They include the post barrier, concurrent local transfer plus remote rank, and the final local phase. They exclude commissioning, transfers, queueing, startup overhead, late phase imbalance, unexpected holds, failures and manual reviews.

| Active Markets 12 GPUs | 2× speed | 3× speed |
|---:|---:|---:|
| 24 | 112 h | 78 h |
| 48 | 60 h | 49 h |
| 64 | 51 h | 44 h |
| 96 | 44 h | 39 h |

Under these assumptions the remote work alone costs about 2,508 or 1,672 GPU-hours. Plan additional contingency after benchmarking. An eight-worker allocation is useful for commissioning. It cannot deliver the target in these scenarios. No production cap has been approved. A two-day finish needs high sustained concurrency and rapid handoffs. At 2×, around 76 active workers would just fit the planning arithmetic without overhead. At 3×, around 51 would. Real requirements will be higher if the queue, pilot or import is slow.

Run `../inv-inductive/.venv/bin/python -m relay.forecast --speed 2` before release. Supply --olmo, --llama and --pythia in seconds per complete episode when measured. The speed factor then covers the other work. Before import the local estimator cannot see remote completions. Use the Helios per-branch status instead for ongoing work.

## Storage

The A preview with parked joint suffixes listed 498.95 GB including pristine parents. Pre-staging current A and all existing B subjects plus all 13 parents totals 672.91 GB by unique path. This includes A. Bootstrap alone is about 13.2 GB. At sustained 1 Gbit/s 673 GB takes at least 90 minutes, at 100 Mbit/s about 15 hours. New fits are omitted until the original roster exists. Their final sizes depend on eligibility and exact codec ratios. The original M12/COMPRESSION.md budgets 434–1,121 GB growth for the full collection including work that stays local. Do not charge all of it to the remote volume. Measure the final allowlist at B release. Start by checking for roughly 2 TB of independently available scratch after Dynamics and other future writes. If unavailable, reassess before staging. Input and output bytes count against the same user's scratch even with separate directories. Shared group storage is not a scratch backup.

The prior storage audit protected paired observations and clean reset evidence, discouraged per-episode model copies and reported about 1 MB of routine worker logs in its historical sample. Those plain logs differ from new solver diagnostics. The original rank worker packed arrays then discarded the temporary solver JSON. Its comment cites excessive file count. No decision requiring deletion of the numerical fields was found.

Read-only rehearsal via `python -m relay.storage` on 16 complete local episodes from three OLMo jobs and one Llama job measured 95,957 bytes of solver and path JSON per episode, occupying 245,760 allocated bytes across 60 files. All four path logs per solve matched their solver record exactly apart from the raw references. Keeping each scalar once and preserving original digests inside compressed NPZ cost 13,054 bytes per episode on average. Across 120,832 possible episodes this projects to 1.58 GB, including 1.04 GB for rank. Separate uncompressed files would cost 11.59 GB logically or 29.70 GB at the observed block allocation. Projection assumes similar later episodes. Actual rank and Pythia rates are unknown.

The same sample projected about 12 GB for joint and 47.2 GB for rank classification arrays including these logs. The latter uses the original expanded rank field layout on real joint data. These figures exclude post, replay and other branches. No model or optimizer is saved for each episode. Per-step losses, gradient norms, motion, drift, reset, seeds, solver diagnostics and source digests survive. The importer writes one local episode and its checksum. Remote transport archives and local incoming copies remain until independent acceptance and later retention review. No historical deletion or migration is part of this repository.
