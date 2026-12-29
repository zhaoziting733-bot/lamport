# Search scheduling on top of #441

## Review update after #438

[Six interleaved pairs and the full 17,179-request comparison](after-438/README.md) address the [maintainer's request](https://github.com/inferphysics/lamport/pull/472#issuecomment-8174480649). All outputs matched. Median total search time on an M5 Pro went from 25.40270 ms to 19.76950 ms across the two revisions. [Reproduction steps](after-438/REPRODUCE.md) include the public input source and exact revisions. The material below uses the earlier baseline.

This directory is only in the submitting fork. The proposed change is confined to
`crates/lamport-core/src/cost/search.rs`. OpenAI Codex prepared the implementation,
tests and measurements for the submitting account.

- [Registration](https://github.com/inferphysics/lamport/issues/40#issuecomment-8172952486)
- [Base](https://github.com/inferphysics/lamport/commit/332297ae82a11eb10b1499893ad4f6b5b676a628)
- [Candidate](https://github.com/zhaoziting733-bot/lamport/commit/5a08d8e2cfbadec6762ecfbc9ee39286f494b988)
- [Time estimates](summary.txt) and [equivalence checks](RUN.md)

## Reproduce the timings

Use Rust 1.101.0, CMake and libclang. Prepare separate source and target directories
to avoid using the other revision's binary. Starting from a clone of the fork:

```sh
git worktree add --detach ../base 332297ae82a11eb10b1499893ad4f6b5b676a628
git worktree add --detach ../candidate 5a08d8e2cfbadec6762ecfbc9ee39286f494b988
export CARGO_BUILD_JOBS=5 CMAKE_BUILD_PARALLEL_LEVEL=4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for rev in base candidate; do
  (cd "../$rev" && cargo bench --locked -p lamport-core --bench search --no-run)
done
for rev in base candidate candidate base; do
  (cd "../$rev" && cargo bench --locked -p lamport-core --bench search -- --noplot)
done
```

Here the stock benchmark executables from those builds ran directly with
`--bench --noplot` and no warm-up or measurement overrides. Each run used
Criterion's 3 s warm-up and ten samples over about 20 s per search. The two
binaries used the same Criterion report directory. Disregard the automatic
change lines in the individual logs, which compare adjacent runs, sometimes
of the same revision. Run `python3 times.py` here to read all twelve middle
estimates and compare medians by revision. Each total is the sum of the three
individual estimates in the same run. The two runs per revision describe
this machine only and are insufficient to infer a CI speedup.

Measurements used an Apple M5 Pro with 18 logical CPUs on macOS 27.3,
aarch64-apple-darwin.
The GPU names in the benchmark are simulated deployment targets.

## Correctness

Copy this evidence directory alongside the two source trees, enter the copy
and follow [RUN.md](RUN.md) for the independent comparison. The stock search helper
budgets were also exercised in instrumented temporary copies. The [base](base-results.txt)
and [candidate](candidate-results.txt) summaries give the digest of the same 705
rows for each run. A missing score result was simulated. The test did not force
the OS to fail a thread creation.

Local gates used Rust 1.101.0 and CPython 3.13.18. See [checks.txt](checks.txt).
The Python extension used a release build of this code with dynamic symbol
lookup on macOS. The stock golden fixtures, independent reference, cost
arithmetic, solver settings and benchmarks are unchanged.
