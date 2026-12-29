# Comparing search results across helper budgets

## Review update after #438

[Six interleaved pairs and the full 17,179-request comparison](after-438/README.md) address the [maintainer's request](https://github.com/inferphysics/lamport/pull/472#issuecomment-8174480649). All outputs matched. Median total search time on an M5 Pro went from 25.40270 ms to 19.76950 ms across the two revisions. [Reproduction steps](after-438/REPRODUCE.md) include the public input source and exact revisions. The material below uses the earlier baseline.

Run these commands with the two source trees on the same machine and a populated
Cargo cache. Keep the Rust version and build settings fixed. The base is
`332297ae82a11eb10b1499893ad4f6b5b676a628`, including [#441](https://github.com/inferphysics/lamport/pull/441).

```sh
export CARGO_BUILD_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_TARGET_DIR="$PWD/proof-target"
python3 proof.py ../base base-out
python3 proof.py ../candidate candidate-out --against base-out/native.rows --score-miss
```

The Python driver copies each tree's inputs into a temporary directory and adds
`sweep.rs` as a standalone executable. It builds with `cargo build --release
--offline --locked`. It first runs the native scheduler without any changes.
In a separate build it overrides the value seen by `available_parallelism` to
exercise 0, 1, 2 and 3 helper slots, leaving existing eligibility checks and
caps in place. Engine is capped at two helpers. Eligible HAL searches can
use three. The driver leaves OS CPU affinity unchanged.

Two additional runs use the largest budget. One makes every speculative
split job return `None` before the LP solve. The other holds the search
permit busy throughout each call. A marker checks that at least one
speculative job ran in each positive-budget and miss run, and that none
ran in the zero-budget or busy runs. These hooks are specific to the
compared revisions and are only for differential testing.

The candidate adds an eighth run (`--score-miss`) with three available helper
slots. Each scoring helper immediately returns an empty cache, leaving every
slot it was assigned empty. Lane zero remains active on the caller. This
recreates the missing results of failed thread starts while allowing actual
dispatch to be counted. The driver requires skipped work on all three helper
lanes and checks that their total matches the number of scores recomputed
by the caller. Placement lookahead is still enabled in this run. Time the
unmodified Criterion benchmarks separately.

The sweep covers 705 inputs (390 HAL, 315 Engine). There are 586 Rebalanced,
115 Even and 4 small Exact searches. They include 84 TTFT-limited and 42
unpruned controls. Larger multi-node shapes use the synthetic cluster level
from the stock search benchmark. The seven-request cases have unequal lengths.

Each row hashes the full derived Rust debug representation of the result
(including search counters, placement, per-layer step, objective, MIP gap,
ordered ties or errors) and both vLLM and SGLang launch records for the
winner and every tie. These are planner exports, with fixture provenance.
No serving engine runs. The driver compares every row with its reference at
byte precision. Compare the two trees in the same environment because the
Rust debug representation and numeric library results can vary between builds.

## Observed results

With rustc 1.101.0 on aarch64-apple-darwin, all seven base passes and all
eight candidate passes produced identical 705-row files. Each pass included
643 winning plans and 62 searches with no feasible placement. Across 285
searches with ties there were 931 ordered alternatives. The 1,574 plans
produced 3,148 launch records. No search returned an explicit error in this
sweep. The candidate's separate Rust test
`parallel_scores_keep_candidate_order_errors_and_cache` covers an invalid plan.

In the candidate's score-miss run, helper lanes one through three skipped
726, 651 and 609 scores respectively. The caller retried all 1,986.

| File | SHA-256 |
| --- | --- |
| Candidate `crates/lamport-core/src/cost/search.rs` | `6eb168ccc1e97a83902355e6d90d50d37ab8146df2f8c3e8b70983447a0c2dc2` |
| Each `.rows` file | `6c3a3059482b36c8cf140648c549f98b6d5b522ae7c9fbaee075d923d5872760` |
