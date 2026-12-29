# Reproducing the post-#438 comparison for #472

The [review request](https://github.com/inferphysics/lamport/pull/472#issuecomment-8174480649)
asks how the scheduler changes search time once [#438](https://github.com/inferphysics/lamport/pull/438)
is in main. Both builds include #429 and #438. Their only source difference is
`crates/lamport-core/src/cost/search.rs`.

| Label | Commit | Git tree |
| --- | --- | --- |
| A · base | `e6535a18967ae875fec657625ce18e4135c2bd97` | `6719a91ae22e87677e2ce6724d288454e45c5a82` |
| B · candidate | `b6077289a7f6760858e0275f5574b08bb35efd0f` | `cea3abec6389370e38d5a71e25b72700c32f9f77` |

The measured checkout for B was a local rebase at
`8bbc536a13bc3d38d6d8a180393e0e11878dd93d`. The candidate above preserves
the reviewed branch history and has the identical tree. Use the public
candidate for reproduction. The earlier comparison in the parent directory
has a different baseline.

## Check the submitted data without compiling

Use Bash and Python 3.10 or later. Start in this directory in a checkout of
the evidence branch. Keep the same shell for all sections. The commands
write to a fresh directory so the submitted records remain intact.

```bash
set -euo pipefail
E="$PWD"
work=$(mktemp -d)
cd "$work"
seed=991c162824fbd76fbbbe544d7bd30a5c947feff6
git init -q archive
git -C archive fetch --depth=1 https://github.com/xieshubin2020/lamport.git "$seed"
git -C archive checkout -q --detach "$seed"
python3 "$E/compare.py" --archive archive --inputs inputs --results "$E/records" > checked.json
diff -u "$E/verification.json" checked.json
mkdir replay
cp "$E"/timing/results/*.log replay/
python3 "$E/measure.py" --analyze-only --out replay
diff -u "$E/timing/results/summary.json" replay/summary.json
```

[compare.py](compare.py) takes the twelve TSV shards for each suite from the
[public #438 archive](https://github.com/xieshubin2020/lamport/tree/991c162824fbd76fbbbe544d7bd30a5c947feff6/after-441/records).
It sorts by the integer ordinal in column 1 and exports columns 2–14 inclusive
with tabs and LF endings. It checks the contiguous ordinals and both SHA-256
digests before accepting any results.

| File in `inputs/` | Requests | SHA-256 |
| --- | ---: | --- |
| `paired-original.tsv` | 11,096 | `e98bbc46b5af05d9f51bc33dd379bb2eec9b6d3e9ada6a989748bc95246eee18` |
| `paired-expanded.tsv` | 6,083 | `2b7d97f42ad0eb1bb96a1a7398e8617f2fa96416a95ecefd219a11f571a173b3` |

Retain all 17,179 positions, including repeats. Compare A and B from the
same toolchain directly. The serialized output includes the planner version
and Rust debug representations, so historical digests from another pair
can legitimately differ.

## Build the pinned trees and regenerate the records

The reference environment used an Apple M5 Pro with 18 logical CPUs on
macOS 27.3, rustc 1.101.0 targeting aarch64-apple-darwin, CMake and
libclang. The GPU names are simulation targets. No inference server or
model weights are required.

```bash
A=e6535a18967ae875fec657625ce18e4135c2bd97
B=b6077289a7f6760858e0275f5574b08bb35efd0f
git clone --no-checkout https://github.com/zhaoziting733-bot/lamport.git source
git -C source worktree add --detach "$work/base" "$A"
git -C source worktree add --detach "$work/core" "$B"
test "$(git -C base rev-parse 'HEAD^{tree}')" = 6719a91ae22e87677e2ce6724d288454e45c5a82
test "$(git -C core rev-parse 'HEAD^{tree}')" = cea3abec6389370e38d5a71e25b72700c32f9f77
git -C source diff --stat "$A" "$B"
python3 - <<'PY'
from hashlib import sha256
from pathlib import Path
p = Path("archive/scripts/audit.rs")
if sha256(p.read_bytes()).hexdigest() != "f4e151b022cc8e018512e088a0be09e6fa1c68fbe611479eb0e65b78e0994f77":
    raise SystemExit("Unexpected #438 audit source")
PY

mkdir fresh
unset DUMP_RESULTS
for rev in base core
do
  (
    cd "$rev"
    export CARGO_TARGET_DIR="$work/target-$rev"
    cargo bench --locked -p lamport-core --bench search --no-run --message-format=json |
      python3 -c '
import json, shutil, sys
paths = [r["executable"] for r in map(json.loads, sys.stdin)
         if r["reason"] == "compiler-artifact" and r.get("executable")
         and r["target"]["name"] == "search" and "bench" in r["target"]["kind"]]
if len(paths) != 1:
    raise SystemExit("Expected one search benchmark executable")
shutil.copy(paths[0], sys.argv[1])
' "$work/$rev-bin"
    mkdir -p crates/lamport-core/examples
    cp ../archive/scripts/audit.rs crates/lamport-core/examples/pr438_compare.rs
    cargo build --locked --release -p lamport-core --example pr438_compare
    for suite in original expanded
    do
      "$CARGO_TARGET_DIR/release/examples/pr438_compare" \
        < "../inputs/paired-$suite.tsv" > "../fresh/$suite-$rev.tsv"
    done
  )
done
python3 "$E/compare.py" --archive archive --inputs inputs --results fresh
```

The [original audit example](https://github.com/xieshubin2020/lamport/blob/991c162824fbd76fbbbe544d7bd30a5c947feff6/scripts/audit.rs)
calls `search_within` once per line. Its digest covers the ordered Rust
result and, for each winner and tie, objective and MIP gap bits, plan IR
and both vLLM and SGLang launch results. Each TSV row also carries the
request ID, status, candidate, placed, pruned and tie counts. The checker
requires matching bytes, the expected number of rows, matching IDs in
order, valid field formats and a status of `plan` or `none`.

The original collection was interrupted during correctness checking. Both
expanded streams had finished. Both original streams had 8,626 complete
rows. The input hashes, row IDs, complete line endings and common output
prefixes were checked before resuming at original row 8,627 with the same
binaries. Each invocation reads independent requests from stdin and flushes
each result. The uninterrupted commands above regenerate every row from
scratch. No timings come from these checks.

## Run six interleaved pairs

After all correctness jobs finish, leave the machine idle for 30 seconds.
Keep the checkouts in place because the benchmarks read fixtures from them.

```bash
sleep 30
python3 "$E/measure.py" base-bin core-bin --out fresh-timing
```

[measure.py](measure.py) runs the stock executables sequentially with
`--bench --noplot` in the order **AB BA AB BA AB BA**. Each of the twelve
invocations measures all three searches with Criterion's ten samples and
20-second measurement setting per case. Its automatic change lines compare
adjacent invocations, which can belong to the same version.

Take the middle time estimate for each case, convert to milliseconds and
sum the three values within each invocation. Compare the six totals per
version using `100 × (median(A) − median(B)) / median(A)`. Positive means
lower time for B. The output also reports individual pairs, the median of
paired percentage changes, wins, ties and order-specific summaries. These
describe one host. The maintainers' rerun determines the contest score.

OpenAI Codex assisted with the implementation, tests and experiment write-up.
