# Testing a five-sequence cap on the M5 Pro at five and ten clients

[Challenge 1 entry](https://github.com/inferphysics/lamport/issues/32#issuecomment-8174786138) · [Scored A/B](measured/ab.json) · [Plan](frozen/plan.json) · [Machine](measured/machines/m5-pro-20-fp16.yaml) · [Scorer output](measured/official-score.txt)

On one M5 Pro serving Qwen3-0.6B-Base, the plan reached **481.79 output tokens/s** against **441.39** for the default in the preselected pair. The score is **1.092×** with a 95% interval of **1.048–1.132**. The gain did not hold across launches. The geometric mean of all four plan/default ratios was **0.940×**. Even two consecutive default launches differed substantially.

At ten clients the same plan delivered only 46–62% of default throughput across eight comparisons. A deployment using this configuration should remeasure at the intended client load before reusing a plan made for five clients.

## What changed

The [protocol](https://github.com/zhaoziting733-bot/lamport/blob/7eba8d854d5ac9870b8fe2ad7fdca2696909c870/experiments/m5_serving/PROTOCOL.md) precedes calibration. The [frozen inputs](https://github.com/zhaoziting733-bot/lamport/blob/b873fcaf654f0961de6d8c36eba5e953042eaa3c/experiments/m5_serving/frozen/freeze.json) precede all scored measurements. [Lamport e6535a1](https://github.com/inferphysics/lamport/tree/e6535a18967ae875fec657625ce18e4135c2bd97) supplied the stock solver, calibrator, benchmark client and scorer.

- [P](frozen/plan.vllm.json) adds only `--max-num-seqs 5` to [D](frozen/default.vllm.json), the stock `baseline_launch(P)`. Both use one replica, TP=1, maximum sequence length 1024, FP16 weights and KV, a fixed 1 GiB KV allocation and loopback HTTP.
- The plan uses context 288 and concurrency five. The [calibration and validation table](FREEZE.md) gives all six held-out residuals. Median absolute percentage error for effective time per output token fell from 37.69% to 4.09%. That measures prediction quality on the grid. Throughput below comes from separate launches.
- The [M5 Pro profile](measured/machines/m5-pro-20-fp16.yaml) is the measured file from [#466](https://github.com/inferphysics/lamport/pull/466), reused byte for byte because `lamport detect` requires `nvidia-smi` here. The machine has 20 GPU cores and 48 GiB shared memory. The driver is Apple's system Metal stack on macOS 27.3 (26C62).
- The [engine receipts](measured/primary/01-DP.end.json) record vLLM 0.35.0. The Metal plugin was 0.35.0 with MLX 0.32.5 and a CPU sampler. The exporter lists 0.34.0 as its checked version. Serving used FP16 despite the planner's BF16 activation label. See [weight conversion](WEIGHTS.md) and [backend checks](BACKENDS.md) for the verification and the two reasons MPS was excluded.

## Five clients, five pairs

Each launch served five warm-ups and 60 counted requests of 256 prompt and 64 output tokens with seed 681351. Both throughput columns give output tokens/s in launch order. For PD, the [replay](replay.py) passes D then P to the stock comparison function to keep the ratio direction consistent. The raw files retain their original order. Only pair 01 counts for scoring. Its original file `01-DP.json` is stored unchanged as `measured/ab.json`.

| Pair | First | Second | Direction | Ratio | 95% window bootstrap |
| --- | ---: | ---: | --- | ---: | ---: |
| [01 DP](measured/ab.json) | 441.385 | 481.786 | P/D | 1.0915 | 1.048–1.132 |
| [02 PD](measured/primary/raw/02-PD.json) | 500.108 | 484.201 | P/D | 1.0329 | 0.988–1.078 |
| [03 DD](measured/primary/raw/03-DD.json) | 463.251 | 351.722 | D2/D1 | 0.7592 | 0.606–0.910 |
| [04 PD](measured/primary/raw/04-PD.json) | 314.445 | 453.800 | P/D | 0.6929 | 0.584–0.808 |
| [05 DP](measured/primary/raw/05-DP.json) | 460.797 | 459.946 | P/D | 0.9982 | 0.965–1.031 |

The [four P/D ratios](measured/primary/audit.json) split two above and two below one. Their geometric means were 1.044 for DP and 0.846 for PD. The DD control is excluded from both. Its second launch (351.72) and the immediately following P launch (314.45) were the two lowest observations. Both remain in the report. The intervals quantify variation inside each pair. They cannot account for the variation between fresh launches.

With five closed-loop clients, the cap equals the number of clients. These timings cannot show that it blocked admission. There is too little replication to attribute the launch differences to order, cache state or temperature.

## Ten clients, fixed token budgets

This diagnostic reuses the five-client plan unchanged. Each launch served ten 64-output warm-ups followed by 80 counted requests with seed 681352. Uniform U requests 64 tokens each. Variable V alternates 16 and 112. Both have the same prompt stream by index and identical totals of 20,480 input and 5,120 output tokens. The workload order applies to the two pairs in a block. The engine order applies within each pair. D and P columns give output tokens/s. The last column divides V's P/D by U's P/D.

| Block | Workloads | Engines | U D | U P | U P/D | V D | V P | V P/D | Interaction |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | UV | DP | 742.1 | 343.0 | 0.4622 | 666.3 | 414.6 | 0.6222 | 1.3462 |
| 2 | VU | PD | 730.1 | 424.7 | 0.5817 | 640.1 | 399.0 | 0.6233 | 1.0715 |
| 3 | VU | DP | 715.2 | 437.9 | 0.6122 | 655.6 | 399.2 | 0.6090 | 0.9947 |
| 4 | UV | PD | 743.6 | 443.6 | 0.5965 | 701.2 | 416.1 | 0.5935 | 0.9949 |

The [geometric mean interaction](measured/secondary-report.json) was **1.0931**. Block 1 had an unusually slow U P arm and the largest interaction. In blocks 3 and 4 the two ratios were almost equal. Short-request parity was tied to workload order. V also changes the timing of completions. This design cannot isolate an effect of length dispersion alone.

[Time to first token and completion by length](LATENCY.md) show a consistent latency cost. Across the four V pairs, short requests under D finished in 300.8–314.5 ms at p90. Under P they took 1,151.4–1,230.4 ms. That cost matters even when P/D looks similar for U and V. These are client observations without server queue traces.

## Review without serving the model

From the repository root with the [controller environment](RUN.md) active, the following checks both manifests and rebuilds the two reports from all 1,880 counted requests. The first command group uses the four remaining raw files and restores the original filename of the scored pair in a temporary directory. No engine starts.

```bash
set -eu
E="$PWD/experiments/m5_serving"
PY=$(command -v python)
audit=$(mktemp -d)
mkdir "$audit/raw"
cp "$E"/measured/primary/raw/*.json "$audit/raw/"
cp "$E/measured/ab.json" "$audit/raw/01-DP.json"
(cd "$E/measured" && shasum -a 256 -c SHA256SUMS)
(cd "$E/frozen" && shasum -a 256 -c SHA256SUMS &&
  "$PY" "$E/secondary.py" replay "$E/measured/secondary-raw" > "$audit/secondary.json")
"$PY" "$E/replay.py" "$audit/raw" > "$audit/primary.json"
cmp "$audit/primary.json" "$E/measured/primary/audit.json"
cmp "$audit/secondary.json" "$E/measured/secondary-report.json"
```

[RUN.md](RUN.md) covers the full hardware run, including calibration, environment and scorer invocation. The [primary receipts](measured/primary) include the CLI arguments, input hashes and selected startup markers. The [secondary records](measured/secondary-raw) have a separate engine receipt alongside each arm. Private logs and model weights are excluded.

OpenAI Codex assisted with experiment design, implementation, testing, analysis and writing.
