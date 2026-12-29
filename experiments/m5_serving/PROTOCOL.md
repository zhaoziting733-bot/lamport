# Does a sequence cap help when decode lengths vary?

[Challenge 1 declaration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8174786138).
This is the design before calibration or A/B data collection. The only prior
service test used the vendor launch, C=2 and six 24+8 requests to check
readiness. MLX passed. The conditional MPS comparison failed two eligibility
checks ([details](BACKENDS.md)). No other backend will be scored. The
fixed-budget variability test below is a separate secondary question chosen
after this compatibility check and before performance measurements.
OpenAI Codex assisted with experiment design, implementation and reporting.

## Fixed setup

- Use [Lamport e6535a1](https://github.com/inferphysics/lamport/tree/e6535a18967ae875fec657625ce18e4135c2bd97)
  with its stock solver, calibrator, benchmark and scoring code. Use the
  [machine measured in #466](https://github.com/zhaoziting733-bot/lamport/blob/e24028ef3e0100f3f028e6aecae16c13aa8f86aa/machines/m5-pro-20-fp16.yaml)
  verbatim. The default detector requires nvidia-smi here. A single Apple
  M5 Pro with 20 GPU cores and 48 GiB shared memory is one resident device.
- Use [Qwen3-0.6B-Base](WEIGHTS.md), local directory
  `models/qwen3-0.6b-base`, converted once. Serve with vLLM and vLLM Metal
  0.35.0 on MLX in FP16. TP=1, one replica, maximum sequence length 1024,
  FP16 KV, fixed 1 GiB KV budget, loopback only. No manual batching flags.
  Retain the planner's activation label (BF16, same storage width) and
  distinguish it from actual FP16 serving. D = stock baseline_launch(P).
  Require P and D to differ only by P setting `--max-num-seqs 5`.
- No concurrent local benchmarks. Retain raw results, launch order and seeds.
  Never replace a slow result. Halt on an invalid arm, record the interruption,
  retain incomplete blocks and report any protocol amendment separately.

## Calibration before A/B

Run a single D server independently, followed by a fresh D server for
validation. Use 32 output tokens, C warm-ups and 24 counted requests per
cell. In the order below, seeds are 681400 + zero-based cell number,
continuing into validation.

| Purpose | (clients, prompt tokens) |
| --- | --- |
| Fit | (1,64), (7,448), (3,768), (9,64), (3,448), (1,768), (9,448), (7,64), (9,768), (3,64), (7,768), (1,448) |
| Check | (2,160), (6,544), (8,160), (2,544), (6,160), (8,544) |

Use the stock `calibrate fit` step model, which also works for LPDDR. The
target is the **effective** time per generated token after the first,
including client, scheduling and overlapping prefills. Use the mean TPOT of
each cell as a step proxy, C as the batch proxy and the single uncalibrated
device stage time at mean context prompt+16 as the predictor. Fit the
residual as intercept + slope × C, with one vote per cell. Stock apply clamps negative
coefficients to zero. Report the original fit as well. These coefficients
are workload-specific. They cannot identify physical host overhead or actual
batch occupancy. Keep the fit fixed regardless of validation error. Report
each validation residual and median absolute percentage error before and
after fitting. Do not fit any calibration on the A/B runs.

Write the resulting local public calibration under
`calibrations/public/m5-pro-20-fp16.vllm.calib.yaml`. Generate P with
`lamport plan --engine vllm --calibration public`, C=5 and context
288 (256 prompt plus half of 64 output tokens). Freeze P and D before
measuring. Only the experiment directory uses this calibration.

## Primary workload

Run five stock `lamport bench ab` pairs with fresh engines in chronological
order **DP, PD, DD, PD, DP**. One pair is two separate launches. Use seed
681351 throughout, 5 closed-loop clients, 256 input and 64 output tokens,
5 warm-ups and 60 counted requests in each arm. The first DP is the
**only** score, even for a loss. Use the official throughput ratio and
95% window bootstrap interval. This interval captures within-run variation.

Keep every raw JSON in launch order. For PD, compare the D records against
the P records again using stock compare with seed 0. Report individual P/D,
their geometric means by order and overall, as well as DD's second/first
ratio separately. Use DD to illustrate drift. It has no vote in P/D.

## Secondary workload with fixed token budgets

Keep both launches frozen and increase clients to 10. Compare uniform U
(64 output tokens each) to dispersed V (16 and 112, alternating). Use 10
warm-ups of 64 in each case, then 80 scored requests per arm, all with
256-token prompts. Send requests using bench.run_arm, seed 681352. Thus
each arm has the same prompt ID streams by index, 20,480 counted input
tokens and 5,120 counted output tokens. The closed-loop clients may reach
the queue in different orders. V changes both output dispersion and the
temporal pattern of completions.

| Block | First pair | Second pair |
| --- | --- | --- |
| 1 | U DP | V DP (short first) |
| 2 | V PD (long first) | U PD |
| 3 | V DP (long first) | U DP |
| 4 | U PD | V PD (short first) |

For each block report (P/D throughput under V) / (P/D throughput under U)
and the geometric mean across blocks. Also report TTFT p90 and latency
from submission to completion by requested length. Use U's corresponding
index parity as the reference group. Include all cells. Treat this as a
descriptive interaction on one machine, separate from the competition score.
