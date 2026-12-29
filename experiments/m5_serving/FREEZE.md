# Inputs frozen before the A/B measurements

The [protocol](PROTOCOL.md) fixes the twelve fit cells and six validation cells. These measurements come from two independent launches of D, with 432 counted requests and 92 warm-ups. Both runs used vLLM Metal 0.35.0 with MLX. The exported launch JSON identifies 0.34.0 as the version checked by the exporter. See the observed startup markers for [fit](frozen/grid/fit/engine.json) and [validation](frozen/grid/check/engine.json).

The stock [fit](frozen/calibrations/public/m5-pro-20-fp16.vllm.calib.yaml) gives an intercept of 2.87195 ms and a slope of 0.43126 ms per client. Both are positive. These describe effective time per output token for this grid. Concurrency is a proxy for active batch size.

## Validation on the second launch

Each row gives the mean time per output token after the first. Signed errors are prediction minus observation. The median absolute percentage error across these six cells was 37.69% before fitting and 4.09% after fitting. This compares predictions on the same observations. It does not establish a throughput improvement.

| Clients | Prompt tokens | Observed, ms | Before, ms | Fitted, ms | Error before, ms | Error fitted, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 160 | 9.00770 | 6.11197 | 9.33644 | -2.89573 | 0.32874 |
| 6 | 544 | 13.12671 | 7.66083 | 12.59036 | -5.46587 | -0.53634 |
| 8 | 160 | 11.02703 | 6.67870 | 12.46076 | -4.34834 | 1.43372 |
| 2 | 544 | 9.93434 | 6.50231 | 9.72679 | -3.43202 | -0.20755 |
| 6 | 160 | 10.13158 | 6.48979 | 11.41932 | -3.64180 | 1.28774 |
| 8 | 544 | 14.62198 | 8.24009 | 14.02215 | -6.38189 | -0.59983 |

[Full precision](frozen/grid/validation.json) · [Calibration inputs](frozen/grid/steps.json) · [Request records](frozen/grid)

## Reuse the frozen launches

The planned launch adds only `--max-num-seqs 5` to the vendor default arguments. [freeze.json](frozen/freeze.json) pins the calibration, plan and both launch files. The first DP pair in the protocol remains the only competition score.

From the experiment directory, run `(cd frozen && shasum -a 256 -c SHA256SUMS)`. For the CPU replay in [RUN.md](RUN.md), copy `frozen/grid/fit` and `frozen/grid/check` into an empty `grid/` under the work directory. Keep the rebuilt files separate and compare their hashes with the published ones. The local calibration belongs only to this experiment.

OpenAI Codex assisted with the collection, validation and report.
