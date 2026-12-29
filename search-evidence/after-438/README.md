# Scheduling search after #438

[Review request](https://github.com/inferphysics/lamport/pull/472#issuecomment-8174480649) · [Reproduction steps](REPRODUCE.md)

Compare [main at #438](https://github.com/inferphysics/lamport/commit/e6535a18967ae875fec657625ce18e4135c2bd97) (A) with [the same tree plus the scheduler](https://github.com/zhaoziting733-bot/lamport/commit/b6077289a7f6760858e0275f5574b08bb35efd0f) (B).

## Correctness

The two outputs agree byte for byte for every position, including repeats. The two input lists contain 11,516 distinct lines and 11,480 distinct sets of parameters after dropping the request ID. There are 11,231 HAL and 5,948 engine requests before deduplication.

| Frozen list | Requests | Plan | None | With ties |
| --- | ---: | ---: | ---: | ---: |
| original | 11,096 | 6,744 | 4,352 | 2,184 |
| expanded | 6,083 | 3,743 | 2,340 | 1,460 |

See [verification.json](verification.json) for the digests and [records](records) for the raw comparison. The candidate passed 163 Rust tests (4 ignored) and 2,356 Python tests (24 skipped), including 32 loopback tests run separately.

## Search time

Sum the three Criterion point estimates within each run. Report the median of these totals for each revision. The total row therefore need not equal the sum of the individual medians. A positive reduction means B took less time.

| Search | A median, ms | B median, ms | Reduction | B wins / 6 |
| --- | ---: | ---: | ---: | ---: |
| search/dense-405b-h100x64 | 3.69325 | 3.18120 | +13.86% | 6 |
| search/dense-405b-sn40l-64 | 19.24750 | 15.05950 | +21.76% | 6 |
| search/moe-1t-h100x1024 | 2.38200 | 1.50565 | +36.79% | 6 |
| total | 25.40270 | 19.76950 | +22.18% | 6 |

| Pair | Order | A total, ms | B total, ms | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 1 | AB | 25.40250 | 20.74550 | +18.33% |
| 2 | BA | 26.20430 | 19.75740 | +24.60% |
| 3 | AB | 25.44320 | 18.69370 | +26.53% |
| 4 | BA | 25.40290 | 19.78160 | +22.13% |
| 5 | AB | 24.95970 | 20.11160 | +19.42% |
| 6 | BA | 25.03160 | 19.67530 | +21.40% |

The reduction calculated separately by launch order was +20.83% for AB and +22.22% for BA. Each subset has three pairs. These are descriptive measurements on one host. [Timing logs and full precision results](timing/results) include every run.

OpenAI Codex assisted with implementation, measurement and reporting.
