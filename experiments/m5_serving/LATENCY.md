# Latency with ten closed-loop clients

[Report](README.md) · [Full precision](measured/secondary-report.json) · [Per-launch engine receipts](measured/secondary-raw)

All times are **milliseconds** from client submission. TTFT ends at the first token and completion ends at the last recorded response time. The first TTFT column covers all 80 counted requests per launch. Each half of the remaining columns covers 40 requests. The links follow launch order. D is the default, P the plan.

- For V, S denotes 16-token requests and L denotes 112-token requests. The short requests occupy even zero-based indices in blocks 1 and 4, odd indices in 2 and 3.
- For U, both groups request 64 tokens. S and L select the same list indices as in V in that block. Clients run asynchronously, so index matching does not imply identical queue positions.

| Run | Block | Arm | All TTFT p90 | S TTFT p90 | S finish p50 | S finish p90 | L TTFT p90 | L finish p50 | L finish p90 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [01](measured/secondary-raw/01-block1-U-D.json) | 1 | U D | 146.8 | 146.5 | 851.6 | 924.4 | 147.4 | 852.1 | 925.3 |
| [02](measured/secondary-raw/02-block1-U-P.json) | 1 | U P | 1425.3 | 1425.3 | 1530.9 | 2395.2 | 1425.4 | 1532.0 | 2395.1 |
| [03](measured/secondary-raw/03-block1-V-D.json) | 1 | V D | 134.5 | 118.3 | 252.4 | 305.9 | 135.1 | 1533.4 | 1564.4 |
| [04](measured/secondary-raw/04-block1-V-P.json) | 1 | V P | 1036.0 | 1040.7 | 885.8 | 1195.1 | 1028.5 | 1907.8 | 2181.9 |
| [05](measured/secondary-raw/05-block2-V-P.json) | 2 | V P | 1083.6 | 1073.1 | 934.3 | 1230.4 | 1087.1 | 1931.5 | 2287.2 |
| [06](measured/secondary-raw/06-block2-V-D.json) | 2 | V D | 140.3 | 140.7 | 260.5 | 306.6 | 120.6 | 1593.7 | 1648.5 |
| [07](measured/secondary-raw/07-block2-U-P.json) | 2 | U P | 828.2 | 828.2 | 1396.4 | 1526.7 | 828.2 | 1396.8 | 1523.8 |
| [08](measured/secondary-raw/08-block2-U-D.json) | 2 | U D | 150.5 | 150.8 | 874.7 | 901.5 | 150.3 | 874.9 | 901.5 |
| [09](measured/secondary-raw/09-block3-V-D.json) | 3 | V D | 134.6 | 135.2 | 259.0 | 314.5 | 117.2 | 1583.9 | 1655.2 |
| [10](measured/secondary-raw/10-block3-V-P.json) | 3 | V P | 1010.1 | 989.1 | 921.0 | 1151.4 | 1010.1 | 1992.1 | 2233.3 |
| [11](measured/secondary-raw/11-block3-U-D.json) | 3 | U D | 154.3 | 155.0 | 891.3 | 936.1 | 154.3 | 891.0 | 936.4 |
| [12](measured/secondary-raw/12-block3-U-P.json) | 3 | U P | 792.3 | 792.3 | 1381.4 | 1418.3 | 792.6 | 1380.2 | 1423.4 |
| [13](measured/secondary-raw/13-block4-U-P.json) | 4 | U P | 787.5 | 788.2 | 1366.1 | 1411.0 | 778.1 | 1350.9 | 1411.2 |
| [14](measured/secondary-raw/14-block4-U-D.json) | 4 | U D | 147.5 | 147.5 | 856.4 | 896.2 | 147.6 | 855.9 | 896.1 |
| [15](measured/secondary-raw/15-block4-V-P.json) | 4 | V P | 978.1 | 1013.4 | 897.0 | 1161.8 | 921.1 | 1855.5 | 2124.5 |
| [16](measured/secondary-raw/16-block4-V-D.json) | 4 | V D | 132.7 | 117.9 | 241.3 | 300.8 | 133.4 | 1466.9 | 1523.4 |
