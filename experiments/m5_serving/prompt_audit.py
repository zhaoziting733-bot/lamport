"""Reconstruct each distinct prompt stream from the predeclared seeds.

This checks the generator including warm-ups. It cannot measure cache hits or
recover request arrival times. The same stream is intentionally reused across
arms, so count it once per seed.
"""

from __future__ import annotations

import hashlib
import json
import random

from grid import CHECK, FIT
from lamport import bench


def audit() -> dict:
    cases = [(681400 + i, c + 24, t) for i, (c, t) in enumerate(FIT + CHECK)]
    cases += [(681351, 65, 256), (681352, 90, 256)]
    streams = []
    blocks = set()
    for seed, count, size in cases:
        rng = random.Random(seed ^ 0x5EED)
        prompts = [[rng.randrange(*bench.TOKEN_IDS) for _ in range(size)] for _ in range(count)]
        blocks.update(tuple(p[:16]) for p in prompts)
        raw = json.dumps(prompts, separators=(",", ":")).encode()
        streams.append(
            {
                "seed": seed,
                "prompts": count,
                "length": size,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    total = sum(n for _, n, _ in cases)
    return {"prompts": total, "distinct_initial_blocks": len(blocks), "streams": streams}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
