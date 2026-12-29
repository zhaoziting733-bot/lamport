"""Cross-check every converted bit using PyTorch's CPU kernel in the engine env."""

import json
import sys
from pathlib import Path


def verify(source: Path, converted: Path) -> dict:
    import torch
    from safetensors.torch import load_file

    if torch.get_num_threads() > 1:
        torch.set_num_threads(1)
    raw = load_file(source / "model.safetensors", device="cpu")
    fp16 = load_file(converted / "model.safetensors", device="cpu")
    if raw.keys() != fp16.keys() or not raw:
        raise ValueError("empty or different tensor keys")
    count = 0
    for name, ref in raw.items():
        actual = fp16[name]
        if ref.dtype != torch.bfloat16 or actual.dtype != torch.float16:
            raise ValueError(f"{name}: unexpected dtype")
        if ref.shape != actual.shape:
            raise ValueError(f"{name}: different shapes")
        for source_chunk, target in zip(
            ref.flatten().split(1048576), actual.flatten().split(1048576), strict=True
        ):
            if not torch.isfinite(target).all().item():
                raise ValueError(f"{name}: non-finite tensor")
            if not torch.equal(source_chunk.half().view(torch.int16), target.view(torch.int16)):
                raise ValueError(f"{name}: binary16 mismatch")
            count += target.numel()
    return {
        "torch": torch.__version__,
        "tensors": len(raw),
        "elements": count,
        "all_finite": True,
        "cpu_cast_bitwise_equal": True,
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
