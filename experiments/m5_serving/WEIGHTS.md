# Offline checkpoint preparation

Use the eight files named in `weights.SHA256` from the public
[Qwen3-0.6B-Base snapshot](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
Keep the original files together, including `LICENSE`. The scripts never
contact a model hub or load model code. Only NumPy is needed for conversion.
Run from this experiment directory with a new output path and about 1.3 GB
free. Save the receipts outside the model directory.

```sh
src="$work/Qwen3-0.6B-Base"
dst="$work/Qwen3-0.6B-Base-FP16"
python weights.py build "$src" "$dst" > "$work/build.json"
python weights.py verify "$src" "$dst" > "$work/verify.json"
cmp "$work/build.json" "$work/verify.json"
```

Both commands check the eight pinned source hashes. The default preserves the
seven auxiliary files byte for byte, including the tokenizer and the original
`config.json` declaration of `bfloat16`. Set FP16 explicitly in the plan and
server launch and check the effective model and KV dtypes before measurement.
If a runtime needs the on-disk declaration changed, add `--fp16-config` to
**both** commands and plan from that converted config. This changes only
`torch_dtype` to `float16`. Use one prepared directory for both arms.

The converter preserves the named tensor shapes, offsets and metadata.
It changes the storage dtype in the [safetensors header](https://github.com/huggingface/safetensors#format)
and streams the payload in 2 MiB chunks. Each BF16 value expands exactly
to FP32 before NumPy casts to FP16. Small magnitudes may round to an FP16
subnormal or signed zero. NaN, infinity and overflow fail conversion.

The verifier reopens both files, checks contiguous ranges and matching
headers, then checks all 596,049,920 elements across 310 tensors. For
each in-range BF16 encoding it obtains the expected FP16 bits independently
from Python's [binary16 codec](https://docs.python.org/3/library/struct.html#format-characters)
using round-to-nearest, ties-to-even. Every stored bit pattern must match,
including the sign of zero. A build publishes the staged directory only
after this check passes.

The receipt's `conversion` section reports rounding relative to the original
BF16 values. `rounded_elements` counts all numeric changes.
`underflow_to_zero` counts the subset of nonzero inputs that became zero.
`max_abs_error` is the largest absolute change after widening both formats
to FP32. These checks concern stored values. Engine execution is checked separately.

The [M1 Max protocol](../m1_max_ab/PROTOCOL.md) informed the choice to keep
the tokenizer and config unchanged. The eight hashes were cross-checked with
the [Metal arrivals manifest](../metal_arrivals/checkpoint.json). This streaming
implementation uses its own header serialization, so compare the two receipts
from this run, independently of other FP16 file hashes.

For a small synthetic round-trip test, run `python -m pytest -q test_weights.py`.
It checks known bit patterns at halfway cases and signed underflow and exercises
altered hashes, shapes, dtypes, payloads, tokenizer data, nonfinite values and overflow.

Here the files came from [Qwen on ModelScope](https://modelscope.cn/models/Qwen/Qwen3-0.6B-Base)
and matched all eight pinned hashes. This run retained the original config.
For a second check in the serving environment run
`python verify_torch.py "$src" "$dst"`. This compares every FP16 word
(including the sign bit) to an independent PyTorch CPU cast of the original.
