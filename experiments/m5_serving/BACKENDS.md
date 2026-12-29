# Backend eligibility on the M5 Pro

The [entry declaration](https://github.com/inferphysics/lamport/issues/32#issuecomment-8174786138)
reserves the official comparison for MLX. The optional MPS check required
the same requests, precision, KV budget and plan without CPU fallback.

## MLX smoke test

On macOS 27.3 with Python 3.12.16, the [vLLM 0.35.0 macOS core](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
and [Metal 0.35.0 plugin](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0)
served Qwen3-0.6B-Base in FP16 with MLX 0.32.5. The worker reported GPU 0,
MLX-LM model loading, native Metal paged attention and 585 cache blocks
in 1 GiB. All four requests after warm-up completed without errors or
short outputs. This readiness check contributes no score.

The [MLX worker](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/v1/worker.py#L135-L151)
also logs a PyTorch device of `mps` and pins its Torch sampler to CPU.
That device line does not establish a second serving run. The core's
[KV label](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py#L1202-L1224)
reflects the plugin's [CPU compatibility setting](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/platform.py#L103-L106).

## MPS eligibility check

Two checks ruled out the comparison before an MPS launch.

1. The installed wheel's `pytorch_backend/_mps_ops.torch-version` records
   `2.16.0.dev20261130`. The serving environment used Torch `2.14.0`.
   The [extension loader](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/pytorch_backend/mps_ops.py#L23-L42)
   requires an exact match, even for a [fixed KV allocation](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/pytorch_backend/worker.py#L122-L138).
2. [Lamport's request](https://github.com/inferphysics/lamport/blob/e6535a18967ae875fec657625ce18e4135c2bd97/python/lamport/bench.py#L179-L184)
   sets `min_tokens` to the requested output length. The
   [MPS validator](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/platform.py#L379-L409)
   rejects any positive value.

We kept the environment and request format fixed. No MPS timing was
collected, so the effect of the plan on MPS remains unknown.
