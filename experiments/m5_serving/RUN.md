# Reproduce the M5 Pro comparison

The [experiment protocol](https://github.com/zhaoziting733-bot/lamport/blob/7eba8d854d5ac9870b8fe2ad7fdca2696909c870/experiments/m5_serving/PROTOCOL.md)
precedes the fit and all A/B data collection. Use the controller built from
[the pinned checkout](https://github.com/inferphysics/lamport/tree/e6535a18967ae875fec657625ce18e4135c2bd97).
No simulator, optimizer, CLI, client or scorer patch is needed.

## Prepare a fresh workspace

Use absolute paths for the following shell variables.

- `ROOT` is the Lamport source checkout containing these experiment scripts.
- `PY` points to its controller Python with Lamport and the release extension
  installed. The local controller used Python 3.13.18.
- `SERVE` is a separate arm64 CPython 3.12.16 environment with the versions in
  [the Metal arrivals environment](../metal_arrivals/metal.txt). That experiment
  also provided a reference manifest for the original checkpoint.
- `RAW` is the verified source directory in [WEIGHTS.md](WEIGHTS.md).
- `WORK` names an empty directory outside the checkout. `SHORT` names a short
  private directory for the local engine's Unix sockets. Neither path should
  contain data from a previous experiment.

Place the [machine from #466](https://github.com/zhaoziting733-bot/lamport/blob/e24028ef3e0100f3f028e6aecae16c13aa8f86aa/machines/m5-pro-20-fp16.yaml)
in `$WORK/machines/m5-pro-20-fp16.yaml`. Its SHA-256 must match
`MACHINE_SHA` in primary.py. Prepare the isolated environment before launching
any servers. Run these commands from a clean shell without inherited API keys.

```bash
set -eu
E="$ROOT/experiments/m5_serving"
cd "$WORK"
mkdir -p models "$SHORT" "$WORK/local-home"
export HOME="$WORK/local-home" TMPDIR="$SHORT" VLLM_RPC_BASE_PATH="$SHORT"
export PATH="$SERVE/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1
export VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu PYTORCH_ENABLE_MPS_FALLBACK=0
export VLLM_HOST_IP=127.0.0.1 VLLM_LOOPBACK_IP=127.0.0.1 VLLM_LOGGING_LEVEL=INFO
export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 NO_PROXY=127.0.0.1,localhost,::1

MODEL=models/qwen3-0.6b-base
python "$E/weights.py" build "$RAW" "$MODEL" > converted.json
python "$E/weights.py" verify "$RAW" "$MODEL" > verified.json
cmp converted.json verified.json
python "$E/verify_torch.py" "$RAW" "$MODEL" > torch-check.json
"$PY" "$E/prompt_audit.py" > prompt-streams.json
```

Use the original config for this comparison. Keep port 38157 free. The engine
is launched on loopback. Retain all private logs locally. The log checks are
specific to these engine builds. If an engine reports a different setting,
inspect that run before proceeding.

## Calibration and freeze

```bash
for step in dry collect-fit fit collect-check check freeze; do
  "$PY" "$E/grid.py" "$step"
done
```

For CPU reproduction from the original raw cells, copy only the original
`grid/fit/` and `grid/check/` directories, machine and model config to a
fresh workspace and run the steps `dry fit check freeze` in that order.
The predictions for each grid cell use the corresponding mean context.
Inspect `grid/steps.json`, `grid/validation.json` and the calibration.
Record `freeze.json` with the four inputs it covers before measuring. Check it
against the published manifest when verifying a run. A new device capture
will naturally have different timing data.

## Primary and secondary measurements

```bash
"$PY" "$E/primary.py"
"$PY" "$ROOT/experiments/hackathon/score.py" bench primary/raw/01-DP.json
"$PY" "$E/secondary.py" run secondary-raw > secondary-report.json
```

Each raw primary JSON preserves CLI order. A PD pair has the planned engine
in the first slot. Only the first DP file is the official score. In the
secondary diagnostic the data directory holds per-arm files and filtered
engine receipts. Keep the adjacent logs, grid/private-*.log and
primary/private/ out of public material.

To check the two reports on CPU without starting any engine, use the
original files from a completed run and its two launch JSON files.

```bash
"$PY" "$E/replay.py" primary/raw > primary-replayed.json
"$PY" "$E/secondary.py" replay secondary-raw > secondary-replayed.json
```

The prompt audit reconstructs the generator from the fixed seeds. Its digest
covers token IDs in request list order including the warm-up positions. The
client records counted observations only. Neither the digests nor the raw
responses can establish the server's cache hit rate.
