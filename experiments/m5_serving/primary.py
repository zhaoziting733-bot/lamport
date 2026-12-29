"""Run the precommitted MLX pairs once, from a fresh offline working directory.

Keep primary/private local. It contains unfiltered engine logs. All CLI output
JSON is copied verbatim to primary/raw before it is checked. On failure preserve
the entire run directory and investigate before doing anything else.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lamport import bench, serve
from replay import ARGS, MODEL, ORDERS, audit_pair, replay, require

ROOT = Path("primary")
FILES = {"P": "plan.vllm.json", "D": "default.vllm.json"}
MACHINE = Path("machines/m5-pro-20-fp16.yaml")
MACHINE_SHA = "891f82522398963e837fa281d23325bbd389c0203e13963e4a7f107605e32a35"
CALIBRATION = "calibrations/public/m5-pro-20-fp16.vllm.calib.yaml"
FROZEN = (CALIBRATION, "plan.json", *FILES.values())
ENV = {
    "VLLM_METAL_BACKEND": "mlx",
    "VLLM_MLX_DEVICE": "gpu",
    "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    "HF_HUB_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
}
MARKERS = (
    "Initializing a V1 LLM engine (v0.35.0)",
    "dtype=torch.float16, max_seq_len=1024",
    "tensor_parallel_size=1,",
    "MLX device set to: Device(gpu, 0)",
    "MLX-LM model loaded",
    "Setting kv cache block size to 16 for METAL_ATTN",
    "Keeping 28 KV cache regions (1.00 GiB) resident",
    "585 grouped blocks",
    "kv_cache_dtype=float16",
    "enable_prefix_caching=True",
    "enforce_eager=False",
    "Metal: chunked prefill enabled (paged attention), max_num_batched_tokens=2048",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def offline_inputs() -> None:
    """Check the host, machine description and model once, outside timed runs."""
    require(all(os.getenv(k) == v for k, v in ENV.items()), "offline MLX environment")
    require(shutil.which("vllm") is not None, "vllm missing")
    require(digest(MACHINE) == MACHINE_SHA, "unexpected machine description")
    receipt = Path(__file__).with_name("preflight") / "weights.json"
    expected = json.loads(receipt.read_text())["output_sha256"]
    for name, checksum in expected.items():
        with (Path(MODEL) / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == checksum, name)
    # A health endpoint from a previous launch must never satisfy wait_ready.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 38157))


def checked_hashes() -> dict[str, str]:
    expected = json.loads(Path("freeze.json").read_text())
    actual = {name: digest(Path(name)) for name in FROZEN}
    require(actual == expected, "frozen inputs differ")
    return actual


def launches() -> dict[str, str]:
    actual = checked_hashes()
    plan, default = (serve.load(FILES[key]) for key in ("P", "D"))
    require(plan["engine"] == "vllm" and plan["realisable"], "engine or plan")
    require(plan["replicas"] == plan["devices_per_replica"] == 1, "single GPU")
    require(not (plan["env"] or plan["unrealised"] or plan["approximations"]), "partial plan")
    require(plan["args"] == ARGS["P"] and default["args"] == ARGS["D"], "launch args")
    require(default == bench.baseline_launch(plan), "default launch")
    provenance = plan["provenance"]
    require(provenance["machine"] == "m5-pro-20-fp16", "machine")
    require(provenance["workload"] == {"concurrency": 5, "mean_context": 288}, "workload")
    require(provenance["calibration"] == actual[CALIBRATION], "calibration")
    require(provenance["machine_sha256"] == digest(MACHINE) == MACHINE_SHA, "machine hash")
    ir = json.loads(Path("plan.json").read_text())
    require(ir["provenance"] == provenance, "plan provenance")
    require(provenance["config_sha256"] == digest(Path(MODEL) / "config.json"), "config")
    return actual


def command(order: str, output: Path) -> list[str]:
    """The CLI launches the baseline slot first. For DP use its stock default."""
    require(order in ORDERS, "pair order")
    argv = [sys.executable, "-m", "lamport.cli", "bench", "ab", FILES[order[1]]]
    if order != "DP":
        argv.extend(["--baseline", FILES[order[0]]])
    return [
        *argv,
        "--model",
        MODEL,
        "--concurrency",
        "5",
        "--prompt-tokens",
        "256",
        "--output-tokens",
        "64",
        "--requests",
        "60",
        "--seed",
        "681351",
        "--engine-bin",
        "vllm",
        "--port",
        "38157",
        "--startup-timeout",
        "240",
        "-o",
        str(output),
        "--",
        "--host",
        "127.0.0.1",
        "--kv-cache-memory-bytes",
        "1073741824",
    ]


def inspect_log(path: Path, role: str, requests: int = 65) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    args = re.findall(r"non-default args: (\{.*\})", text)
    require(len(args) == 1, f"{path}: startup")
    expected = {
        "model_tag": MODEL,
        "model": MODEL,
        "host": "127.0.0.1",
        "port": 38157,
        "dtype": "float16",
        "kv_cache_dtype": "float16",
        "max_model_len": 1024,
        "kv_cache_memory_bytes": 1073741824,
    }
    if role == "P":
        expected["max_num_seqs"] = 5
    require(ast.literal_eval(args[0]) == expected, f"{path}: non-default args")
    for marker in MARKERS:
        require(marker in text, f"{path}: {marker}")
    count = text.count('"POST /v1/completions HTTP/1.1" 200 OK')
    require(count == requests and " ERROR " not in text, f"{path}: completions or errors")
    return {
        "role": role,
        "log_sha256": digest(path),
        "startup": expected,
        "markers": list(MARKERS),
        "http_200": count,
    }


def save(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    frozen = launches()
    offline_inputs()
    ROOT.mkdir(exist_ok=False)
    private, raw = ROOT / "private", ROOT / "raw"
    private.mkdir()
    raw.mkdir()
    save(
        ROOT / "inputs.json",
        {
            "started": now(),
            "sha256": frozen,
            "env": ENV,
            "controller": sys.version.split()[0],
            "engine": "vllm",
        },
    )
    seen: set[str] = set()
    for i, order in enumerate(ORDERS, 1):
        stem = f"{i:02}-{order}"
        require(launches() == frozen, f"{stem}: changed inputs")
        path = private / f"{stem}.json"
        argv = command(order, path)
        print(f"{now()} starting {stem}", flush=True)
        save(ROOT / f"{stem}.start.json", {"at": now(), "python_args": argv[1:]})
        with (private / f"{stem}.txt").open("xb") as f:
            subprocess.run(argv, check=True, stdout=f, stderr=subprocess.STDOUT)
        with (raw / path.name).open("xb") as copy:
            copy.write(path.read_bytes())
        doc = json.loads(path.read_bytes())
        _, ids = audit_pair(doc, order)
        require(seen.isdisjoint(ids), f"{stem}: duplicated arm")
        seen.update(ids)
        receipts = []
        for slot, role in zip(("baseline", "plan"), order, strict=True):
            require(doc[slot]["urls"] == ["http://127.0.0.1:38157"], f"{stem}: endpoint")
            receipts.append(inspect_log(private / f"{stem}.{slot}.0.log", role))
        require(launches() == frozen, f"{stem}: inputs changed during pair")
        save(ROOT / f"{stem}.end.json", {"at": now(), "raw_sha256": digest(path), "arms": receipts})
    save(ROOT / "audit.json", replay(raw, ROOT / "normalized"))
    print("Score only primary/raw/01-DP.json with experiments/hackathon/score.py bench.")


if __name__ == "__main__":
    main()
