"""Collect two disjoint serving grids and run the stock step calibration on CPU.

Run in a new workspace containing machines/, models/, and the controller's
Lamport checkout on PYTHONPATH. Only collect-fit and collect-check launch vLLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

from lamport import bench, serve

MODEL = "models/qwen3-0.6b-base"
MACHINE = "m5-pro-20-fp16"
PORT = 38157
URL = f"http://127.0.0.1:{PORT}"
EXTRA = ["--host", "127.0.0.1", "--kv-cache-memory-bytes", "1073741824"]
FIT = [
    (1, 64),
    (7, 448),
    (3, 768),
    (9, 64),
    (3, 448),
    (1, 768),
    (9, 448),
    (7, 64),
    (9, 768),
    (3, 64),
    (7, 768),
    (1, 448),
]
CHECK = [(2, 160), (6, 544), (8, 160), (2, 544), (6, 160), (8, 544)]
PROFILE = Path(f"calibrations/public/{MACHINE}.vllm.calib.yaml")
BASE = [
    "--tensor-parallel-size",
    "1",
    "--max-model-len",
    "1024",
    "--dtype",
    "float16",
    "--kv-cache-dtype",
    "float16",
]
PLAN = [*BASE[:2], "--max-num-seqs", "5", *BASE[2:]]


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def cells(group):
    if group == "fit":
        return enumerate(FIT)
    if group == "check":
        return enumerate(CHECK, len(FIT))
    raise ValueError(group)


def validate(result, index):
    c, prompt = (FIT + CHECK)[index]
    for key, target in dict(
        schema="bench-result-v1",
        model=MODEL,
        urls=[URL],
        concurrency=c,
        warmup=c,
        seed=681400 + index,
    ).items():
        if result[key] != target:
            raise ValueError(f"cell {index}: {key}")
    rows = [bench.Record(**row) for row in result["records"]]
    if len(rows) != 24:
        raise ValueError("missing requests")
    for r in rows:
        if (
            not r.ok
            or (r.prompt_tokens, r.output_tokens, r.generated) != (prompt, 32, 32)
            or not 0 <= r.start_s < r.first_s < r.end_s
            or not math.isfinite(r.end_s)
        ):
            raise ValueError(f"cell {index}: invalid record")
    summary = bench.summarise(rows)
    if result["summary"] != summary:
        raise ValueError("summary differs from raw records")
    return summary["tpot_s"]["mean"]


def default(path):
    p = serve.load(path)
    d = bench.baseline_launch(p)
    if (
        p["engine"] != "vllm"
        or p["replicas"] != 1
        or p["devices_per_replica"] != 1
        or p["env"]
        or p["args"] != PLAN
        or d["args"] != BASE
        or p["approximations"]
        or p["unrealised"]
        or not p["realisable"]
    ):
        raise ValueError("unexpected launch")
    return d


def collect(group):
    from primary import inspect_log, offline_inputs

    offline_inputs()
    if PROFILE.exists() != (group == "check"):
        raise ValueError("expected order: collect-fit, fit, collect-check")
    folder = Path("grid") / group
    d = default("dry.vllm.json")
    (cmd,) = serve.commands(d, MODEL, EXTRA, port=PORT, engine_bin="vllm", base_env={})
    folder.mkdir(parents=True)
    logfile = Path("grid") / f"private-{group}.log"
    with logfile.open("xb") as log:
        proc = bench._start(cmd, log)
        try:
            bench.wait_ready(URL, proc, 240)
            markers = [
                "MLX device set to: Device(gpu, 0)",
                "METAL_ATTN",
                "MLX-LM model loaded",
                "585 grouped blocks",
                "1.00 GiB",
            ]
            text = logfile.read_text(errors="replace")
            if not all(m in text for m in markers):
                raise RuntimeError("inspect engine and cache configuration")
            save(folder / "launch.json", dict(argv=cmd.argv, markers=markers))
            for i, (c, t) in cells(group):
                result = bench.measure(
                    [URL], MODEL, [bench.Request(t, 32)] * (c + 24), c, seed=681400 + i
                )
                save(folder / f"{i:02d}.json", bench.finite(result))
                validate(result, i)
                print(f"{group} cell {i} complete", flush=True)
        finally:
            bench._stop([proc])
    count = sum(c + 24 for _, (c, _) in cells(group))
    save(folder / "engine.json", inspect_log(logfile, "D", count))


def cli(*args):
    subprocess.run(
        [sys.executable, "-m", "lamport.cli", *map(str, args)],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def predict(path, c, context, calibrated):
    if path.exists() or path.with_suffix(".vllm.json").exists():
        raise FileExistsError(path)
    cli(
        "plan",
        "--model",
        f"{MODEL}/config.json",
        "--machine",
        f"machines/{MACHINE}.yaml",
        "--devices",
        1,
        "--concurrency",
        c,
        "--context",
        context,
        "--max-model-len",
        1024,
        "--weights",
        "fp16",
        "--kv",
        "fp16",
        "--compute",
        "fp16",
        "--engine",
        "vllm",
        *(["--calibration", "public"] if calibrated else []),
        "-o",
        path,
    )
    data = json.loads(path.read_text())
    if (data["provenance"]["calibration"] == "uncalibrated") == calibrated:
        raise ValueError("incorrect calibration provenance")
    pred = data["prediction"]
    if not pred["feasible"] or len(pred["stage_times_s"]) != 1:
        raise ValueError("expected one feasible stage")
    return pred


def calculate(group):
    folder = Path("grid") / group
    out = Path("grid") / (group + "-predictions")
    out.mkdir()
    steps = []
    for i, (c, t) in cells(group):
        obs = validate(json.loads((folder / f"{i:02d}.json").read_text()), i)
        baseline = predict(out / f"{i:02d}.json", c, t + 16, False)
        if group == "fit":
            steps.append(
                dict(batch=c, seconds=obs, predicted_device_seconds=baseline["stage_times_s"][0])
            )
        else:
            calibrated = predict(out / f"{i:02d}-cal.json", c, t + 16, True)
            steps.append(
                dict(
                    index=i,
                    c=c,
                    prompt=t,
                    observed_s=obs,
                    baseline_s=baseline["tpot_s"],
                    fitted_s=calibrated["tpot_s"],
                    raw_residual_s=baseline["tpot_s"] - obs,
                    fitted_residual_s=calibrated["tpot_s"] - obs,
                )
            )
    if group == "fit":
        if PROFILE.exists():
            raise FileExistsError(PROFILE)
        PROFILE.parent.mkdir(parents=True, exist_ok=True)
        measurement = Path("grid/steps.json")
        save(
            measurement,
            dict(
                machine=MACHINE,
                environment="macOS 27.3, vLLM Metal 0.35.0 MLX, effective TPOT",
                steps=steps,
            ),
        )
        cli("calibrate", "fit", measurement, "-o", PROFILE)
    else:
        report = {
            key: 100 * statistics.median(abs(r[key] / r["observed_s"]) for r in steps)
            for key in ["raw_residual_s", "fitted_residual_s"]
        }
        save(Path("grid/validation.json"), dict(cells=steps, median_abs_pct_error=report))


def freeze():
    if not Path("grid/validation.json").is_file():
        raise ValueError("missing validation")
    paths = [PROFILE, Path("plan.json"), Path("plan.vllm.json"), Path("default.vllm.json")]
    predict(paths[1], 5, 288, True)
    d = default(paths[2])
    if d["args"] != default("dry.vllm.json")["args"]:
        raise ValueError("baseline changed")
    save(paths[3], d)
    save(Path("freeze.json"), {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=["dry", "collect-fit", "fit", "collect-check", "check", "freeze"]
    )
    step = parser.parse_args().step
    if step == "dry":
        predict(Path("dry.json"), 5, 288, False)
    elif step.startswith("collect-"):
        collect(step.split("-")[1])
    elif step == "freeze":
        freeze()
    else:
        calculate(step)
