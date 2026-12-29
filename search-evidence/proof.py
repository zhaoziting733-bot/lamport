"""Compare a disposable copy with its unmodified native run and optional reference.

    python3 proof.py ../base base-out
    python3 proof.py ../change change-out --against base-out/native.rows --score-miss

Use the same platform, Rust version and dependency cache for both runs.
The hooks below exist only in scratch copies. Do not benchmark those copies.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CPUS = 'std::env::var("PROOF_CPUS").map(|s| s.parse::<std::num::NonZeroUsize>().unwrap())'
MISS = """
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| eprintln!("PROOF_JOB"));
                if std::env::var_os("PROOF_MISS").is_some() { return None; }
"""
GATE = "static WINDOW: std::sync::Mutex<()> = std::sync::Mutex::new(());"
BUSY = """
            let _lock = std::env::var_os("PROOF_BUSY").map(|_| WINDOW.try_lock().unwrap());
"""
SCORE = """
                    if lane > 0 && std::env::var_os("PROOF_SCORE_MISS").is_some() {
                        eprintln!("PROOF_SKIPPED {lane} {}", batch.len());
                        return UniformEmaxCache::new();
                    }
"""
FILL = """
                    if !early.is_empty() && std::env::var_os("PROOF_SCORE_MISS").is_some() {
                        eprintln!("PROOF_REFILL");
                    }
                    self.candidate_bound(&p, state, space, &mut emax_cache)
"""


def instrument(path, score_miss):
    text = path.read_text()
    hooks = [
        (r"std::thread::available_parallelism\(\)", CPUS),
        (r"let bounds = cm\s*\.solve_bounds\(", MISS + r"\g<0>"),
        (re.escape(GATE), GATE + BUSY),
    ]
    if score_miss:
        caller = ".unwrap_or_else(|| self.candidate_bound(&p, state, space, &mut emax_cache))"
        hooks.extend(
            [
                (re.escape("let score = move || {"), r"\g<0>" + SCORE),
                (re.escape(caller), ".unwrap_or_else(|| {" + FILL + "})"),
            ]
        )
    for pattern, replacement in hooks:
        text, edits = re.subn(pattern, replacement, text)
        if edits != 1:
            raise RuntimeError(f"expected one match for {pattern}, found {edits}")
    path.write_text(text)


def build(tree, target):
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--target-dir",
            str(target),
            "-p",
            "lamport-core",
            "--bin",
            "plan-proof",
        ],
        cwd=tree,
        check=True,
    )
    return target / "release" / ("plan-proof.exe" if os.name == "nt" else "plan-proof")


def run(binary, out, name, reference, slots=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROOF_")}
    if slots is not None:
        env["PROOF_CPUS"] = str(slots + 1)
    if name in ("miss", "busy", "score-miss"):
        env["PROOF_" + name.replace("-", "_").upper()] = "1"
    proc = subprocess.run([binary], check=False, env=env, capture_output=True, timeout=600)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1000:])
    lines = proc.stderr.splitlines()
    active = b"PROOF_JOB" in lines
    if active != bool(slots and name != "busy"):
        raise RuntimeError(f"unexpected helper activity in {name}")
    if name == "score-miss":
        skipped = [line.split() for line in lines if line.startswith(b"PROOF_SKIPPED ")]
        counts = [sum(int(n) for _, lane, n in skipped if int(lane) == i) for i in (1, 2, 3)]
        if not all(counts) or sum(counts) != lines.count(b"PROOF_REFILL"):
            raise RuntimeError("missing score jobs or unexpected caller retries")
        print("skipped per lane", counts, "caller retries", sum(counts), flush=True)
    rows = proc.stdout
    (out / f"{name}.rows").write_bytes(rows)
    if not rows or (reference is not None and rows != reference):
        raise RuntimeError(f"compare {name}.rows against the reference")
    print(name, len(rows.splitlines()), hashlib.sha256(rows).hexdigest(), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--score-miss", action="store_true")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = Path(os.getenv("CARGO_TARGET_DIR", out / "target")).resolve()
    reference = args.against.read_bytes() if args.against else None
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tree = Path(tmp)
        for sub in ("crates", "engines", "models", "machines"):
            shutil.copytree(source / sub, tree / sub)
        for filename in ("Cargo.toml", "Cargo.lock"):
            shutil.copyfile(source / filename, tree / filename)
        src = tree / "crates/lamport-core/src"
        (src / "bin").mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("sweep.rs"), src / "bin/plan-proof.rs")
        native = run(build(tree, target), out, "native", reference)
        instrument(src / "cost/search.rs", args.score_miss)
        binary = build(tree, target)
        # The production cap remains intact: Engine gets at most 2, small HAL at most 3.
        for slots in range(4):
            run(binary, out, f"slots-{slots}", native, slots)
        for fault in ("miss", "busy"):
            run(binary, out, fault, native, 3)
        if args.score_miss:
            run(binary, out, "score-miss", native, 3)


if __name__ == "__main__":
    main()
