"""No subprocess, GPU or network required."""

import json
from pathlib import Path

import primary
import pytest
from replay import MODEL


@pytest.mark.parametrize(
    ("order", "launch", "baseline"),
    [("DP", "plan", None), ("PD", "default", "plan"), ("DD", "default", "default")],
)
def test_command(order: str, launch: str, baseline: str | None) -> None:
    args = primary.command(order, Path("pair.json"))
    assert args[1:6] == ["-m", "lamport.cli", "bench", "ab", launch + ".vllm.json"]
    if baseline:
        assert args[args.index("--baseline") + 1] == baseline + ".vllm.json"
    else:
        assert "--baseline" not in args
    assert args[-5:] == ["--", "--host", "127.0.0.1", "--kv-cache-memory-bytes", "1073741824"]
    assert args[args.index("--requests") + 1] == "60"
    assert args[args.index("--seed") + 1] == "681351"


@pytest.mark.parametrize("role", ["P", "D"])
def test_log(tmp_path: Path, role: str) -> None:
    args = {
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
        args["max_num_seqs"] = 5
    text = "\n".join([f"non-default args: {args}", *primary.MARKERS])
    line = '\n"POST /v1/completions HTTP/1.1" 200 OK'
    log = tmp_path / "fake.log"
    log.write_text(text + 65 * line)
    assert primary.inspect_log(log, role)["http_200"] == 65
    with pytest.raises(ValueError, match="non-default args"):
        primary.inspect_log(log, "P" if role == "D" else "D")
    log.write_text(text + 64 * line)
    with pytest.raises(ValueError, match="completions"):
        primary.inspect_log(log, role)
    log.write_text(text.replace("Device(gpu", "Device(cpu") + 65 * line)
    with pytest.raises(ValueError, match="MLX device"):
        primary.inspect_log(log, role)


def test_existing_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(primary, "offline_inputs", lambda: None)
    monkeypatch.setattr(primary, "launches", lambda: {})
    monkeypatch.setattr(primary, "ROOT", tmp_path)
    with pytest.raises(FileExistsError):
        primary.main()


@pytest.mark.parametrize("changed", [*primary.FROZEN, "unlisted"])
def test_drift_before_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str) -> None:
    monkeypatch.chdir(tmp_path)
    hashes = {}
    for name in primary.FROZEN:
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
        hashes[name] = primary.digest(path)
    manifest = Path("freeze.json")
    manifest.write_text(json.dumps(hashes))
    assert primary.checked_hashes() == hashes
    if changed == "unlisted":
        manifest.write_text(json.dumps({**hashes, changed: "extra"}))
    else:
        Path(changed).write_bytes(b"{ }")
    with pytest.raises(ValueError, match="frozen inputs differ"):
        primary.main()
    assert not primary.ROOT.exists()
