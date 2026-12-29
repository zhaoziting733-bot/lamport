"""Synthetic files only. The expected payload uses Python's independent binary16 codec."""

import hashlib
import json
import struct
import sys

import numpy as np
import pytest
import weights

VALUES = (0.0, -0.0, -1.25, 2**-24, 2**-14, 65280.0)


def pin(source, monkeypatch):
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    monkeypatch.setattr(weights, "SHA256", manifest)


@pytest.fixture
def pair(tmp_path, monkeypatch):
    source = tmp_path / "small"
    source.mkdir()
    for name in weights.SHA256:
        (source / name).write_text(f"fixture {name}\n", encoding="utf-8")
    (source / "config.json").write_bytes(b'{"model_type":"qwen3","torch_dtype":"bfloat16"}\n')
    header = {
        "__metadata__": {"format": "pt"},
        "second": {"dtype": "BF16", "shape": [2], "data_offsets": [8, 12]},
        "first": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
    }
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    payload = b"".join(struct.pack("<f", x)[2:] for x in VALUES)
    (source / weights.WEIGHTS).write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    monkeypatch.setattr(weights, "CHUNK", 6)  # split a tensor across two reads
    monkeypatch.setattr(weights, "TENSORS", 2)
    monkeypatch.setattr(weights, "ELEMENTS", len(VALUES))
    pin(source, monkeypatch)
    return source, tmp_path / "converted"


@pytest.mark.parametrize("change", [False, True])
def test_exact_conversion(pair, change):
    src, dst = pair
    first, stats = weights.prepare(src, dst, build=True, fp16_config=change)
    assert (first, stats) == weights.prepare(src, dst, build=False, fp16_config=change)
    assert stats == {"rounded_elements": 0, "underflow_to_zero": 0, "max_abs_error": 0.0}
    data = (dst / weights.WEIGHTS).read_bytes()
    (size,) = struct.unpack("<Q", data[:8])
    assert size % 8 == 0
    header = json.loads(data[8 : 8 + size])
    assert header["first"] == {"shape": [2, 2], "data_offsets": [0, 8], "dtype": "F16"}
    assert header["__metadata__"] == {"format": "pt"}
    assert data[size + 8 :] == struct.pack("<6e", *VALUES)
    config = json.loads((src / "config.json").read_bytes())
    if change:
        config["torch_dtype"] = "float16"
    assert json.loads((dst / "config.json").read_bytes()) == config
    for name, want in weights.SHA256.items():
        assert weights.digest(src / name) == want
        assert weights.digest(dst / name) == first[name]
        if name != weights.WEIGHTS and not (change and name == "config.json"):
            assert first[name] == want
    with pytest.raises(FileExistsError):
        weights.prepare(src, dst, build=True, fp16_config=change)


@pytest.mark.parametrize("name", list(weights.SHA256))
def test_input_digest(pair, name):
    src, dst = pair
    (src / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="source SHA-256"):
        weights.prepare(src, dst, build=True, fp16_config=False)
    assert not dst.exists()


def test_receipts(pair, monkeypatch, capsys):
    src, dst = pair
    records = []
    for action in ("build", "verify"):
        monkeypatch.setattr(
            sys, "argv", ["weights.py", action, str(src), str(dst), "--fp16-config"]
        )
        weights.main()
        records.append(capsys.readouterr().out)
    assert records[0] == records[1]
    report = json.loads(records[0])
    assert report["source_sha256"] == weights.SHA256
    assert report["elements"] == len(VALUES)
    assert report["output_sha256"][weights.WEIGHTS] == weights.digest(dst / weights.WEIGHTS)
    with pytest.raises(ValueError, match=r"config\.json"):
        weights.prepare(src, dst, build=False, fp16_config=False)


def test_nearest_even_and_signed_underflow(pair, monkeypatch):
    src, dst = pair
    half = 2**-25
    values = [half, -half, 3 * half, 5 * half, -(2**-20 + 2**-26), -0.0]
    path = src / weights.WEIGHTS
    data = b"".join(struct.pack("<f", x)[2:] for x in values)
    path.write_bytes(path.read_bytes()[: -len(data)] + data)
    pin(src, monkeypatch)
    _, stats = weights.prepare(src, dst, build=True, fp16_config=False)
    assert stats == {"rounded_elements": 5, "underflow_to_zero": 2, "max_abs_error": half}
    out = dst / weights.WEIGHTS
    stored = out.read_bytes()
    assert struct.unpack("<6H", stored[-12:]) == (0, 0x8000, 2, 2, 0x8010, 0x8000)
    out.write_bytes(stored[:-9] + b"\0" + stored[-8:])  # corrupt the negative underflow
    with pytest.raises(ValueError, match="incorrect FP16"):
        weights.prepare(src, dst, build=False, fp16_config=False)


def test_all_in_range_encodings():
    # 0x4780 is the first positive BF16 above the FP16 finite range (65536).
    codes = np.arange(65536, dtype=np.uint32)
    codes = codes[(codes & 0x7FFF) < 0x4780]
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        actual = (codes << 16).view(np.float32).astype("<f2").view("<u2")
    assert len(actual) == 36608
    np.testing.assert_array_equal(actual, weights.reference_bits()[codes])


@pytest.mark.parametrize("value", [65536.0, -65536.0, float("inf"), -float("inf"), float("nan")])
def test_invalid_source(pair, value, monkeypatch):
    src, dst = pair
    path = src / weights.WEIGHTS
    path.write_bytes(path.read_bytes()[:-2] + struct.pack("<f", value)[2:])
    pin(src, monkeypatch)
    with pytest.raises(ValueError, match="nonfinite BF16 input or FP16 overflow"):
        weights.prepare(src, dst, build=True, fp16_config=False)
    assert not dst.exists()


@pytest.mark.parametrize(
    "fault", ["shape", "dtype", "sign", "nan", "inf", "rounding", "short", "extra", "tokenizer"]
)
def test_disk_recheck(pair, fault):
    src, dst = pair
    weights.prepare(src, dst, build=True, fp16_config=False)
    path = dst / weights.WEIGHTS
    data = path.read_bytes()
    if fault == "tokenizer":
        (dst / "tokenizer.json").write_bytes(b"{}")
    else:
        altered = {
            "shape": data.replace(b"[2,2]", b"[1,4]"),
            "dtype": data.replace(b"F16", b"I16"),
            "sign": data[:-9] + b"\0" + data[-8:],  # -0 becomes +0
            "nan": data[:-2] + struct.pack("<e", float("nan")),
            "inf": data[:-2] + struct.pack("<e", float("inf")),
            "rounding": data[:-2] + struct.pack("<e", 65248.0),
            "short": data[:-2],
            "extra": data + b"\0",
        }
        path.write_bytes(altered[fault])
    with pytest.raises(ValueError):
        weights.prepare(src, dst, build=False, fp16_config=False)
