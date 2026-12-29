"""Prepare or verify the pinned Qwen3-0.6B-Base checkpoint offline, using NumPy."""

import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

REPO = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
WEIGHTS = "model.safetensors"
# Qwen's published snapshot. Cross-checked against metal_arrivals/checkpoint.json.
SHA256 = {
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "config.json": "504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59",
    "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    WEIGHTS: "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
TENSORS = 310
ELEMENTS = 596_049_920
CHUNK = 2**21


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def read_header(stream, dtype):
    """Read just the pinned single-file layout. Both formats use two bytes per element."""
    (size,) = struct.unpack("<Q", stream.read(8))
    if not 0 < size <= 1_000_000 or size % 8:
        raise ValueError("bad header size")
    header = json.loads(stream.read(size).decode("utf-8"))
    spans = []
    for name, field in header.items():
        if name == "__metadata__":
            continue
        start, stop = field["data_offsets"]
        if field["dtype"] != dtype or stop - start != 2 * math.prod(field["shape"]):
            raise ValueError(f"unexpected dtype or shape in {name}")
        spans.append((start, stop))
    end = 0
    for start, stop in sorted(spans):
        if start != end or stop <= start:
            raise ValueError("non-contiguous tensor data")
        end = stop
    if len(spans) != TENSORS or end != 2 * ELEMENTS:
        raise ValueError("wrong tensor or element count")
    return header


def source_blocks(stream):
    # A BF16 value occupies the high 16 bits of the corresponding IEEE binary32.
    remaining = ELEMENTS * 2
    while remaining:
        size = min(CHUNK, remaining)
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("short BF16 payload")
        words = np.frombuffer(data, dtype="<u2").astype(np.uint32)
        values = (words << 16).view(np.float32)
        # The largest in-range BF16 is 65280. The next one, 65536, overflows FP16.
        if not np.all(np.abs(values) <= np.finfo(np.float16).max):
            raise ValueError("nonfinite BF16 input or FP16 overflow")
        yield values
        remaining -= size
    if stream.read(1):
        raise ValueError("trailing BF16 data")


def fp16_header(stream):
    header = read_header(stream, "BF16")
    for name, field in header.items():
        if name != "__metadata__":
            field["dtype"] = "F16"
    return header


def convert(source, output):
    with source.open("rb") as src, output.open("xb") as dst:
        header = json.dumps(fp16_header(src), separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        dst.write(struct.pack("<Q", len(header)))
        dst.write(header)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for block in source_blocks(src):
                dst.write(block.astype("<f2").tobytes())


def reference_bits():
    """Use Python's IEEE binary16 encoder independently of the NumPy cast."""
    values = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    valid = np.abs(values) <= np.finfo(np.float16).max
    encoded = b"".join(struct.pack("<e", float(value)) for value in values[valid])
    table = np.zeros(values.size, dtype="<u2")
    table[valid] = np.frombuffer(encoded, dtype="<u2")
    return table


def compare(source, output):
    reference = reference_bits()
    rounded = underflow = 0
    largest = 0.0
    with source.open("rb") as src, output.open("rb") as dst:
        if fp16_header(src) != read_header(dst, "F16"):
            raise ValueError("tensor names, shapes, offsets or metadata changed")
        offset = 0
        for block in source_blocks(src):
            data = dst.read(2 * block.size)
            if len(data) != 2 * block.size:
                raise ValueError("short FP16 payload")
            stored = np.frombuffer(data, dtype="<u2")
            expected = reference[block.view(np.uint32) >> 16]
            if not np.array_equal(stored, expected):
                raise ValueError(f"incorrect FP16 encoding in block starting at {offset}")
            other = stored.view("<f2").astype(np.float32)
            delta = np.abs(block - other)
            rounded += int(np.count_nonzero(delta))
            underflow += int(np.count_nonzero((block != 0) & (other == 0)))
            largest = max(largest, float(delta.max()))
            offset += block.size
        if dst.read(1):
            raise ValueError("trailing FP16 data")
    return {
        "rounded_elements": rounded,
        "underflow_to_zero": underflow,
        "max_abs_error": largest,
    }


def config_bytes(source, fp16_config):
    raw = (source / "config.json").read_bytes()
    if not fp16_config:
        return raw
    config = json.loads(raw)
    config["torch_dtype"] = "float16"
    return (json.dumps(config, indent=2) + "\n").encode()


def verify(source, output, config):
    if {p.name for p in output.iterdir()} != SHA256.keys():
        raise ValueError("unexpected checkpoint file set")
    expected = {**SHA256, "config.json": hashlib.sha256(config).hexdigest()}
    for name, want in expected.items():
        if name != WEIGHTS and digest(output / name) != want:
            raise ValueError(f"changed output file: {name}")
    stats = compare(source / WEIGHTS, output / WEIGHTS)
    return {**expected, WEIGHTS: digest(output / WEIGHTS)}, stats


def prepare(source, output, *, build, fp16_config):
    if build and (output.exists() or output.is_symlink()):
        raise FileExistsError(output)
    for name, want in SHA256.items():
        if digest(source / name) != want:
            raise ValueError(f"source SHA-256 mismatch: {name}")
    config = config_bytes(source, fp16_config)
    if not build:
        return verify(source, output, config)
    # Publish only after the on-disk check succeeds.
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        for name in SHA256.keys() - {WEIGHTS, "config.json"}:
            shutil.copyfile(source / name, staged / name)
        (staged / "config.json").write_bytes(config)
        convert(source / WEIGHTS, staged / WEIGHTS)
        receipt = verify(source, staged, config)
        staged.rename(output)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fp16-config", action="store_true", help="set torch_dtype to float16")
    args = parser.parse_args()
    outputs, stats = prepare(
        args.source, args.output, build=args.action == "build", fp16_config=args.fp16_config
    )
    receipt = {
        "model": REPO,
        "revision": REVISION,
        "numpy": np.__version__,
        "config": "float16" if args.fp16_config else "original",
        "source_sha256": SHA256,
        "output_sha256": outputs,
        "tensors": TENSORS,
        "elements": ELEMENTS,
        "payload_bytes": ELEMENTS * 2,
        "checked": "stored FP16 bits equal Python struct binary16 conversion of BF16",
        "conversion": stats,
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
