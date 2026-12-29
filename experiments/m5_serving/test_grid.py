"""Pure CPU checks of the experiment design and record verification."""

import runpy
from dataclasses import asdict
from pathlib import Path

import pytest
from lamport import bench

grid = runpy.run_path(str(Path(__file__).with_name("grid.py")))


def test_cells():
    fit, check = grid["FIT"], grid["CHECK"]
    assert len(fit) == len(set(fit)) == 12
    assert len(check) == len(set(check)) == 6
    assert set(fit) == {(c, t) for c in (1, 3, 7, 9) for t in (64, 448, 768)}
    assert set(check) == {(c, t) for c in (2, 6, 8) for t in (160, 544)}
    assert [i for name in ("fit", "check") for i, _ in grid["cells"](name)] == list(range(18))


def test_validate():
    rows = [bench.Record(160, 32, i, i + 0.05, i + 0.36, 32) for i in range(24)]
    d = dict(
        schema="bench-result-v1",
        model=grid["MODEL"],
        urls=[grid["URL"]],
        concurrency=2,
        warmup=2,
        seed=681412,
        records=[asdict(r) for r in rows],
        summary=bench.summarise(rows),
    )
    assert grid["validate"](d, 12) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        grid["validate"](d, 0)
    d["records"][0]["generated"] = 31
    with pytest.raises(ValueError):
        grid["validate"](d, 12)
    d["records"][0]["generated"] = 32
    d["summary"]["tpot_s"]["mean"] = 9
    with pytest.raises(ValueError):
        grid["validate"](d, 12)
