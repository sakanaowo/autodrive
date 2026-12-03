import pytest

from tagdrive.prep.split import SplitConfig, cell_of, split_clips

CFG = SplitConfig(cell_km=2.0)


def test_cell_size():
    lat, lon = 21.0, 105.8
    assert cell_of(lat + 3000 / 111_320, lon, 2.0) != cell_of(lat, lon, 2.0)  # 3 km north
    assert cell_of(lat, lon + 0.03, 2.0) != cell_of(lat, lon, 2.0)  # ~3.1 km east
    assert cell_of(lat, lon, 100.0) == cell_of(lat + 0.05, lon + 0.05, 100.0)


def test_two_clips_6_8_km_apart_go_to_train_and_test():
    # the two VF clips: start points ~6.8 km apart in Hanoi
    starts = {"28/02": (21.00623329, 105.7362358), "03/03": (21.00287366, 105.80140805)}
    res = split_clips(starts, CFG)
    assert sorted(v["split"] for v in res["clips"].values()) == ["test", "train"]
    assert len(res["cells"]) == 2
    # cells too big for the distance: one cell, everything in train
    big = split_clips(starts, SplitConfig(cell_km=50.0))
    assert {v["split"] for v in big["clips"].values()} == {"train"}


def test_no_cell_in_two_splits_and_fractions():
    starts = {}
    for i in range(20):  # 20 cells (5.5 km apart), 3 clips each
        for k in range(3):
            starts[f"c{i}_{k}"] = (21.0 + i * 0.05, 105.8 + k * 1e-6)
    res = split_clips(starts, SplitConfig(cell_km=2.0, val_frac=0.1, test_frac=0.2, seed=3))
    by_cell = {}
    for c, v in res["clips"].items():
        by_cell.setdefault(v["cell"], set()).add(v["split"])
        assert res["cells"][v["cell"]] == v["split"]
    assert all(len(s) == 1 for s in by_cell.values())
    n = {s: sum(v["split"] == s for v in res["clips"].values()) for s in ("train", "val", "test")}
    assert n == {"train": 42, "val": 6, "test": 12}
    assert res == split_clips(starts, SplitConfig(cell_km=2.0, val_frac=0.1, test_frac=0.2, seed=3))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_train_never_empty(n):
    starts = {f"c{i}": (21.0 + i * 0.1, 105.8) for i in range(n)}
    res = split_clips(starts, SplitConfig(val_frac=0.5, test_frac=0.5))
    assert any(v["split"] == "train" for v in res["clips"].values())
