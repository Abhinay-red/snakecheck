import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_splits  # noqa: E402
import make_species_dataset as m  # noqa: E402
from data_common import CATALOG_FIELDS, Paths, load_config, read_catalog, write_csv  # noqa: E402


def species_rows():
    with open(ROOT / "plans" / "india_species.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_sixty_classes_and_every_frozen_photo_maps():
    cfg = m.make_config(load_config(), species_rows())
    assert len(cfg["classes"]) == 60
    cmap = m.class_map(species_rows())
    for r in read_catalog(ROOT / "manifests" / "eval_frozen.csv"):
        assert m.relabel(r, cmap) in cfg["classes"]
    assert m.relabel({"class": "cobra", "taxon_name": "Naja naja"}, cmap) == "naja_naja"
    assert m.relabel({"class": "non_venomous", "taxon_name": "Coelognathus helena helena"}, cmap) == "coelognathus_helena"


def test_extend_frozen_is_append_only_and_leak_free(tmp_path):
    paths = Paths(root=tmp_path, config=Path("unused"), manifests=tmp_path, images=tmp_path / "images")
    rows = []

    def add(observer, batch, n, cls="a", pool="main"):
        for _ in range(n):
            i = len(rows)
            rows.append(dict.fromkeys(CATALOG_FIELDS, "") | {
                "image_id": f"inat:{i}", "pool": pool, "class": cls, "observer_id": observer,
                "observation_id": str(i), "phash": f"{(i * 0x9E3779B97F4A7C15) % 2**64:016x}", "batch": batch,
                "fetched_at": str(i)})

    add("valguy", "old", 1)
    add("trainguy", "old", 1)
    add("valguy", "new", 2)      # may join val only
    add("trainguy", "new", 2)    # must stay in train
    for k in range(100):
        add(f"o{k}", "new", 1)
    add("tg", "t2", 1, pool="external_test")
    write_csv(paths.catalog, rows, CATALOG_FIELDS)
    write_csv(paths.eval_frozen, [dict(rows[0], split="val", frozen_at="x")], build_splits.FROZEN_FIELDS)
    cfg = {"classes": {"a": {}}, "splits": {"val_fraction": 0.15, "test_fraction": 0.15, "seed": 1,
           "near_duplicate_hamming": 0, "extend_max_per_class": 10, "min_eval_per_class": 1}}

    out = build_splits.build(cfg, paths, extend_external=True, extend_frozen=["new"], quiet=True)
    by = {}
    for r in out:
        by.setdefault(r["split"], []).append(r)
    assert 8 <= len(by["val"]) <= 11 and 8 <= len(by["test"]) <= 11
    assert {r["split"] for r in out if r["observer_id"] == "valguy"} == {"val"}
    assert {r["split"] for r in out if r["observer_id"] == "trainguy"} == {"train"}
    assert [r["observer_id"] for r in by["test_external"]] == ["tg"]
    frozen = read_catalog(paths.eval_frozen)
    assert frozen[0]["image_id"] == "inat:0"

    again = build_splits.build(cfg, paths, quiet=True)   # a later rebuild keeps the same eval set
    assert {r["image_id"]: r["split"] for r in again} == {r["image_id"]: r["split"] for r in out}
