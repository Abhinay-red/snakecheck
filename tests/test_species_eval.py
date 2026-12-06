"""Tests for the species-level evaluation helpers (numpy only, no torch)."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import species_eval as se  # noqa: E402

VENOM = ROOT / "plans" / "venom_risk.csv"
PRESENCE = ROOT / "plans" / "presence_by_state.csv"

CLASSES = ["naja_naja", "hypnale_hypnale", "ptyas_mucosa", "boiga_trigonata",
           "other_harmless_snake", "other_dangerous_snake", "not_a_snake"]


@pytest.fixture
def info():
    return se.build_class_info(CLASSES, VENOM)


def test_class_info_from_species_names(info):
    r = {i["name"]: i["risk"] for i in info}
    assert r == {"naja_naja": "dangerous", "hypnale_hypnale": "dangerous", "ptyas_mucosa": "harmless",
                 "boiga_trigonata": "mild", "other_harmless_snake": "harmless",
                 "other_dangerous_snake": "dangerous", "not_a_snake": "not_a_snake"}
    assert [i["name"] for i in info if i["big_four"]] == ["naja_naja"]
    assert info[0]["species"] == "Naja naja"


def test_legacy_six_classes_resolve():
    names = ["non_venomous", "cobra", "russells_viper", "common_krait", "sawscaled_viper", "not_a_snake"]
    info = se.build_class_info(names, VENOM)
    assert [i["risk"] for i in info] == ["harmless"] + ["dangerous"] * 4 + ["not_a_snake"]
    assert sum(i["big_four"] for i in info) == 4


def test_taxon_id_and_spaced_folder_names():
    info = se.build_class_info(["53492", "Daboia russelii"], VENOM)
    assert [i["species"] for i in info] == ["Naja naja", "Daboia russelii"]
    assert all(i["risk"] == "dangerous" and i["big_four"] for i in info)


def test_class_table_wins_and_unknown_stops(tmp_path):
    t = tmp_path / "classes.csv"
    with open(t, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "species", "risk"])
        w.writerow(["mystery_snake", "Mystery snake", "dangerous"])
    assert se.build_class_info(["mystery_snake"], VENOM, t)[0]["risk"] == "dangerous"
    with pytest.raises(SystemExit):
        se.build_class_info(["mystery_snake"], VENOM)
    assert se.build_class_info(["mystery_snake"], VENOM, unknown_risk="dangerous")[0]["risk"] == "dangerous"


def test_telangana_prior_never_drops_dangerous(info):
    w, rep = se.location_weights(info, PRESENCE, "Telangana")
    wd = dict(zip(CLASSES, w))
    assert wd["naja_naja"] == 1.0                 # recorded in Telangana
    assert wd["hypnale_hypnale"] == 0.5           # dangerous, no Telangana record: kept, lightly down-weighted
    assert wd["other_dangerous_snake"] == 1.0     # pooled classes are never masked
    assert wd["not_a_snake"] == 1.0
    assert min(w) > 0


def test_species_prior_keeps_group_totals(info):
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(len(CLASSES)), 50)
    w = np.array([1, 0.5, 0.05, 1, 1, 1, 1])
    q = se.apply_prior(p, w, info, "species")
    for k in ("dangerous", "harmless_snake", "not_a_snake"):
        assert np.allclose(se.group_probs(p, info)[k], se.group_probs(q, info)[k])
    assert np.allclose(q.sum(1), 1)
    f = se.apply_prior(p, w, info, "full")
    assert np.allclose(f.sum(1), 1)


def test_dangerous_sum_and_cant_tell(info):
    # No single dangerous class wins, but together they pass t.
    p = np.array([[0.25, 0.20, 0.40, 0.05, 0.05, 0.0, 0.05]])
    assert se.decide(p, info, t=0.4, c=0.0)[0] == se.CALL_DANGEROUS
    # Below t: harmless group is 0.5, so it is answered at c=0.5 and "can't tell" at c=0.6.
    assert se.decide(p, info, t=0.5, c=0.5)[0] == se.CALL_HARMLESS
    assert se.decide(p, info, t=0.5, c=0.6)[0] == se.CALL_CANT_TELL


def test_thresholds_meet_targets_on_val(info):
    rng = np.random.default_rng(0)
    y = rng.integers(0, len(CLASSES), 2000)
    p = rng.dirichlet(np.ones(len(CLASSES)), 2000)
    p[np.arange(len(y)), y] += 0.6
    p /= p.sum(1, keepdims=True)
    t = se.pick_danger_threshold(y, p, info, 0.95)
    c = se.pick_cant_tell(y, p, info, t, 0.98)
    m = se.evaluate(y, p, info, t, c)
    assert m["risk"]["venomous_recall_without_cant_tell"] >= 0.95
    assert m["risk"]["venomous_recall"] >= 0.98
    assert 0 < m["macro_recall"] <= 1
    assert set(m["big_four"]) == {"Naja naja"}
    ok, lines = se.gate_check(m)
    assert any("venomous recall" in s for s in lines)
    assert "Naja naja" in se.format_report("val", m)


def test_old_six_class_collapse(info):
    y = np.array([0, 2, 6])
    p = np.eye(len(CLASSES))[[0, 3, 6]]   # boiga predicted for ptyas: still "non_venomous" in old classes
    m = se.legacy_six(y, p, info)
    assert m["macro_recall"] == 1.0


def test_temperature_scaling_round_trip():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(200, 5)) * 3
    y = logits.argmax(1)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert np.allclose(se.temperature_scale(p, 1.0), p)
    p2 = se.temperature_scale(p, 2.0)
    assert np.allclose(p2.sum(1), 1) and (p2.max(1) <= p.max(1) + 1e-9).all()
    # labels = argmax, so a sharper (lower) temperature fits best
    assert se.fit_temperature(y, p) < 1.0


def test_top_confusions_and_pairs():
    cm = np.array([[5, 3, 0], [1, 4, 0], [0, 2, 6]])
    names = ["naja_naja", "ptyas_mucosa", "not_a_snake"]
    info = [{"risk": "dangerous"}, {"risk": "harmless"}, {"risk": "not_a_snake"}]
    top = se.top_confusions(cm, names, info, k=2)
    assert (top[0]["true"], top[0]["pred"], top[0]["count"]) == ("naja_naja", "ptyas_mucosa", 3)
    assert top[0]["true_risk"] == "dangerous" and top[0]["pred_risk"] == "harmless"
    pairs = se.confused_pairs(cm, names)
    assert pairs[0] == {"a": "naja_naja", "b": "ptyas_mucosa", "count": 4, "a_to_b": 3, "b_to_a": 1}


def test_tradeoff_rows(info):
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(len(CLASSES)), 10)
    p = rng.dirichlet(np.ones(len(CLASSES)), size=len(y))
    p[np.arange(len(y)), y] += 1
    p /= p.sum(1, keepdims=True)
    rows = se.tradeoff(y, p, y, p, info)
    assert len(rows) == 8
    assert all(0 <= r["harmless_recall"] <= 1 for r in rows)


def test_topk_rule_flags_dangerous_in_top_k(info):
    # classes: naja_naja(d), hypnale_hypnale(d), ptyas_mucosa, boiga_trigonata, other_harmless, other_dangerous(d), not_a_snake
    p = np.array([[0.08, 0.0, 0.80, 0.05, 0.05, 0.0, 0.02]])
    assert se.topk_danger(p, info, 1).tolist() == [False]
    assert se.topk_danger(p, info, 2).tolist() == [True]
    assert se.topk_danger(p, info, 2, min_prob=0.10).tolist() == [False]
    # P(dangerous)=0.08 is under t=0.5: harmless without the rule, dangerous with top-2
    assert se.decide(p, info, 0.5, 0.0)[0] == se.CALL_HARMLESS
    assert se.decide(p, info, 0.5, 0.0, topk=(2, 0.05))[0] == se.CALL_DANGEROUS
