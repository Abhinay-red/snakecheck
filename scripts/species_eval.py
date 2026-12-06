"""
species_eval.py - class metadata, location prior, decision rule and metrics for
the species-level SnakeCheck model. Plain numpy (+ csv/yaml), so it runs anywhere
and is easy to test.

The model predicts one of about 60 classes: one per common Indian species, plus
`other_harmless_snake`, `other_dangerous_snake` and `not_a_snake`. Venom status
is looked up from the class, never learned (Bolon et al. 2022). Each class has a
risk group:

    dangerous    every elapid and viper, plus Rhabdophis (needs hospital/antivenom)
    mild         rear-fanged colubrids (Boiga, Ahaetulla, ...): local symptoms only
    harmless     everything else that is a snake
    not_a_snake

Decision rule (what the app does with the probabilities):

 1. Optional location prior with weights w(c, region): species never recorded
    in the region are down-weighted (harmless/mild x0.05, dangerous only x0.5, so
    a wrong or sparse map can never hide a cobra). By default the weights only
    re-rank species inside each risk group, so the dangerous call is unchanged
    (see apply_prior).
 2. P(dangerous) = sum of the dangerous classes. If P(dangerous) >= t, say
    "dangerous". t is picked on val so that `danger_recall` of dangerous snakes
    are caught by this step alone.
 3. Otherwise the answer is "harmless snake" (harmless + mild) or "not a snake",
    whichever group is more likely, but only if that group's probability is at
    least c. If not, the answer is "can't tell, treat it as dangerous". c is the
    smallest value that lifts dangerous recall on val (counting "can't tell" as
    caught) to `cant_tell_recall`.

Both thresholds are fixed on val and then applied unchanged to test and
test_external.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

RISKS = ("dangerous", "mild", "harmless", "not_a_snake")

# Answers of the decision rule.
CALL_DANGEROUS, CALL_HARMLESS, CALL_NOT_SNAKE, CALL_CANT_TELL = 0, 1, 2, 3
CALL_NAMES = ("dangerous", "harmless_snake", "not_a_snake", "cant_tell")

BIG_FOUR = ("Naja naja", "Daboia russelii", "Bungarus caeruleus", "Echis carinatus")

# Pooled and special classes, and the old 6-class names (so the code also runs on
# the 6-class v3 dataset for a quick check).
SPECIAL_RISK = {
    "not_a_snake": "not_a_snake",
    "other_harmless_snake": "harmless",
    "other_harmless": "harmless",
    "other_mild_snake": "mild",
    "other_dangerous_snake": "dangerous",
    "other_dangerous": "dangerous",
    "non_venomous": "harmless",
}
LEGACY_SPECIES = {
    "cobra": "Naja naja",
    "russells_viper": "Daboia russelii",
    "common_krait": "Bungarus caeruleus",
    "sawscaled_viper": "Echis carinatus",
}
# For the "old 6 classes" comparison with run 1 (macro recall 0.65).
LEGACY_GROUP_OF_SPECIES = {v: k for k, v in LEGACY_SPECIES.items()}


def norm_name(s: str) -> str:
    """'naja_naja', 'Naja naja', 'NAJA-NAJA' -> 'naja naja'."""
    return re.sub(r"[\s_\-]+", " ", str(s)).strip().lower()


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Class metadata
# ---------------------------------------------------------------------------

def _from_class_table(path: Path) -> dict:
    """manifests/classes.csv (if the data pipeline writes one).

    Columns used: class (required); species or taxon_name; risk or venom_risk
    (dangerous/mild/harmless/not_a_snake) or venomous (true/false); big_four (0/1).
    """
    out = {}
    for r in read_csv(path):
        c = r.get("class") or r.get("class_name")
        if not c:
            continue
        risk = (r.get("risk") or r.get("venom_risk") or "").strip().lower() or None
        if risk is None and r.get("venomous", "").strip():
            risk = "dangerous" if r["venomous"].strip().lower() in ("1", "true", "yes") else "harmless"
        bf = r.get("big_four", "").strip().lower()
        out[c] = {"species": (r.get("species") or r.get("taxon_name") or "").strip() or None,
                  "risk": risk,
                  "big_four": (bf in ("1", "true", "yes")) if bf else None}
    return out


def _from_config(path: Path) -> dict:
    """config/dataset.yaml: a class may give `risk`, `venomous`, `species` or a single species taxon."""
    try:
        import yaml
    except ImportError:
        return {}
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out = {}
    for c, v in (cfg.get("classes") or {}).items():
        v = v or {}
        risk = v.get("risk") or v.get("venom_risk")
        if risk is None and isinstance(v.get("venomous"), bool):
            # Old config: venomous true/false. A pooled harmless class stays harmless.
            risk = "dangerous" if v["venomous"] else None
        species = v.get("species") or v.get("taxon_name")
        taxa = v.get("taxa") or []
        if not species and len(taxa) == 1 and isinstance(taxa[0], dict):
            name = taxa[0].get("name", "")
            if len(name.split()) == 2:
                species = name
        out[c] = {"species": species, "risk": risk.lower() if isinstance(risk, str) else None, "big_four": None}
    return out


def build_class_info(class_names, venom_csv: Path | None = None, class_table: Path | None = None,
                     config_path: Path | None = None, unknown_risk: str | None = None) -> list[dict]:
    """One dict per class, in model order: name, species, risk, big_four.

    Sources, first match wins: classes.csv > dataset.yaml > special/legacy names >
    venom_risk.csv looked up by species name (the class name with _ as space).
    A class whose risk cannot be found stops the run, unless unknown_risk is set
    (use "dangerous" to stay on the safe side).
    """
    table = _from_class_table(Path(class_table)) if class_table and Path(class_table).exists() else {}
    config = _from_config(Path(config_path)) if config_path and Path(config_path).exists() else {}
    venom, venom_by_id = {}, {}
    if venom_csv and Path(venom_csv).exists():
        for r in read_csv(Path(venom_csv)):
            venom[norm_name(r["species"])] = r
            venom_by_id[str(r.get("taxon_id", "")).strip()] = r

    info, missing = [], []
    for c in class_names:
        t, k = table.get(c, {}), config.get(c, {})
        species = t.get("species") or k.get("species") or LEGACY_SPECIES.get(c)
        if not species and c.isdigit() and c in venom_by_id:   # folders named by iNaturalist taxon id
            species = venom_by_id[c]["species"]
        if not species and c not in SPECIAL_RISK and len(norm_name(c).split()) >= 2:
            species = norm_name(c).capitalize()
        v = venom.get(norm_name(species)) if species else None
        if v is not None:
            species = v["species"]   # canonical spelling
        risk = t.get("risk") or k.get("risk") or SPECIAL_RISK.get(c) \
            or (v["venom_risk"].strip().lower() if v else None) \
            or ("dangerous" if c in LEGACY_SPECIES else None)
        if risk not in RISKS:
            if unknown_risk:
                risk = unknown_risk
            else:
                missing.append(c)
        bf = t.get("big_four")
        if bf is None:
            bf = bool(species) and norm_name(species) in {norm_name(s) for s in BIG_FOUR}
        info.append({"name": c, "species": species, "risk": risk, "big_four": bool(bf),
                     "taxon_id": (v or {}).get("taxon_id") or None})
    if missing:
        raise SystemExit(
            "No venom risk found for these classes: " + ", ".join(missing) +
            ".\nAdd them to manifests/classes.csv (class,species,risk) or plans/venom_risk.csv, "
            "or pass --unknown_risk dangerous.")
    return info


def risk_masks(info) -> dict:
    r = np.array([i["risk"] for i in info])
    return {k: r == k for k in RISKS}


# ---------------------------------------------------------------------------
# Location prior
# ---------------------------------------------------------------------------

def location_weights(info, presence_csv: Path, region: str, absent_harmless: float = 0.05,
                     absent_dangerous: float = 0.5, min_obs: int = 1) -> tuple[np.ndarray, dict]:
    """Per-class weights for one state, from plans/presence_by_state.csv.

    Pooled classes, not_a_snake and species missing from the table keep weight 1.
    A dangerous species with no record in the region is only lightly down-weighted
    and never removed. Returns (weights, report).
    """
    rows = read_csv(Path(presence_csv))
    cols = {norm_name(k): k for k in rows[0]} if rows else {}
    col = cols.get(norm_name(region))
    if col is None:
        raise SystemExit(f"Region '{region}' is not a column of {presence_csv}. "
                         f"Choose one of: {', '.join(k for k in rows[0] if k not in ('taxon_id', 'species'))}")
    counts = {norm_name(r["species"]): int(float(r[col] or 0)) for r in rows}
    w = np.ones(len(info))
    report = {"region": region, "present": [], "absent_dangerous_kept_x%.2f" % absent_dangerous: [],
              "absent_harmless_x%.2f" % absent_harmless: [], "not_in_table": []}
    for i, ci in enumerate(info):
        if not ci["species"] or ci["risk"] == "not_a_snake":
            continue
        n = counts.get(norm_name(ci["species"]))
        if n is None:
            report["not_in_table"].append(ci["name"])
        elif n >= min_obs:
            report["present"].append(ci["name"])
        elif ci["risk"] == "dangerous":
            w[i] = absent_dangerous
            report["absent_dangerous_kept_x%.2f" % absent_dangerous].append(ci["name"])
        else:
            w[i] = absent_harmless
            report["absent_harmless_x%.2f" % absent_harmless].append(ci["name"])
    return w, report


def apply_prior(probs: np.ndarray, weights: np.ndarray | None, info=None, mode: str = "species") -> np.ndarray:
    """Re-weight probabilities by location.

    mode "species" (default, safe): the weights only re-rank classes WITHIN each
    risk group (dangerous / harmless+mild / not_a_snake). The group totals, and so
    the dangerous call and its val threshold, stay exactly as they were; only the
    species name gets better.
    mode "full": p'(c) ~ p(c) * w(c) over all classes (Bolon et al.). This can also
    move probability between groups, so the val thresholds are no longer exact.
    """
    if weights is None:
        return probs
    p = probs * weights[None, :]
    if mode == "full" or info is None:
        return p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    out = np.zeros_like(probs, dtype=float)
    m = risk_masks(info)
    for g in (m["dangerous"], m["harmless"] | m["mild"], m["not_a_snake"]):
        if not g.any():
            continue
        tot = probs[:, g].sum(1, keepdims=True)
        sub = p[:, g]
        out[:, g] = sub / np.maximum(sub.sum(1, keepdims=True), 1e-12) * tot
    return out


# ---------------------------------------------------------------------------
# Decision rule and thresholds
# ---------------------------------------------------------------------------

def group_probs(probs: np.ndarray, info) -> dict:
    m = risk_masks(info)
    return {"dangerous": probs[:, m["dangerous"]].sum(1),
            "harmless_snake": probs[:, m["harmless"] | m["mild"]].sum(1),
            "not_a_snake": probs[:, m["not_a_snake"]].sum(1)}


def topk_danger(probs: np.ndarray, info, k: int, min_prob: float = 0.0) -> np.ndarray:
    """SnakeCLEF-style warning: True where a dangerous species is among the top-k
    classes with probability >= min_prob."""
    d = risk_masks(info)["dangerous"]
    k = min(k, probs.shape[1])
    top = np.argsort(-probs, 1)[:, :k]
    hit = d[top] & (np.take_along_axis(probs, top, 1) >= min_prob)
    return hit.any(1)


def decide(probs: np.ndarray, info, t: float, c: float, topk: tuple | None = None) -> np.ndarray:
    """The app's answer per image: CALL_DANGEROUS / HARMLESS / NOT_SNAKE / CANT_TELL.

    topk = (k, min_prob) adds the top-k warning: also "dangerous" when a dangerous
    species is in the top k with at least min_prob.
    """
    g = group_probs(probs, info)
    calls = np.where(g["harmless_snake"] >= g["not_a_snake"], CALL_HARMLESS, CALL_NOT_SNAKE)
    conf = np.maximum(g["harmless_snake"], g["not_a_snake"])
    calls = np.where(conf < c, CALL_CANT_TELL, calls)
    danger = g["dangerous"] >= t
    if topk:
        danger |= topk_danger(probs, info, int(topk[0]), float(topk[1]))
    return np.where(danger, CALL_DANGEROUS, calls)


def true_groups(y: np.ndarray, info) -> np.ndarray:
    """0 dangerous, 1 harmless or mild snake, 2 not a snake (same codes as the calls)."""
    r = np.array([i["risk"] for i in info])[y]
    return np.where(r == "dangerous", 0, np.where(r == "not_a_snake", 2, 1))


def pick_danger_threshold(y, probs, info, target=0.95) -> float:
    """Highest t such that P(dangerous) >= t catches `target` of the dangerous images."""
    pd = group_probs(probs, info)["dangerous"]
    is_d = true_groups(np.asarray(y), info) == 0
    if not is_d.any():
        return 0.5
    s = np.sort(pd[is_d])[::-1]
    return float(s[max(int(math.ceil(target * len(s))), 1) - 1])


def pick_cant_tell(y, probs, info, t, target=0.97, topk=None) -> float:
    """Smallest c that lifts dangerous recall (can't tell counted as caught) to `target`."""
    y = np.asarray(y)
    is_d = true_groups(y, info) == 0
    if not is_d.any():
        return 0.0
    for c in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        calls = decide(probs[is_d], info, t, c, topk)
        if np.isin(calls, (CALL_DANGEROUS, CALL_CANT_TELL)).mean() >= target:
            return float(c)
    return 1.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def binary_auc(pos: np.ndarray, score: np.ndarray) -> float:
    a, b = score[pos], score[~pos]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def _rate(num, den):
    return float(num / den) if den else float("nan")


def evaluate(y, probs, info, t: float, c: float, min_support: int = 20, topk=None) -> dict:
    y, probs = np.asarray(y), np.asarray(probs)
    names = [i["name"] for i in info]
    n = len(names)
    pred = probs.argmax(1)
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y, pred), 1)
    per_class = {}
    for i, name in enumerate(names):
        sup, tp, pc = int(cm[i].sum()), int(cm[i, i]), int(cm[:, i].sum())
        per_class[name] = {"support": sup, "recall": _rate(tp, sup), "precision": _rate(tp, pc),
                           "risk": info[i]["risk"]}
    rec = [v["recall"] for v in per_class.values() if v["support"]]
    rec20 = [v["recall"] for v in per_class.values() if v["support"] >= min_support]
    top3 = np.argsort(-probs, 1)[:, :3]

    tg = true_groups(y, info)
    calls = decide(probs, info, t, c, topk)
    g = group_probs(probs, info)
    d, h, ns = tg == 0, tg == 1, tg == 2
    snakes = tg != 2
    risk = {
        "threshold_dangerous": float(t), "threshold_cant_tell": float(c),
        "topk_rule": list(topk) if topk else None,
        "dangerous_images": int(d.sum()), "harmless_snake_images": int(h.sum()), "not_a_snake_images": int(ns.sum()),
        # The app treats "can't tell" as dangerous, so it counts as caught.
        "venomous_recall": _rate((d & np.isin(calls, (CALL_DANGEROUS, CALL_CANT_TELL))).sum(), d.sum()),
        "venomous_recall_without_cant_tell": _rate((d & (calls == CALL_DANGEROUS)).sum(), d.sum()),
        "harmless_recall": _rate((h & (calls == CALL_HARMLESS)).sum(), h.sum()),
        "not_a_snake_recall": _rate((ns & (calls == CALL_NOT_SNAKE)).sum(), ns.sum()),
        "dangerous_called_harmless": int((d & (calls == CALL_HARMLESS)).sum()),
        "dangerous_called_not_a_snake": int((d & (calls == CALL_NOT_SNAKE)).sum()),
        "harmless_called_dangerous": int((h & (calls == CALL_DANGEROUS)).sum()),
        "cant_tell_rate": _rate((calls == CALL_CANT_TELL).sum(), len(calls)),
        "cant_tell_rate_harmless": _rate((h & (calls == CALL_CANT_TELL)).sum(), h.sum()),
        "auc_dangerous_vs_harmless": binary_auc(d[snakes], g["dangerous"][snakes]),
        "call_matrix": {CALL_NAMES[a]: {CALL_NAMES[b]: int(((tg == a) & (calls == b)).sum()) for b in range(4)}
                        for a in range(3)},
    }

    big_four = {}
    for i, ci in enumerate(info):
        if ci["big_four"]:
            m = y == i
            big_four[ci["species"] or ci["name"]] = {
                "class": ci["name"], "support": int(m.sum()),
                "species_recall": _rate((pred[m] == i).sum(), m.sum()),
                "called_dangerous_or_cant_tell": _rate(np.isin(calls[m], (CALL_DANGEROUS, CALL_CANT_TELL)).sum(), m.sum()),
            }

    return {
        "images": int(len(y)),
        "macro_recall": float(np.mean(rec)) if rec else float("nan"),
        f"macro_recall_classes_n{min_support}plus": float(np.mean(rec20)) if rec20 else float("nan"),
        "classes_with_images": len(rec),
        "top1": float((pred == y).mean()) if len(y) else float("nan"),
        "top3": float((top3 == y[:, None]).any(1).mean()) if len(y) else float("nan"),
        "risk": risk,
        "big_four": big_four,
        "old_6_classes": legacy_six(y, probs, info),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": names,
    }


def legacy_six(y, probs, info) -> dict:
    """Collapse to run 1's 6 classes (Big Four, non_venomous, not_a_snake) for comparison.

    Other dangerous species have no old class: they count as correct only if
    predicted as some other dangerous class, so they are left out of the macro.
    """
    def group(i):
        ci = info[i]
        if ci["risk"] == "not_a_snake":
            return "not_a_snake"
        if ci["species"] in LEGACY_GROUP_OF_SPECIES:
            return LEGACY_GROUP_OF_SPECIES[ci["species"]]
        return "other_dangerous" if ci["risk"] == "dangerous" else "non_venomous"
    gmap = np.array([group(i) for i in range(len(info))])
    gt, gp = gmap[np.asarray(y)], gmap[np.asarray(probs).argmax(1)]
    out = {}
    for k in ("non_venomous", "cobra", "russells_viper", "common_krait", "sawscaled_viper", "not_a_snake"):
        m = gt == k
        out[k] = {"support": int(m.sum()), "recall": _rate((gp[m] == k).sum(), m.sum())}
    r = [v["recall"] for v in out.values() if v["support"]]
    return {"macro_recall": float(np.mean(r)) if r else float("nan"), "per_class": out}


TARGETS = {"venomous_recall": 0.95, "big_four_species_recall": 0.80, "harmless_recall": 0.85}


def gate_check(m: dict, targets: dict = TARGETS, min_support: int = 5) -> tuple[bool, list[str]]:
    lines, ok = [], True

    def check(name, value, gate, n=None):
        nonlocal ok
        if value != value:
            lines.append(f"  {name:<40} no images            [SKIP]")
            return
        if n is not None and n < min_support:
            lines.append(f"  {name:<40} {value:.3f}  (only {n} images, not judged) [SKIP]")
            return
        passed = value >= gate
        ok &= passed
        lines.append(f"  {name:<40} {value:.3f}  target >= {gate:.2f}  [{'PASS' if passed else 'FAIL'}]")

    r = m["risk"]
    check("venomous recall (can't tell = caught)", r["venomous_recall"], targets["venomous_recall"])
    for sp, v in m["big_four"].items():
        check(f"{sp} species recall", v["species_recall"], targets["big_four_species_recall"], v["support"])
    check("harmless snake recall", r["harmless_recall"], targets["harmless_recall"])
    return ok, lines


def format_report(name: str, m: dict, max_rows: int = 80) -> str:
    r = m["risk"]
    out = [f"== {name}: {m['images']} images ==",
           f"species: macro recall {m['macro_recall']:.3f} over {m['classes_with_images']} classes, "
           f"top-1 {m['top1']:.3f}, top-3 {m['top3']:.3f}",
           f"old 6 classes (compare with run 1's 0.65): macro recall {m['old_6_classes']['macro_recall']:.3f}",
           f"risk (t={r['threshold_dangerous']:.3f}, can't tell below {r['threshold_cant_tell']:.2f}):",
           f"  venomous recall {r['venomous_recall']:.3f} ({r['venomous_recall_without_cant_tell']:.3f} without can't tell), "
           f"harmless recall {r['harmless_recall']:.3f}, not-a-snake recall {r['not_a_snake_recall']:.3f}",
           f"  can't tell: {r['cant_tell_rate']:.1%} of all images, {r['cant_tell_rate_harmless']:.1%} of harmless snakes; "
           f"AUC {r['auc_dangerous_vs_harmless']:.3f}",
           f"  dangerous called harmless: {r['dangerous_called_harmless']} of {r['dangerous_images']}, "
           f"called not a snake: {r['dangerous_called_not_a_snake']}"]
    if m["big_four"]:
        out.append("Big Four:")
        for sp, v in m["big_four"].items():
            out.append(f"  {sp:<22} n={v['support']:<4} species recall {v['species_recall']:.3f}, "
                       f"flagged dangerous/can't tell {v['called_dangerous_or_cant_tell']:.3f}")
    out.append(f"{'class':<32}{'risk':<12}{'n':>5}{'recall':>8}{'prec':>7}")
    rows = sorted(m["per_class"].items(), key=lambda kv: -kv[1]["support"])
    for k, v in rows[:max_rows]:
        if v["support"]:
            flag = "" if v["support"] >= 20 else "  (n<20)"
            out.append(f"{k:<32}{v['risk']:<12}{v['support']:>5}{v['recall']:>8.3f}{v['precision']:>7.3f}{flag}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Calibration, confusions and the threshold trade-off (run 2)
# ---------------------------------------------------------------------------

def temperature_scale(probs: np.ndarray, T: float) -> np.ndarray:
    """Softmax(logits / T), computed from probabilities (log p = logits + const)."""
    if T == 1.0:
        return probs
    z = np.log(np.clip(probs, 1e-12, 1.0)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(y, probs, grid=None) -> float:
    """Temperature that minimises the negative log-likelihood on (val) labels."""
    y = np.asarray(y)
    grid = np.round(np.arange(0.5, 3.01, 0.05), 2) if grid is None else grid
    best, best_nll = 1.0, float("inf")
    for T in grid:
        p = temperature_scale(probs, float(T))
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean()
        if nll < best_nll:
            best, best_nll = float(T), nll
    return best


def top_confusions(cm, names, info=None, k: int = 25, min_count: int = 1) -> list[dict]:
    """Largest off-diagonal cells of a confusion matrix: true class -> predicted class."""
    cm = np.asarray(cm)
    risk = [i["risk"] for i in info] if info else [None] * len(names)
    out = []
    for i in range(len(names)):
        n = int(cm[i].sum())
        for j in range(len(names)):
            if i != j and cm[i, j] >= min_count:
                out.append({"true": names[i], "pred": names[j], "count": int(cm[i, j]), "of": n,
                            "share": float(cm[i, j] / n) if n else float("nan"),
                            "true_risk": risk[i], "pred_risk": risk[j]})
    out.sort(key=lambda d: (-d["count"], -d["share"]))
    return out[:k]


def confused_pairs(cm, names, k: int = 15) -> list[dict]:
    """Species pairs mixed up in either direction, summed (A->B plus B->A)."""
    cm = np.asarray(cm)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = int(cm[i, j] + cm[j, i])
            if c:
                pairs.append({"a": names[i], "b": names[j], "count": c,
                              "a_to_b": int(cm[i, j]), "b_to_a": int(cm[j, i])})
    pairs.sort(key=lambda d: -d["count"])
    return pairs[:k]


def tradeoff(y_val, p_val, y, p, info, danger_targets=(0.90, 0.93, 0.95, 0.97),
             cant_tell_extra=(0.0, 0.02)) -> list[dict]:
    """How harmless recall and can't-tell rate move with the val recall targets.

    For each (danger_recall, cant_tell_recall = danger_recall + extra) pair the
    thresholds are picked on val and applied to (y, p), like the main run.
    """
    rows = []
    for dt in danger_targets:
        t = pick_danger_threshold(y_val, p_val, info, dt)
        for ex in cant_tell_extra:
            ct = min(dt + ex, 1.0)
            c = pick_cant_tell(y_val, p_val, info, t, ct) if ex > 0 else 0.0
            r = evaluate(y, p, info, t, c)["risk"]
            rows.append({"rule": "sum", "val_danger_recall": dt, "val_with_cant_tell": ct, "t": t, "c": c,
                         "venomous_recall": r["venomous_recall"], "harmless_recall": r["harmless_recall"],
                         "cant_tell_rate": r["cant_tell_rate"],
                         "harmless_called_dangerous": r["harmless_called_dangerous"]})
    return rows


def topk_tradeoff(y_val, p_val, y, p, info, t, c, ks=(2, 3, 5), min_probs=(0.05, 0.10, 0.20),
                  ct_target: float = 0.97) -> list[dict]:
    """The top-k warning added on top of the main thresholds (t, c from val).

    c is re-picked on val for each rule, so the can't-tell share can shrink when the
    rule already catches the doubtful snakes.
    """
    rows = []
    for k in ks:
        for mp in min_probs:
            rule = (k, mp)
            c2 = pick_cant_tell(y_val, p_val, info, t, ct_target, rule) if c > 0 else 0.0
            rv = evaluate(y_val, p_val, info, t, c2, topk=rule)["risk"]
            r = evaluate(y, p, info, t, c2, topk=rule)["risk"]
            rows.append({"rule": f"top-{k} >= {mp:.2f}", "k": k, "min_prob": mp, "c": c2,
                         "val_venomous_recall": rv["venomous_recall"], "val_harmless_recall": rv["harmless_recall"],
                         "venomous_recall": r["venomous_recall"], "harmless_recall": r["harmless_recall"],
                         "cant_tell_rate": r["cant_tell_rate"],
                         "venomous_recall_without_cant_tell": r["venomous_recall_without_cant_tell"]})
    return rows

