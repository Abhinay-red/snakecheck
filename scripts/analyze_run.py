"""
analyze_run.py - which species a finished run mixes up, from its metrics.json.

    python scripts/analyze_run.py path/to/snakecheck_run.zip
    python scripts/analyze_run.py models/20261203_171921 --split test --top 30

Prints, for each scored split (default: test_external with the species prior,
plus test):
  * the largest true -> predicted mistakes, marking the ones that cross risk groups
    (e.g. dangerous -> harmless, the costly kind),
  * the species pairs mixed up in either direction,
  * what each Big Four species is mistaken for,
  * the threshold trade-off table, if the run saved one (run 2 and later).
Plain Python + numpy, no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import species_eval as se  # noqa: E402


def load_metrics(src: Path) -> dict:
    src = Path(src)
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            name = next(n for n in z.namelist() if n.endswith("metrics.json"))
            return json.loads(z.read(name))
    if src.is_dir():
        src = src / "metrics.json"
    return json.loads(src.read_text())


def report(key: str, m: dict, top: int) -> list[str]:
    names = m["class_names"]
    info = [{"name": n, "risk": m["per_class"][n]["risk"]} for n in names]
    out = [f"\n=== {key} ({m['images']} images, macro recall {m['macro_recall']:.3f}) ==="]
    out.append("Largest mistakes (true -> predicted):")
    for d in se.top_confusions(m["confusion_matrix"], names, info, k=top):
        cross = "" if d["true_risk"] == d["pred_risk"] else f"   [{d['true_risk']} -> {d['pred_risk']}]"
        out.append(f"  {d['true']:<30} -> {d['pred']:<30} {d['count']:>3} of {d['of']:<4} "
                   f"({d['share']:.0%}){cross}")
    out.append("Pairs mixed up (both directions):")
    for d in se.confused_pairs(m["confusion_matrix"], names, k=top // 2 or 1):
        out.append(f"  {d['a']:<30} <-> {d['b']:<30} {d['count']:>3}  ({d['a_to_b']} / {d['b_to_a']})")
    for sp, v in (m.get("big_four") or {}).items():
        i = names.index(v["class"])
        row = m["confusion_matrix"][i]
        wrong = sorted(((c, names[j]) for j, c in enumerate(row) if j != i and c), reverse=True)
        if wrong:
            out.append(f"{sp} (n={v['support']}, recall {v['species_recall']:.2f}) mistaken for: "
                       + ", ".join(f"{n} {c}" for c, n in wrong))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run folder, metrics.json or snakecheck_run.zip")
    ap.add_argument("--split", action="append", help="metrics key(s) to report (default: external + test)")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args(argv)
    res = load_metrics(a.run)
    keys = a.split or [k for k in res if isinstance(res[k], dict) and "confusion_matrix" in res[k]
                       and (k.endswith("_prior_species") or k == "test")]
    lines = []
    for k in keys:
        lines += report(k, res[k], a.top)
    if res.get("tradeoff_test_external"):
        lines.append("\nThreshold trade-off on test_external:")
        for r in res["tradeoff_test_external"]:
            lines.append(f"  val danger {r['val_danger_recall']:.2f} (+can't tell {r['val_with_cant_tell']:.2f}): "
                         f"venomous {r['venomous_recall']:.3f}, harmless {r['harmless_recall']:.3f}, "
                         f"can't tell {r['cant_tell_rate']:.3f}")
    if res.get("topk_tradeoff_test_external"):
        lines.append("\nTop-k warning rule on test_external:")
        for r in res["topk_tradeoff_test_external"]:
            lines.append(f"  {r['rule']:<16} venomous {r['venomous_recall']:.3f}, harmless {r['harmless_recall']:.3f}, "
                         f"can't tell {r['cant_tell_rate']:.3f}")
    print("\n".join(lines))
    return lines


if __name__ == "__main__":
    main()
