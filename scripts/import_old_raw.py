"""
import_old_raw.py - reuse the old dataset in data/raw as extra TRAINING data, safely.

The old download (scripts/dataset_download.py, now in git history) saved photos
as data/raw/<class>/<observation id>_<hash>.<ext>, without observers, licenses
or places. This script looks every observation up on iNaturalist again, so the
old photos get the same checks as new downloads:

  * research grade, wild (not captive), in India and NOT in Telangana
  * every photo of the observation has an allowed license
  * the species really belongs to the folder's class (harmless snakes must not
    be Elapidae, Viperidae or Rhabdophis; venomous classes must be that species)
  * observation not already in the catalog; at most `photos_per_observation`
    photos per observation and `photos_per_observer_per_class` per observer
  * near duplicates, and observers already in val / test / test_external, are
    handled by build_splits.py like any other new data (kept out of training)

The old files are never changed. A resized copy (long side 500 px, like the
iNaturalist "medium" photos the rest of the data uses) is written to
data/images/<class>/old_<name>.jpg and logged in manifests/catalog.csv with
source "inaturalist_old", pool "main" and the batch name you give.

    python scripts/import_old_raw.py lookup              # API lookups, cached in data/old_raw_lookup.json
    python scripts/import_old_raw.py report              # what would be imported, per class and species
    python scripts/import_old_raw.py import --batch old001
"""

from __future__ import annotations

import argparse
import io
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from data_common import (
    INatClient, Paths, append_catalog, image_fingerprint, load_config, load_json,
    read_catalog, save_json,
)

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
NAME_RE = re.compile(r"^(\d+)_(\d+)$")
# Families / genera that are dangerous: never allowed in non_venomous.
DANGEROUS = ["Elapidae", "Viperidae", "Rhabdophis"]
SNAKES = "Serpentes"
LONG_SIDE = 500


def raw_files(raw: Path) -> dict[str, list[Path]]:
    out = {}
    for d in sorted(p for p in raw.iterdir() if p.is_dir()):
        out[d.name] = sorted(f for f in d.iterdir() if f.suffix.lower() in EXTS and NAME_RE.match(f.stem))
    return out


def resolve_filters(client: INatClient, paths: Paths) -> dict:
    from fetch_dataset import resolve_taxon
    res = load_json(paths.resolved, {})
    flt = res.setdefault("filters", {})
    for name in DANGEROUS + [SNAKES]:
        if name not in flt:
            flt[name] = resolve_taxon(client, name)
    save_json(paths.resolved, res)
    return {k: v["id"] for k, v in flt.items()}


def cmd_lookup(cfg, paths, client, raw, cache_path):
    cache = load_json(cache_path, {})
    resolve_filters(client, paths)
    ids = sorted({int(NAME_RE.match(f.stem).group(1)) for fs in raw_files(raw).values() for f in fs})
    todo = [i for i in ids if str(i) not in cache]
    print(f"{len(ids)} observations in {raw}, {len(todo)} to look up")
    for k in range(0, len(todo), 200):
        chunk = todo[k:k + 200]
        data = client.get("observations", {"id": ",".join(map(str, chunk)), "per_page": 200})
        for o in data.get("results", []):
            t = o.get("taxon") or {}
            u = o.get("user") or {}
            cache[str(o["id"])] = {
                "observer_id": str(u.get("id", "")), "observer_login": u.get("login", ""),
                "quality_grade": o.get("quality_grade"), "captive": o.get("captive"),
                "place_ids": o.get("place_ids") or [],
                "taxon_id": t.get("id"), "taxon_name": t.get("name"), "rank": t.get("rank"),
                "ancestor_ids": t.get("ancestor_ids") or [],
                "species_id": t.get("min_species_taxon_id") or t.get("id"),
                "licenses": [(p.get("license_code") or "").lower() for p in o.get("photos", [])],
                "uri": o.get("uri"), "observed_on": o.get("observed_on") or "",
                "coords": (o.get("geojson") or {}).get("coordinates") or ["", ""],
            }
        for i in chunk:
            cache.setdefault(str(i), {"missing": True})   # deleted or hidden on iNaturalist
        save_json(cache_path, cache)
        print(f"  looked up {min(k + 200, len(todo))}/{len(todo)}")
    print(f"Cached {len(cache)} observations in {cache_path}")


def plan(cfg, paths, raw, cache_path):
    """Decide, per file, whether it may be imported. Returns (accepted rows-to-be, reasons Counter)."""
    cache = load_json(cache_path, None)
    if cache is None:
        raise SystemExit("Run `import_old_raw.py lookup` first.")
    res = load_json(paths.resolved, {})
    flt = {k: v["id"] for k, v in res.get("filters", {}).items()}
    taxa_ids = {k: v["id"] for k, v in res["taxa"].items()}
    india = {p["id"] for p in res["places"]["main"]}
    excl = {p["id"] for p in res["exclude_places"]["main"]} | {p["id"] for p in res["places"]["external_test"]}
    licenses = {l.lower() for l in cfg["download"]["licenses"]}
    limits = cfg["limits"]
    catalog = read_catalog(paths.catalog)
    seen_obs = {r["observation_id"] for r in catalog}
    seen_ids = {r["image_id"] for r in catalog}
    obs_count = Counter((r["class"], r["observer_id"]) for r in catalog)
    hard = {}
    for cls, ccfg in cfg["classes"].items():
        for t in ccfg["taxa"]:
            if t.get("group") == "hard_negative":
                hard[taxa_ids[t["name"]]] = cls
    species_of = {cls: [taxa_ids[t["name"]] for t in ccfg["taxa"]] for cls, ccfg in cfg["classes"].items()}

    why = Counter()
    take = []
    for cls, files in raw_files(raw).items():
        if cls not in cfg["classes"]:
            why[f"folder {cls} is not a class"] += len(files)
            continue
        by_obs = defaultdict(list)
        for f in files:
            by_obs[NAME_RE.match(f.stem).group(1)].append(f)
        for oid in sorted(by_obs, key=int):
            fs = by_obs[oid]
            o = cache.get(oid) or {"missing": True}
            anc = set(o.get("ancestor_ids") or []) | {o.get("taxon_id")}
            reason = None
            if o.get("missing"):
                reason = "observation gone from iNaturalist"
            elif oid in seen_obs:
                reason = "observation already in catalog"
            elif o["quality_grade"] != cfg["download"]["quality_grade"]:
                reason = "not research grade"
            elif o["captive"]:
                reason = "captive"
            elif not india & set(o["place_ids"]):
                reason = "outside India"
            elif excl & set(o["place_ids"]):
                reason = "in Telangana (held out)"
            elif not o["licenses"] or any(l not in licenses for l in o["licenses"]):
                reason = "license not allowed"
            elif cls == "non_venomous" and (flt[SNAKES] not in anc or anc & {flt[n] for n in DANGEROUS}):
                reason = "species does not fit non_venomous"
            elif cls != "non_venomous" and not anc & set(species_of[cls]):
                reason = f"species does not fit {cls}"
            elif not o["observer_id"]:
                reason = "no observer id"
            if reason:
                why[reason] += len(fs)
                continue
            kept = 0
            for f in fs:
                if kept >= limits["photos_per_observation"]:
                    why["more than 2 photos per observation"] += 1
                    continue
                if obs_count[(cls, o["observer_id"])] >= limits["photos_per_observer_per_class"]:
                    why["observer cap reached"] += 1
                    continue
                if f"inatold:{f.stem}" in seen_ids:
                    continue
                kept += 1
                obs_count[(cls, o["observer_id"])] += 1
                group = "hard_negative" if (cls == "non_venomous" and anc & set(hard)) else "core"
                take.append((cls, group, oid, o, f))
    return take, why


def cmd_report(cfg, paths, raw, cache_path):
    take, why = plan(cfg, paths, raw, cache_path)
    print(f"Would import {len(take)} images")
    for cls, n in sorted(Counter(t[0] for t in take).items()):
        print(f"  {cls:<18}{n:>6}")
    for cls in sorted({t[0] for t in take}):
        g = Counter(t[1] for t in take if t[0] == cls)
        sp = Counter(t[3]["taxon_name"] for t in take if t[0] == cls)
        print(f"\n[{cls}] groups {dict(g)}; {len(sp)} taxa; top: "
              + ", ".join(f"{s} {k}" for s, k in sp.most_common(15)))
    print("\nSkipped: " + "; ".join(f"{k} {v}" for k, v in why.most_common()))
    return take


def cmd_import(cfg, paths, raw, cache_path, batch, max_per_group=None):
    from PIL import Image
    take, why = plan(cfg, paths, raw, cache_path)
    if max_per_group:
        # Round-robin over species so a capped group keeps every species, not just the first ones.
        by_sp = defaultdict(list)
        for t in take:
            by_sp[(t[0], t[1], " ".join((t[3]["taxon_name"] or "").split(" ")[:2]))].append(t)
        queues, take = list(by_sp.values()), []
        while any(queues):
            for q in queues:
                if q:
                    take.append(q.pop(0))
        cnt, kept = Counter(), []
        for t in take:
            cap = max_per_group.get((t[0], t[1]))
            if cap is not None and cnt[(t[0], t[1])] >= cap:
                why[f"{t[1]} cap for {t[0]}"] += 1
                continue
            cnt[(t[0], t[1])] += 1
            kept.append(t)
        take = kept
    seen_sha = {r["sha256"] for r in read_catalog(paths.catalog)}
    rows, done = [], Counter()
    now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    for k, (cls, group, oid, o, f) in enumerate(take, 1):
        try:
            with Image.open(f) as img:
                img = img.convert("RGB")
                w, h = img.size
                if min(w, h) < cfg["download"]["min_side"]:
                    why["too small"] += 1
                    continue
                s = LONG_SIDE / max(w, h)
                if s < 1:
                    img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=90)
            data = buf.getvalue()
            sha, ph, w, h = image_fingerprint(data)
        except Exception:
            why["unreadable image"] += 1
            continue
        if sha in seen_sha:
            why["exact duplicate"] += 1
            continue
        rel = f"images/{cls}/old_{f.stem}.jpg"
        dest = paths.images.parent / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        seen_sha.add(sha)
        c = o["coords"]
        rows.append({
            "image_id": f"inatold:{f.stem}", "source": "inaturalist_old", "pool": "main",
            "class": cls, "group": group, "taxon_id": o["taxon_id"], "taxon_name": o["taxon_name"],
            "observation_id": oid, "observer_id": o["observer_id"], "observer_login": o["observer_login"],
            "license": ";".join(sorted(set(o["licenses"]))), "url": "",
            "observation_url": o["uri"] or f"https://www.inaturalist.org/observations/{oid}",
            "observed_on": o["observed_on"], "lat": c[1] if len(c) > 1 else "", "lng": c[0] if c else "",
            "width": w, "height": h, "sha256": sha, "phash": ph, "batch": batch,
            "path": rel, "fetched_at": now(),
        })
        done[cls] += 1
        if len(rows) >= 500:
            append_catalog(paths.catalog, rows)
            rows = []
            print(f"  {k}/{len(take)}  " + ", ".join(f"{c} {n}" for c, n in sorted(done.items())), flush=True)
    append_catalog(paths.catalog, rows)
    print(f"Imported {sum(done.values())} old images as batch '{batch}': "
          + ", ".join(f"{c} {n}" for c, n in sorted(done.items())))
    print("Skipped: " + "; ".join(f"{k} {v}" for k, v in why.most_common()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["lookup", "report", "import"])
    ap.add_argument("--raw", type=Path, default=Paths().root / "data" / "raw")
    ap.add_argument("--batch", default="old001")
    ap.add_argument("--max-per-group", nargs="*", default=[],
                    help="caps like non_venomous:hard_negative=1200")
    a = ap.parse_args(argv)
    paths = Paths()
    cfg = load_config(paths.config)
    cache = paths.root / "data" / "old_raw_lookup.json"
    if a.cmd == "lookup":
        client = INatClient(api=cfg["api"], delay_s=cfg["download"]["request_delay_s"])
        cmd_lookup(cfg, paths, client, a.raw, cache)
    elif a.cmd == "report":
        cmd_report(cfg, paths, a.raw, cache)
    else:
        caps = {}
        for s in a.max_per_group:
            k, v = s.split("=")
            c, g = k.split(":")
            caps[(c, g)] = int(v)
        cmd_import(cfg, paths, a.raw, cache, a.batch, caps)


if __name__ == "__main__":
    main()
