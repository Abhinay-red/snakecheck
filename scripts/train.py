"""
train.py - species-level SnakeCheck training (PyTorch + timm) on the frozen splits.

Reads the folders written by
    python scripts/build_splits.py --materialize data/splits
i.e. <data_dir>/<split>/<class>/<image> with splits train, val, test, test_external.

  * Classes are the folder names under train/ (about 60: one per common Indian
    species, other_harmless_snake, other_dangerous_snake, not_a_snake), so the
    model follows whatever the data pipeline produced. Venom risk per class comes
    from manifests/classes.csv if present, else config/dataset.yaml, else
    plans/venom_risk.csv by species name (see species_eval.build_class_info).
  * Backbone: a timm model (default ConvNeXt-Base, CLIP LAION-2B weights fine-tuned
    on ImageNet-12k/1k, 384 px). The first epochs run at a lower resolution to
    save time, the rest at 384.
  * Loss: focal loss (gamma 2) with square-root class-balanced sampling.
  * Model selection: val macro recall (mean recall over classes).
  * After training: the dangerous threshold and the "can't tell" threshold are
    picked on val, then val, test (India, unseen observers) and test_external
    (Telangana, never trained on) are scored once with them. test_external is
    scored without the Telangana location prior, with it applied inside risk groups
    (species names only, the safe default), and with it applied fully.

Usage
    python scripts/train.py --data_dir data/splits
    python scripts/train.py --data_dir data/splits --epochs 2 --warm_epochs 1 --limit_per_class 20   # quick check
    python scripts/train.py --data_dir data/splits --eval_only models/<run>/best.pt
    python scripts/train.py --backbone vit_base_patch16_clip_384.laion2b_ft_in12k_in1k   # another backbone

The Kaggle notebook calls main() from this file, so both train the same way.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import species_eval as se  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "val", "test", "test_external")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Run 2 defaults (2026-12-05). Run 1 used: convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384,
# img 384 (256 warm-up for 6 epochs), 16 epochs, lr 1e-4, focal gamma 2, smoothing 0.05,
# no layer decay / EMA / group loss / temperature.
RUN2 = dict(epochs=30, patience=8, warmup_epochs=2, layer_decay=0.8, danger_weight=1.0, class_boost="",
            photo_aug=0)
RUN1 = dict(backbone="convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384", img_size=384, warm_img_size=256,
            warm_epochs=6, epochs=16, lr=1e-4, warmup_epochs=1, focal_gamma=2.0, label_smoothing=0.05,
            drop_path=0.2, patience=5, layer_decay=1.0, ema_decay=0.0, group_loss=0.0, text_init=False,
            grad_checkpointing=False, calibrate=False, danger_weight=1.0, class_boost="", photo_aug=0)
DEFAULTS = dict(
    backbone="hf-hub:imageomics/bioclip-2",   # BioCLIP 2: ViT-L/14 trained on 200M tree-of-life photos (MIT)
    # run 3: run 2's best epoch was 6 of 30 (early stop at 14), so a 12-epoch schedule lets the
    # learning rate actually anneal around where the model peaks, and saves about 4 hours.
    img_size=224, warm_img_size=0, warm_epochs=0, epochs=12,
    batch_size=32, lr=3e-5, head_lr=1e-3, weight_decay=0.05, warmup_epochs=1, layer_decay=0.75,
    focal_gamma=0.0, label_smoothing=0.1, sampling_power=0.5, drop_path=0.1,
    group_loss=0.5, ema_decay=0.9995, text_init=True, grad_checkpointing=True, calibrate=True,
    patience=4, tta=2, workers=4, seed=42, max_hours=10.0,
    # run 3, targeted at Telangana cobras and kraits being called harmless:
    danger_weight=2.0,     # loss x this for images of dangerous species
    class_boost="naja_naja=2,bungarus_caeruleus=2,ptyas_mucosa=1.5,lycodon_aulicus=1.5,"
                "lycodon_fasciolatus=1.5,lycodon_striatus=1.5,oligodon_taeniolatus=1.5,"
                "dendrelaphis_tristis=1.25,fowlea_piscator=1.25",
    photo_aug=1,           # phone-photo augmentation: colour, grey/night, blur, low resolution
    topk_k=0, topk_min=0.05,
    danger_recall=0.95, cant_tell_recall=0.97, region="Telangana",
    absent_harmless=0.05, absent_dangerous=0.5,
)


def find_file(name_options, search_dirs):
    for d in search_dirs:
        for n in name_options:
            p = Path(d) / n
            if p.exists():
                return p
    return None


def support_dirs(data_dir: Path):
    """Where to look for manifests, config and plan tables (dataset zip or repo)."""
    data_dir = Path(data_dir)
    return [data_dir / "manifests", data_dir / "code", data_dir / "plans", data_dir,
            ROOT / "manifests", ROOT / "config", ROOT / "plans", ROOT]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def discover_classes(data_dir: Path) -> list[str]:
    d = Path(data_dir) / "train"
    if not d.is_dir():
        raise SystemExit(f"{d} not found. Run build_splits.py --materialize first.")
    names = sorted(p.name for p in d.iterdir() if p.is_dir() and any(
        f.suffix.lower() in IMG_EXTS for f in p.iterdir()))
    if not names:
        raise SystemExit(f"No class folders with images under {d}.")
    return names


def list_split(data_dir: Path, split: str, class_names, limit_per_class=None, seed=0):
    paths, labels, unknown = [], [], []
    root = Path(data_dir) / split
    if not root.is_dir():
        return paths, np.array([], dtype=np.int64), unknown
    idx = {c: i for i, c in enumerate(class_names)}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(str(f) for f in d.iterdir() if f.suffix.lower() in IMG_EXTS)
        if d.name not in idx:
            if files:
                unknown.append((d.name, len(files)))
            continue
        if limit_per_class:
            random.Random(seed).shuffle(files)
            files = sorted(files[:limit_per_class])
        paths += files
        labels += [idx[d.name]] * len(files)
    return paths, np.array(labels, dtype=np.int64), unknown


class ImageList:
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        try:
            with Image.open(self.paths[i]) as im:
                img = im.convert("RGB")
        except Exception as e:  # a broken file should not kill a 6-hour run
            print(f"[warn] cannot read {self.paths[i]}: {e}", flush=True)
            img = Image.new("RGB", (256, 256))
        for attempt in range(3):   # random augmentations can fail on odd images; draw again
            try:
                return self.transform(img), int(self.labels[i])
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"[warn] augmentation failed on {self.paths[i]}: {e}", flush=True)


class PhonePhotoAug:
    """Run 3: make training photos look more like quick phone shots (Telangana test photos
    are often at night, with flash, blurred or small). Applied to the PIL image before
    timm's crop/RandAugment."""

    def __init__(self, p_jitter=0.5, p_gray=0.08, p_blur=0.15, p_lowres=0.2, p_dark=0.1):
        from torchvision import transforms as tv
        self.jitter = tv.ColorJitter(0.35, 0.35, 0.25, 0.03)
        self.p = (p_jitter, p_gray, p_blur, p_lowres, p_dark)

    def __call__(self, img):
        from PIL import ImageEnhance, ImageFilter, ImageOps
        pj, pg, pb, pl, pd = self.p
        if random.random() < pj:
            img = self.jitter(img)
        if random.random() < pd:   # dark photo, or night photo lit by flash
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.35, 0.7))
        if random.random() < pg:
            img = ImageOps.grayscale(img).convert("RGB")
        if random.random() < pb:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.6, 2.0)))
        if random.random() < pl:   # small or distant snake: lose detail, then upscale again
            w, h = img.size
            f = random.uniform(0.2, 0.5)
            img = img.resize((max(int(w * f), 32), max(int(h * f), 32))).resize((w, h))
        return img


def make_transforms(model, img_size, train: bool, photo_aug: bool = False):
    from timm.data import create_transform, resolve_model_data_config
    cfg = getattr(model, "data_cfg", None) or resolve_model_data_config(model)
    if train:
        t = create_transform(input_size=(3, img_size, img_size), is_training=True,
                                scale=(0.35, 1.0), ratio=(0.75, 1.333), hflip=0.5, vflip=0.0,
                                auto_augment="rand-m9-mstd0.5", re_prob=0.1,
                                interpolation="bicubic", mean=cfg["mean"], std=cfg["std"])
        if photo_aug:
            from torchvision import transforms as tv
            t = tv.Compose([PhonePhotoAug(), t])
        return t
    return create_transform(input_size=(3, img_size, img_size), is_training=False, crop_pct=1.0,
                            interpolation="bicubic", mean=cfg["mean"], std=cfg["std"])


def parse_boost(spec: str, class_names) -> np.ndarray:
    """'naja_naja=2,ptyas_mucosa=1.5' -> per-class multipliers (unknown names are reported, not fatal)."""
    b = np.ones(len(class_names))
    for part in filter(None, (x.strip() for x in (spec or "").split(","))):
        name, _, val = part.partition("=")
        if name.strip() in class_names:
            b[class_names.index(name.strip())] = float(val)
        else:
            print(f"[warn] class_boost: no class {name.strip()!r}")
    return b


def make_loader(paths, labels, transform, batch_size, workers, train=False, sampling_power=0.5, seed=0,
                class_boost=None):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    ds = ImageList(paths, labels, transform)
    sampler = None
    if train and sampling_power > 0:
        counts = np.bincount(labels)
        cw = 1.0 / np.maximum(counts, 1) ** sampling_power
        if class_boost is not None:
            cw = cw * class_boost[: len(cw)]
        w = cw[labels]
        g = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(labels),
                                        replacement=True, generator=g)
    return DataLoader(ds, batch_size=batch_size, shuffle=(train and sampler is None), sampler=sampler,
                      num_workers=workers, pin_memory=True, drop_last=train,
                      persistent_workers=False)


# ---------------------------------------------------------------------------
# Model and loss
# ---------------------------------------------------------------------------

class FocalLoss:
    """Softmax focal loss (Lin et al. 2017) with optional label smoothing."""

    def __init__(self, gamma=2.0, smoothing=0.0):
        self.gamma, self.smoothing = gamma, smoothing

    def __call__(self, logits, target, weight=None):
        import torch
        import torch.nn.functional as F
        logp = F.log_softmax(logits.float(), dim=-1)
        n = logits.shape[-1]
        with torch.no_grad():
            dist = torch.full_like(logp, self.smoothing / max(n - 1, 1))
            dist.scatter_(1, target[:, None], 1.0 - self.smoothing)
        ce = -(dist * logp).sum(-1)
        pt = logp.gather(1, target[:, None]).squeeze(1).exp()
        loss = (1 - pt) ** self.gamma * ce
        return (loss * weight).sum() / weight.sum() if weight is not None else loss.mean()


def is_openclip(backbone: str) -> bool:
    return backbone.startswith(("hf-hub:", "openclip:"))


def _openclip_classes():
    import torch

    class OpenClipClassifier(torch.nn.Module):
        """open_clip image tower + linear head on the L2-normalised embedding.

        The text tower is only used once, to start the head from the species names
        (zero-shot weights), and is then dropped.
        """

        def __init__(self, visual, embed_dim, num_classes, data_cfg):
            super().__init__()
            self.visual = visual
            self.head = torch.nn.Linear(embed_dim, num_classes)
            self.data_cfg = data_cfg

        def get_classifier(self):
            return self.head

        def set_grad_checkpointing(self, enable=True):
            if hasattr(self.visual, "set_grad_checkpointing"):
                self.visual.set_grad_checkpointing(enable)

        def forward(self, x):
            f = self.visual(x)
            return self.head(torch.nn.functional.normalize(f.float(), dim=-1).to(f.dtype))

    return OpenClipClassifier


def class_prompt(ci: dict) -> str:
    """Text used to start the head of one class from the CLIP text tower."""
    special = {
        "not_a_snake": "a photo of a lizard, worm, eel, rope or other thing that is not a snake.",
        "other_harmless_snake": "a photo of a non-venomous snake.",
        "other_dangerous_snake": "a photo of a venomous snake.",
        "other_mild_snake": "a photo of a rear-fanged snake.",
    }
    if ci["name"] in special:
        return special[ci["name"]]
    if ci.get("species"):
        return f"a photo of {ci['species']}."
    return f"a photo of {ci['name'].replace('_', ' ')}."


def build_openclip(backbone, num_classes, pretrained=True, img_size=224, class_info=None):
    import torch
    import open_clip
    name = backbone[len("openclip:"):] if backbone.startswith("openclip:") else backbone
    tag = None
    if name.startswith("hf-hub:") is False and ":" in name:   # openclip:ViT-B-32:laion2b_s34b_b79k
        name, tag = name.split(":", 1)
    kw = {}
    if img_size and img_size != 224:
        kw["force_image_size"] = img_size   # position embeddings are resized from the 224 weights
    if name.startswith("hf-hub:"):
        clip = open_clip.create_model(name, load_weights=pretrained, **kw)
    else:
        clip = open_clip.create_model(name, pretrained=tag if pretrained else None, **kw)
    cfg = getattr(clip.visual, "preprocess_cfg", None) or {}
    data_cfg = {"mean": tuple(cfg.get("mean", open_clip.OPENAI_DATASET_MEAN)),
                "std": tuple(cfg.get("std", open_clip.OPENAI_DATASET_STD))}
    embed_dim = clip.visual.output_dim
    model = _openclip_classes()(clip.visual, embed_dim, num_classes, data_cfg)
    torch.nn.init.zeros_(model.head.bias)
    if pretrained and class_info is not None:
        tok = open_clip.get_tokenizer(name)
        with torch.no_grad():
            t = clip.encode_text(tok([class_prompt(ci) for ci in class_info]))
            t = torch.nn.functional.normalize(t.float(), dim=-1)
            scale = float(min(clip.logit_scale.exp().item(), 50.0))
            model.head.weight.copy_(t * scale)
        print(f"[model] head started from {num_classes} text prompts (zero-shot weights, scale {scale:.0f}), "
              f"e.g. '{class_prompt(class_info[0])}'")
    else:
        torch.nn.init.normal_(model.head.weight, std=0.01)
    del clip   # drops the text tower
    return model


def build_model(backbone, num_classes, pretrained=True, drop_path=0.2, img_size=224, class_info=None):
    if is_openclip(backbone):
        return build_openclip(backbone, num_classes, pretrained, img_size, class_info)
    import timm
    kw = dict(pretrained=pretrained, num_classes=num_classes, drop_path_rate=drop_path)
    if any(k in backbone for k in ("vit", "eva", "deit", "beit")):
        kw["dynamic_img_size"] = True   # lets a ViT train at the lower warm-up resolution too
    return timm.create_model(backbone, **kw)


LAYER_RE = __import__("re").compile(r"(?:^|\.)(?:blocks|resblocks|stages|layers)\.(\d+)\.")
EMBED_HINTS = ("patch_embed", "pos_embed", "cls_token", "conv1", "class_embedding", "positional_embedding",
               "ln_pre", "stem")


def layer_id(name: str, n_layers: int) -> int:
    """0 = embeddings, 1..n_layers = blocks, n_layers + 1 = final norm/projection."""
    m = LAYER_RE.search(name)
    if m:
        return int(m.group(1)) + 1
    if any(h in name for h in EMBED_HINTS):
        return 0
    return n_layers + 1


def param_groups(model, lr, head_lr, wd, layer_decay=1.0):
    """AdamW groups: head at head_lr; backbone at lr, scaled by layer_decay per block from the top."""
    head = {id(p) for p in model.get_classifier().parameters()}
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    ids = [int(m.group(1)) for n, _ in named if (m := LAYER_RE.search(n))]
    n_layers = (max(ids) + 1) if ids else 0
    groups = {}
    for n, p in named:
        no = p.ndim <= 1
        if id(p) in head:
            key, g_lr = ("head", "no" if no else "decay"), head_lr
        else:
            lid = layer_id(n, n_layers)
            key, g_lr = (f"layer{lid}", "no" if no else "decay"), lr * layer_decay ** (n_layers + 1 - lid)
        g = groups.setdefault(key, {"params": [], "lr": g_lr, "weight_decay": 0.0 if no else wd})
        g["params"].append(p)
    return list(groups.values())


def group_nll(logits, target, group_of_class, weight=None):
    """Auxiliary loss on the risk group (dangerous / harmless+mild / not a snake):
    -log of the summed probability of the true group. Pushes probability mass to
    the right group even when the species is wrong."""
    import torch
    logp = torch.log_softmax(logits.float(), -1)
    out = []
    for g in range(int(group_of_class.max().item()) + 1):
        m = group_of_class == g
        out.append(torch.logsumexp(logp[:, m], -1) if m.any() else torch.full_like(logp[:, 0], -1e4))
    glogp = torch.stack(out, -1)
    nll = -glogp.gather(1, group_of_class[target][:, None]).squeeze(1)
    return (nll * weight).sum() / weight.sum() if weight is not None else nll.mean()


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def predict(model, loader, device, tta=1, amp=True):
    """Softmax probabilities. tta: 1 = image, 2 = + horizontal flip."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(x).float()
                if tta >= 2:
                    logits = logits + model(torch.flip(x, dims=[3])).float()
                    logits = logits / 2
            out.append(torch.softmax(logits, -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def macro_recall(y, probs):
    pred = probs.argmax(1)
    r = [(pred[y == c] == c).mean() for c in np.unique(y)]
    return float(np.mean(r)) if r else float("nan")


def eval_fingerprint(data_dir: Path) -> str:
    p = find_file(["eval_frozen.csv"], [Path(data_dir) / "manifests", ROOT / "manifests"])
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p else "unknown"


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def setup(a):
    """Classes, class info, split listings, location weights."""
    sd = support_dirs(a.data_dir)
    class_names = discover_classes(a.data_dir)
    class_table = a.class_table or find_file(["classes.csv"], sd)
    config_path = a.config or find_file(["dataset.yaml"], sd)
    venom_csv = a.venom_csv or find_file(["venom_risk.csv"], sd)
    presence_csv = a.presence_csv or find_file(["presence_by_state.csv"], sd)
    info = se.build_class_info(class_names, venom_csv, class_table, config_path, a.unknown_risk)
    print(f"[classes] {len(class_names)} from {Path(a.data_dir) / 'train'}")
    print(f"[sources] class table: {class_table}  config: {config_path}\n"
          f"          venom risk: {venom_csv}  presence: {presence_csv}")
    for k in se.RISKS:
        names = [i["name"] for i in info if i["risk"] == k]
        print(f"  {k:<12}{len(names):>3}  {', '.join(names[:12])}{' ...' if len(names) > 12 else ''}")
    print("  Big Four classes: " + (", ".join(i["name"] for i in info if i["big_four"]) or "NONE FOUND"))

    lists = {}
    for s in SPLITS:
        lim = a.limit_per_class if (a.limit_per_class and s == "train") else (
            a.limit_per_class // 2 if a.limit_per_class else None)
        paths, labels, unknown = list_split(a.data_dir, s, class_names, lim, a.seed)
        lists[s] = (paths, labels)
        counts = np.bincount(labels, minlength=len(class_names)) if len(labels) else np.zeros(len(class_names), int)
        print(f"[data] {s:<14}{len(paths):>7} images, {int((counts > 0).sum())} classes")
        if unknown:
            print(f"  [warn] {s}: folders not in train (skipped): {unknown}")

    weights, prior_report = None, None
    if a.region and a.region.lower() != "none":
        if presence_csv:
            weights, prior_report = se.location_weights(info, presence_csv, a.region,
                                                        a.absent_harmless, a.absent_dangerous)
            print(f"[prior] {a.region}: " + "; ".join(f"{k} {len(v)}" for k, v in prior_report.items()
                                                    if isinstance(v, list)))
            dk = [k for k in prior_report if k.startswith("absent_dangerous")][0]
            if prior_report[dk]:
                print(f"  dangerous species with no {a.region} record, kept at x{a.absent_dangerous}: "
                      + ", ".join(prior_report[dk]))
        else:
            print("[prior] presence_by_state.csv not found: no location prior")
    return class_names, info, lists, weights, prior_report


def evaluate_run(model, a, device, info, lists, weights, run_dir):
    """Pick thresholds on val, score all eval splits, write metrics."""
    m0 = unwrap(model)
    tf = make_transforms(m0, a.img_size, train=False)
    probs, ys = {}, {}
    for s in ("val", "test", "test_external"):
        paths, labels = lists[s]
        if not paths:
            continue
        loader = make_loader(paths, labels, tf, a.batch_size * 2, a.workers)
        t0 = time.time()
        probs[s], ys[s] = predict(model, loader, device, a.tta), labels
        print(f"[predict] {s}: {len(paths)} images in {time.time() - t0:.0f}s (TTA {a.tta})")
    if "val" not in probs:
        raise SystemExit("No val images.")

    T_cal = 1.0
    if getattr(a, "calibrate", False):
        T_cal = se.fit_temperature(ys["val"], probs["val"])
        probs = {s: se.temperature_scale(p, T_cal) for s, p in probs.items()}
        print(f"[calibration] temperature {T_cal:.2f} (fitted on val; applied to every split before thresholds)")

    t = se.pick_danger_threshold(ys["val"], probs["val"], info, a.danger_recall)
    c = se.pick_cant_tell(ys["val"], probs["val"], info, t, a.cant_tell_recall)
    print(f"\n[thresholds] dangerous if P(dangerous) >= {t:.3f} (val, {a.danger_recall:.0%} caught by this alone); "
          f"can't tell if the top non-dangerous group is below {c:.2f} (val, {a.cant_tell_recall:.0%} with can't tell)")

    topk = (a.topk_k, a.topk_min) if getattr(a, "topk_k", 0) else None
    if topk:
        c = se.pick_cant_tell(ys["val"], probs["val"], info, t, a.cant_tell_recall, topk)
        print(f"[top-k rule] also dangerous if a dangerous species is in the top {a.topk_k} with p >= {a.topk_min}; "
              f"can't tell re-picked: below {c:.2f}")
    results = {"threshold_dangerous": t, "threshold_cant_tell": c, "temperature": T_cal,
               "topk_rule": list(topk) if topk else None}
    views = [("val", None), ("test", None), ("test_external", None)]
    if weights is not None:
        views += [("test_external", "species"), ("test_external", "full")]
    for s, mode in views:
        if s not in probs:
            continue
        key = s if mode is None else f"{s}+{a.region.lower()}_prior_{mode}"
        m = se.evaluate(ys[s], se.apply_prior(probs[s], weights if mode else None, info, mode or "species"), info, t, c,
                        topk=topk)
        if s != "val":
            ok, lines = se.gate_check(m)
            m["targets_met"] = ok
            print("\n" + se.format_report(key, m))
            print(f"Targets on {key}:\n" + "\n".join(lines) + ("\n  ALL MET" if ok else "\n  NOT MET"))
        else:
            print("\n" + se.format_report(key, m, max_rows=0))
        if s != "val":
            print(f"\nMost confused on {key} (true -> predicted, argmax species):")
            for d in se.top_confusions(m["confusion_matrix"], m["class_names"], info, k=15):
                cross = "" if d["true_risk"] == d["pred_risk"] else f"   [{d['true_risk']} -> {d['pred_risk']}]"
                print(f"  {d['true']:<30} -> {d['pred']:<30} {d['count']:>3} of {d['of']:<4}{cross}")
        results[key] = m
    if "test_external" in probs:
        p_ext = se.apply_prior(probs["test_external"], weights, info, "species") if weights is not None \
            else probs["test_external"]
        rows = se.tradeoff(ys["val"], probs["val"], ys["test_external"], p_ext, info)
        results["tradeoff_test_external"] = rows
        print("\nThreshold trade-off on test_external (thresholds picked on val for each setting):")
        print(f"  {'val danger':>10} {'+cant tell':>10} {'venom rec':>10} {'harmless rec':>13} {'cant tell':>10}")
        for r in rows:
            print(f"  {r['val_danger_recall']:>10.2f} {r['val_with_cant_tell']:>10.2f} {r['venomous_recall']:>10.3f} "
                  f"{r['harmless_recall']:>13.3f} {r['cant_tell_rate']:>10.3f}")
        rows = se.topk_tradeoff(ys["val"], probs["val"], ys["test_external"], p_ext, info, t, c,
                                ct_target=a.cant_tell_recall)
        results["topk_tradeoff_test_external"] = rows
        print(f"\nTop-k warning (SnakeCLEF style) on test_external, added to the main thresholds "
              f"(t={t:.3f}; can't tell re-picked on val per rule). Without it: see the report above.")
        print(f"  {'rule':<16} {'val venom':>9} {'val harmless':>12} {'venom rec':>10} {'w/o cant tell':>13} "
              f"{'harmless rec':>12} {'cant tell':>9}")
        for r in rows:
            print(f"  {r['rule']:<16} {r['val_venomous_recall']:>9.3f} {r['val_harmless_recall']:>12.3f} "
                  f"{r['venomous_recall']:>10.3f} {r['venomous_recall_without_cant_tell']:>13.3f} "
                  f"{r['harmless_recall']:>12.3f} {r['cant_tell_rate']:>9.3f}")
        write_misses(run_dir, lists["test_external"][0], ys["test_external"], p_ext, info, t, c, topk,
                     "test_external", a.region)
    if "test" in probs:
        write_misses(run_dir, lists["test"][0], ys["test"], probs["test"], info, t, c, topk, "test", None)
    np.savez_compressed(run_dir / "eval_probs.npz",
                        **{f"{s}_probs": p for s, p in probs.items()}, **{f"{s}_labels": y for s, y in ys.items()},
                        **{f"{s}_paths": np.array([str(Path(x).relative_to(a.data_dir)) if str(x).startswith(str(a.data_dir))
                                                   else str(x) for x in lists[s][0]]) for s in probs},
                        temperature=np.array(T_cal))
    for key, m in results.items():
        if isinstance(m, dict) and "confusion_matrix" in m:
            with open(run_dir / f"confusion_{key}.csv", "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["true\\pred"] + m["class_names"])
                for name, row in zip(m["class_names"], m["confusion_matrix"]):
                    wr.writerow([name] + row)
    return results


def write_misses(run_dir, paths, y, probs, info, t, c, topk, split, region, max_thumbs=150):
    """List the images worth a human look, and copy small versions of them.

    misses_<split>.csv: every dangerous snake not flagged (dangerous or can't tell),
    every Big Four photo given the wrong species, and every harmless snake flagged
    dangerous, with the top-3 classes. Thumbnails of the first two kinds go to
    missed_<split>/, so wrong labels in the test set can be spotted by eye.
    """
    from PIL import Image
    names = [i["name"] for i in info]
    calls = se.decide(probs, info, t, c, topk)
    g = se.group_probs(probs, info)
    tg = se.true_groups(y, info)
    pred = probs.argmax(1)
    top3 = np.argsort(-probs, 1)[:, :3]
    rows = []
    for i in range(len(y)):
        bf = info[y[i]]["big_four"] and pred[i] != y[i]
        missed = tg[i] == 0 and calls[i] not in (se.CALL_DANGEROUS, se.CALL_CANT_TELL)
        over = tg[i] == 1 and calls[i] == se.CALL_DANGEROUS
        if not (bf or missed or over):
            continue
        kind = "dangerous_missed" if missed else ("big_four_wrong_species" if bf else "harmless_called_dangerous")
        rows.append({"kind": kind, "path": paths[i], "true": names[y[i]], "call": se.CALL_NAMES[calls[i]],
                     "p_dangerous": round(float(g["dangerous"][i]), 3),
                     **{f"top{j + 1}": f"{names[k]} {probs[i, k]:.2f}" for j, k in enumerate(top3[i])}})
    order = {"dangerous_missed": 0, "big_four_wrong_species": 1, "harmless_called_dangerous": 2}
    rows.sort(key=lambda r: (order[r["kind"]], r["true"]))
    if not rows:
        return
    with open(run_dir / f"misses_{split}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    out = run_dir / f"missed_{split}"
    out.mkdir(exist_ok=True)
    n = 0
    for r in rows:
        if r["kind"] == "harmless_called_dangerous" or n >= max_thumbs:
            continue
        try:
            with Image.open(r["path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((400, 400))
                im.save(out / f"{n:03d}_{r['kind'][:6]}_{r['true']}__as_{r['top1'].split()[0]}.jpg", quality=85)
                n += 1
        except Exception as e:
            print(f"[warn] thumbnail {r['path']}: {e}")
    counts = {k: sum(r["kind"] == k for r in rows) for k in order}
    print(f"[misses] {split}: " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + f" -> misses_{split}.csv, {n} thumbnails in missed_{split}/")


def save_small_zip(run_dir: Path) -> Path:
    """Everything except the weights, so it downloads in seconds."""
    import zipfile
    out = run_dir.parent.parent / f"snakecheck_results_{run_dir.name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(run_dir.rglob("*")):
            if f.is_file() and f.suffix != ".pt":
                z.write(f, f.relative_to(run_dir.parent))
    print(f"[saved] {out} ({out.stat().st_size / 1e6:.1f} MB, results without weights)")
    return out


def train(a):
    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    print(f"[device] {device}, {n_gpu} GPU(s)" + (f": {torch.cuda.get_device_name(0)}" if n_gpu else ""))

    class_names, info, lists, weights, prior_report = setup(a)
    run_dir = Path(a.models_dir) / (a.run_name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)

    def card(extra=None):
        d = {
            "class_names": class_names, "class_info": info, "backbone": a.backbone, "img_size": a.img_size,
            "region": a.region, "location_weights": dict(zip(class_names, map(float, weights)))
            if weights is not None else None, "location_report": prior_report,
            "eval_manifest_sha": eval_fingerprint(a.data_dir),
            "train_counts": dict(zip(class_names, map(int, np.bincount(lists["train"][1], minlength=len(class_names))))),
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
            "decision_rule": "see scripts/species_eval.py: P(dangerous)>=t -> dangerous; else harmless_snake or "
                             "not_a_snake if its group prob >= c, else can't tell (treat as dangerous)",
        }
        d.update(extra or {})
        return d

    if a.eval_only:
        ckpt = torch.load(a.eval_only, map_location="cpu", weights_only=False)
        if ckpt["class_names"] != class_names:
            raise SystemExit("Class folders differ from the checkpoint's classes.")
        a.backbone, a.img_size = ckpt["backbone"], ckpt["img_size"]
        model = build_model(a.backbone, len(class_names), pretrained=False, img_size=a.img_size)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        model.to(device)
        if n_gpu > 1:
            model = torch.nn.DataParallel(model)
        results = evaluate_run(model, a, device, info, lists, weights, run_dir)
        (run_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
        save_small_zip(run_dir)
        return model, results, run_dir

    model = build_model(a.backbone, len(class_names), pretrained=not a.no_pretrained, drop_path=a.drop_path,
                        img_size=a.img_size, class_info=info if a.text_init else None)
    if a.grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
        print("[model] gradient checkpointing on (less GPU memory, about 25% slower)")
    model.to(device)
    if n_gpu > 1:
        model = torch.nn.DataParallel(model)
    m0 = unwrap(model)
    print(f"[model] {a.backbone}: {sum(p.numel() for p in m0.parameters()) / 1e6:.1f}M parameters")

    opt = torch.optim.AdamW(param_groups(m0, a.lr, a.head_lr, a.weight_decay, a.layer_decay))
    ema = None
    if a.ema_decay > 0:
        from timm.utils import ModelEmaV3
        ema = ModelEmaV3(m0, decay=a.ema_decay, use_warmup=True)
        print(f"[model] weight EMA, decay {a.ema_decay}")
    grp = {"dangerous": 0, "mild": 1, "harmless": 1, "not_a_snake": 2}
    group_of_class = torch.tensor([grp[i["risk"]] for i in info], device=device)
    sample_w_of_class = torch.tensor([a.danger_weight if i["risk"] == "dangerous" else 1.0 for i in info],
                                     device=device)
    boost = parse_boost(a.class_boost, class_names)
    if a.class_boost:
        print("[sampling] boosted: " + ", ".join(f"{class_names[i]} x{boost[i]:g}" for i in np.where(boost != 1)[0]))
    if a.danger_weight != 1:
        print(f"[loss] dangerous species weighted x{a.danger_weight:g}")
    t_start = time.time()
    paths, labels = lists["train"]
    steps_per_epoch = max(len(paths) // a.batch_size, 1)
    total, warm = a.epochs * steps_per_epoch, a.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = FocalLoss(a.focal_gamma, a.label_smoothing)

    val_paths, val_labels = lists["val"]
    best, bad, history, cur_res, train_loader, val_loader = -1.0, 0, [], None, None, None
    gstep = 0
    for epoch in range(1, a.epochs + 1):
        res = a.warm_img_size if (epoch <= a.warm_epochs and a.warm_img_size) else a.img_size
        if res != cur_res:
            cur_res = res
            train_loader = make_loader(paths, labels, make_transforms(m0, res, True, bool(a.photo_aug)), a.batch_size,
                                       a.workers, train=True, sampling_power=a.sampling_power, seed=a.seed,
                                       class_boost=boost)
            val_loader = make_loader(val_paths, val_labels, make_transforms(m0, res, False), a.batch_size * 2,
                                     a.workers)
            if epoch > 1:
                best, bad = -1.0, 0   # scores at a new resolution are not comparable; restart selection
            print(f"[epoch {epoch}] resolution {res}px")
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            sw = sample_w_of_class[y] if a.danger_weight != 1 else None
            loss = loss_fn(logits, y, sw)
            if a.group_loss > 0:
                loss = loss + a.group_loss * group_nll(logits, y, group_of_class, sw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            gstep += 1
            if ema is not None:
                ema.update(m0, step=gstep)
            tot, n = tot + loss.item() * len(y), n + len(y)
            if a.log_every and i % a.log_every == 0:
                print(f"  step {i}/{len(train_loader)} loss {loss.item():.4f} "
                      f"{n / (time.time() - t0):.0f} img/s", flush=True)
        vp = predict(model, val_loader, device, tta=1)
        vmr = macro_recall(val_labels, vp)
        vtop1 = float((vp.argmax(1) == val_labels).mean())
        use_ema, ema_vmr = False, float("nan")
        if ema is not None:
            ev = ema.module
            ev_run = torch.nn.DataParallel(ev) if n_gpu > 1 else ev
            ep = predict(ev_run, val_loader, device, tta=1)
            ema_vmr = macro_recall(val_labels, ep)
            if ema_vmr > vmr:
                use_ema, vmr, vtop1 = True, ema_vmr, float((ep.argmax(1) == val_labels).mean())
        row = {"epoch": epoch, "res": res, "train_loss": tot / max(n, 1), "val_macro_recall": vmr,
               "val_top1": vtop1, "val_macro_recall_ema": ema_vmr, "best_is_ema": use_ema,
               "lr": max(g["lr"] for g in opt.param_groups), "minutes": (time.time() - t0) / 60}
        history.append(row)
        print(f"[epoch {epoch}/{a.epochs}] loss {row['train_loss']:.4f}  val macro recall {vmr:.4f}"
              f"{' (EMA weights)' if use_ema else ''}  top-1 {vtop1:.4f}  ({row['minutes']:.1f} min)", flush=True)
        with open(run_dir / "history.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            wr.writeheader()
            wr.writerows(history)
        if vmr > best:
            best, bad = vmr, 0
            src = ema.module if use_ema else m0
            sd = {k: (v.half() if v.is_floating_point() else v) for k, v in src.state_dict().items()}
            torch.save({"state_dict": sd, "class_names": class_names, "backbone": a.backbone,
                        "img_size": a.img_size, "epoch": epoch, "val_macro_recall": vmr, "ema": use_ema},
                       run_dir / "best.pt")
            print(f"  saved best.pt (val macro recall {vmr:.4f}{', EMA' if use_ema else ''}, fp16)")
        else:
            bad += 1
            if res == a.img_size and bad >= a.patience:
                print(f"[early stop] no val gain for {a.patience} epochs")
                break
        hours = (time.time() - t_start) / 3600
        if a.max_hours and hours + 1.3 * row["minutes"] / 60 > a.max_hours:
            print(f"[time] {hours:.1f} h used; stopping before --max_hours {a.max_hours} so evaluation and saving finish")
            break

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    m0.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    print(f"\n[best] epoch {ckpt['epoch']}, val macro recall {ckpt['val_macro_recall']:.4f}")
    results = evaluate_run(model, a, device, info, lists, weights, run_dir)
    results["best_epoch"] = ckpt["epoch"]
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    (run_dir / "model_card.json").write_text(json.dumps(card({
        "threshold_dangerous": results["threshold_dangerous"],
        "threshold_cant_tell": results["threshold_cant_tell"],
        "best_epoch": ckpt["epoch"], "history": history}), indent=2, default=float))
    save_small_zip(run_dir)
    print(f"\n[done] {run_dir}: best.pt, model_card.json, metrics.json, history.csv, confusion_*.csv")
    return model, results, run_dir


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    D = DEFAULTS
    ap.add_argument("--data_dir", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--models_dir", type=Path, default=ROOT / "models")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--backbone", default=D["backbone"], help="any timm model name")
    ap.add_argument("--img_size", type=int, default=D["img_size"])
    ap.add_argument("--warm_img_size", type=int, default=D["warm_img_size"],
                    help="resolution for the first --warm_epochs (0 = always img_size)")
    ap.add_argument("--warm_epochs", type=int, default=D["warm_epochs"])
    ap.add_argument("--epochs", type=int, default=D["epochs"])
    ap.add_argument("--batch_size", type=int, default=D["batch_size"], help="total over all GPUs")
    ap.add_argument("--lr", type=float, default=D["lr"], help="backbone learning rate")
    ap.add_argument("--head_lr", type=float, default=D["head_lr"])
    ap.add_argument("--weight_decay", type=float, default=D["weight_decay"])
    ap.add_argument("--layer_decay", type=float, default=D["layer_decay"],
                    help="lr x this per block from the top (1 = off); protects pretrained early layers")
    ap.add_argument("--ema_decay", type=float, default=D["ema_decay"], help="weight EMA (0 = off)")
    ap.add_argument("--group_loss", type=float, default=D["group_loss"],
                    help="weight of the extra loss on the risk group (0 = off)")
    ap.add_argument("--text_init", type=int, default=int(D["text_init"]), choices=[0, 1],
                    help="open_clip backbones: start the head from the species names")
    ap.add_argument("--grad_checkpointing", type=int, default=int(D["grad_checkpointing"]), choices=[0, 1])
    ap.add_argument("--calibrate", type=int, default=int(D["calibrate"]), choices=[0, 1],
                    help="fit a temperature on val before picking thresholds")
    ap.add_argument("--danger_weight", type=float, default=D["danger_weight"],
                    help="loss weight for photos of dangerous species (1 = off)")
    ap.add_argument("--class_boost", default=D["class_boost"],
                    help="extra sampling per class, e.g. 'naja_naja=2,ptyas_mucosa=1.5' ('' = off)")
    ap.add_argument("--photo_aug", type=int, default=D["photo_aug"], choices=[0, 1],
                    help="phone-photo augmentation (colour, dark/grey, blur, low resolution)")
    ap.add_argument("--topk_k", type=int, default=D["topk_k"],
                    help="app rule: also say dangerous if a dangerous species is in the top k (0 = off; "
                         "every k is reported in the top-k table anyway)")
    ap.add_argument("--topk_min", type=float, default=D["topk_min"], help="min probability for the top-k rule")
    ap.add_argument("--max_hours", type=float, default=D["max_hours"],
                    help="stop training in time to evaluate and save (Kaggle sessions end at 12 h)")
    ap.add_argument("--preset", choices=["run3", "run2", "run1"], default="run3",
                    help="run2 / run1 = the settings of earlier species runs, for comparison")
    ap.add_argument("--warmup_epochs", type=int, default=D["warmup_epochs"])
    ap.add_argument("--focal_gamma", type=float, default=D["focal_gamma"])
    ap.add_argument("--label_smoothing", type=float, default=D["label_smoothing"])
    ap.add_argument("--sampling_power", type=float, default=D["sampling_power"],
                    help="0 = natural frequencies, 0.5 = square-root balanced, 1 = fully balanced")
    ap.add_argument("--drop_path", type=float, default=D["drop_path"])
    ap.add_argument("--patience", type=int, default=D["patience"])
    ap.add_argument("--tta", type=int, default=D["tta"], choices=[1, 2])
    ap.add_argument("--workers", type=int, default=D["workers"])
    ap.add_argument("--seed", type=int, default=D["seed"])
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--danger_recall", type=float, default=D["danger_recall"],
                    help="share of dangerous val images P(dangerous)>=t must catch")
    ap.add_argument("--cant_tell_recall", type=float, default=D["cant_tell_recall"],
                    help="dangerous recall on val once 'can't tell' counts as caught")
    ap.add_argument("--region", default=D["region"], help="state for the location prior, or 'none'")
    ap.add_argument("--absent_harmless", type=float, default=D["absent_harmless"])
    ap.add_argument("--absent_dangerous", type=float, default=D["absent_dangerous"])
    ap.add_argument("--class_table", type=Path, default=None, help="classes.csv (class,species,risk[,big_four])")
    ap.add_argument("--config", type=Path, default=None, help="dataset.yaml")
    ap.add_argument("--venom_csv", type=Path, default=None)
    ap.add_argument("--presence_csv", type=Path, default=None)
    ap.add_argument("--unknown_risk", choices=list(se.RISKS), default=None,
                    help="risk for classes found in no table (default: stop with an error)")
    ap.add_argument("--limit_per_class", type=int, default=None, help="quick check: cap images per class")
    ap.add_argument("--no_pretrained", action="store_true", help="offline smoke test")
    ap.add_argument("--eval_only", type=Path, default=None, help="score a saved best.pt instead of training")
    return ap.parse_args(argv)


def apply_preset(a, argv):
    """--preset run1 / run2 restores an earlier run's settings, except options given explicitly."""
    if a.preset == "run3":
        return a
    given = {x.split("=")[0].lstrip("-") for x in (argv if argv is not None else sys.argv[1:]) if x.startswith("--")}
    for k, v in (RUN1 if a.preset == "run1" else RUN2).items():
        if k not in given:
            setattr(a, k, v)
    return a


def main(argv=None):
    a = apply_preset(parse_args(argv), argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return train(a)


if __name__ == "__main__":
    main()
