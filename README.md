# SnakeCheck

SnakeCheck tells you from a photo whether a snake is venomous or not. The plan is a model that runs offline on a phone, then a mobile app built around it.

## Goal (from the PRD)

- Classify snake photos as venomous vs non-venomous (the PRD describes a binary classifier).
- Model: EfficientNetB0 transfer learning on iNaturalist photos.
- Deploy on-device as a TFLite model inside an Expo / React Native app. An optional FastAPI backend is allowed.
- Targets: venomous recall at least 0.90, ROC-AUC at least 0.92.

## What is in this repo

| File | What it does |
|---|---|
| `config/dataset.yaml` | The dataset definition: classes, species per class (including look-alike hard negatives), places per pool (India for training, Telangana held out for testing), licenses, caps and split settings. |
| `scripts/fetch_dataset.py` | Downloads iNaturalist photos in small named batches and logs every image in `manifests/catalog.csv`. Can restore the whole dataset from the catalog. |
| `scripts/add_local_images.py` | Adds photos from elsewhere (your own photos, SnakeCLEF, ropes and sticks for `not_a_snake`), by default into the external test set. |
| `scripts/build_splits.py` | Removes near-duplicate photos, splits by observer, freezes val/test in `manifests/eval_frozen.csv`, and can write `split/class/` folders. |
| `scripts/zip_dataset.py` | Zips the split folders, manifests and training code into one file to upload to Kaggle (or Colab). |
| `scripts/train.py` | Species-level training in PyTorch + timm/open_clip (run 2 default: BioCLIP 2 ViT-L/14 at 224 px with the head started from the species names, layer-wise lr decay, weight EMA, a risk-group loss and val temperature calibration; `--preset run1`/`run2` give earlier runs' settings; run 3 adds dangerous-photo loss weight, per-class oversampling, phone-photo augmentation, the top-k warning rule and a misses list). 2 GPUs, class-balanced sampling. Classes are the folders in `train/` (about 60). Picks the best epoch by val macro recall, picks the dangerous and "can't tell" thresholds on val, then scores test and test_external (Telangana, with and without the location prior) once. |
| `scripts/analyze_run.py` | Which species a finished run mixes up, from its `metrics.json` or `snakecheck_run.zip`, plus the threshold trade-off table. |
| `scripts/species_eval.py` | Class risk lookup, Telangana location prior, the decision rule (dangerous / harmless / not a snake / can't tell) and all metrics: macro recall, top-1/3, venomous and harmless recall, Big Four species recall, and the old 6-class view for comparing with run 1. |
| `plans/` | `species_plan.md` (the 60-class plan), `venom_risk.csv` (risk per species), `presence_by_state.csv` (iNaturalist records per species per state, used for the location prior), `india_species.csv`. |
| `scripts/snake_eval.py` | Evaluation for the old 6-class Keras model (kept for reference). |
| `SnakeCheck_Training.ipynb` | Kaggle notebook. It gets `train.py` from GitHub (or from the dataset zip if internet is off), checks every class has a known risk before training, trains, and shows the results. |
| `tests/test_data_pipeline.py` | Offline tests of the data pipeline against a fake iNaturalist. |

## Building the dataset

The last dataset had three problems: it was lost, the split leaked (train,
val and test came from the same source, so the scores were too good), and one
big pull of extra data made the model worse with no way to tell which images
did it. The pipeline below is built around those.

**What it guarantees**

- **Nothing is lost.** `manifests/` is committed. It lists every image with its
  URL, observation, observer, license and hashes, so `fetch_dataset.py restore`
  rebuilds the exact same dataset on any machine.
- **No leaks.** All photos by one observer, and all near-duplicate photos
  (perceptual hash), go to the same split. The script stops with an error if
  any observer, observation or duplicate group shows up in two splits.
- **A real local test.** `test` is India photos from observers the model never
  saw. `test_external` is Telangana, the area around Hyderabad where the app
  will be used, which is left out of training completely, plus any photos you
  add yourself. Neither is used for training or tuning; tune thresholds on
  `val` only.
- **Frozen evaluation.** After `--freeze`, val, test and test_external never
  change. New batches only go to train, and new photos from an observer who is
  already in val or test are kept out of training.
- **Small, tracked increments.** Each download is a named batch with a per-class
  limit, and classes have caps so they grow together. Train with and without a
  batch (`--train-batches`) and keep it only if val gets better.
- **Balance against the old failure.** About two thirds of `non_venomous` is
  look-alikes (rat snakes, keelbacks, wolf snakes, sand boas, cat snakes,
  kukri snakes), since rat snakes being called cobras was the main error.
  No observer can give more than 25 photos to one class, and at most 2 photos
  are taken per observation.
- **`not_a_snake`.** Lizards, worms, caecilians and eels from iNaturalist, plus
  your own ropes, hoses and sticks, so the app can say "not a snake / unsure".

**How to run it** (on your own computer; iNaturalist is blocked from the cloud
sessions)

```bash
pip install -r requirements-data.txt

# 1. Look up taxon and country ids once (writes manifests/taxa_resolved.json)
python scripts/fetch_dataset.py resolve

# 2. Smoke test: a few images per class, then look at data/images/
python scripts/fetch_dataset.py add --batch smoke --per-class 5
python scripts/fetch_dataset.py status

# 3. First real batch (rest of India), then the Telangana test pool
python scripts/fetch_dataset.py add --batch b001 --per-class 600
python scripts/fetch_dataset.py add --batch t001 --pool external_test --per-class 150

# 4. Preview the split, then freeze val/test once the counts look right
python scripts/build_splits.py
python scripts/build_splits.py --freeze
git add manifests && git commit -m "Freeze eval set"

# 5. Make folders for training and zip them for Kaggle
python scripts/build_splits.py --materialize data/splits
python scripts/zip_dataset.py

# Later: grow in small steps, one batch at a time
python scripts/fetch_dataset.py add --batch b002 --per-class 300
python scripts/build_splits.py --materialize data/splits
git add manifests && git commit -m "Add batch b002"
```

Downloads go at about one request per second, as iNaturalist asks, so a
600-per-class batch takes roughly an hour. You can stop and rerun `add` with
the same batch name; it continues where it stopped.

Your own photos (one folder per class and photographer):

```bash
python scripts/add_local_images.py --dir path/to/ropes --class not_a_snake \
    --observer me --batch local001
python scripts/build_splits.py --extend-external
```

`manifests/split_report.md` shows counts per class and split, observers per
split, hard negatives, the biggest single-observer share, and why images were
excluded. Run the tests with `python -m pytest tests -q`.

## Training

The model names the species (about 60 classes: one per common Indian species,
plus `other_harmless_snake`, `other_dangerous_snake` and `not_a_snake`), and
venom risk is looked up from the species, as in Bolon et al. 2022. See
`plans/species_plan.md`.

**On Kaggle** (the notebook is `SnakeCheck_Training.ipynb` in this repo):

1. On your computer, after downloading the data:
   `python scripts/build_splits.py --materialize data/splits`, then
   `python scripts/zip_dataset.py`.
2. On kaggle.com: **Datasets > New Dataset** (or **New Version** of the existing
   one), upload `data/snakecheck_data.zip`, keep it private. Kaggle unzips it.
3. **Code > New Notebook > File > Import Notebook**, pick
   `SnakeCheck_Training.ipynb` (download it from GitHub first).
4. Right panel: **Add Input** > your dataset, **Settings > Accelerator > GPU T4 x2**,
   and **Internet on** (for the pretrained weights and the code).
5. Optional: set `QUICK_CHECK = True` and **Run All** once (about 10 minutes).
6. **Save Version > Save & Run All (Commit)**. A full run takes about 3 to 5 hours
   and keeps going if you close the tab. Download `snakecheck_run.zip` from the
   version's **Output** tab.

**Locally**: `pip install -r requirements-train.txt`, then
`python scripts/train.py --data_dir data/splits`. A quick check on CPU:
`python scripts/train.py --preset run1 --backbone resnet18 --no_pretrained --img_size 96 --epochs 2 --warm_epochs 1 --limit_per_class 10`.

**How a photo is judged** (`scripts/species_eval.py`):

1. Optional location prior. Species with no record in the state are
   down-weighted (harmless x0.05, dangerous only x0.5, never removed). By default
   it only re-ranks species inside a risk group, so the dangerous call is not changed.
2. P(dangerous) = sum of the dangerous classes. "Dangerous" if it is above a
   threshold picked on val to catch 95% of dangerous snakes.
3. Otherwise "harmless snake" or "not a snake", but only if that group is
   likely enough; if not, "can't tell, treat it as dangerous". That threshold is
   picked on val so that 97% of dangerous snakes end up as dangerous or can't tell.

**Targets** (on test and test_external): venomous recall >= 0.95 (can't tell
counts as caught), each Big Four species recall >= 0.80, harmless snake recall
>= 0.85. Every run saves `best.pt`, `model_card.json` (classes, risks,
thresholds, prior weights), `metrics.json`, `history.csv` and confusion matrices.

## Status

The original dataset (about 11,800 images) is lost. The new data pipeline is in place (see above); the data still has to be downloaded.

**Latest: species run 3 (Dec 6, BioCLIP 2, 60 classes).** India test passes every target (venomous recall 0.978, harmless 0.909, Big Four 0.86 to 0.93, macro 0.783). Telangana does not yet: venomous 0.938 (target 0.95), krait 0.63 (n=19); harmless 0.866, cobra 0.82, Russell's viper and saw-scaled viper 1.0 pass. Full table and verdict: [`results/run3/RESULTS.md`](results/run3/RESULTS.md).

Results from the old 6-class Keras run, from the notebook outputs (leaky split, optimistic):

- Macro F1 0.917, ROC-AUC 0.991, accuracy 0.91.
- All four venomous classes passed their 0.90 recall gate.
- Non-venomous recall was 0.82 raw and 0.854 after threshold tuning, against a 0.92 gate. The gate check failed, so the TFLite export was never run.

## To do

- [x] Leak-free, reproducible data pipeline with a frozen eval set.
- [ ] Download the dataset and freeze the eval set.
- [x] `train.py` and the notebook train on the frozen splits and report on `test` and `test_external`.
- [ ] Train and evaluate on the new held-out test sets. The old notebook evaluated on the full dataset (and used it as validation data during training), so the old numbers are optimistic.
- [x] Threshold now picked on val to catch at least 95% of venomous snakes (sum of the venomous class probabilities).
- [x] `requirements-train.txt` for local training (`requirements-data.txt` covers the data scripts).
- [x] Species-level training (about 60 classes, ConvNeXt-Base at 384 px, focal loss, location prior, can't tell).
- [x] Species run 1 on Kaggle (ConvNeXt-B 384): Telangana macro recall 0.736, venomous recall 0.986, harmless recall 0.60, Bungarus 0.68, Naja 0.77. Targets not met.
- [x] Species run 2 (BioCLIP 2): India test met all targets (macro recall 0.804); Telangana venomous recall 0.931 and Bungarus 0.53-0.58 failed. Best epoch 6.
- [ ] Species run 3 (12 epochs, dangerous photos weighted x2, cobra/krait and look-alikes oversampled, phone-photo augmentation, top-k warning rule scored, misses list) and check Telangana.
- [ ] Phone model (distilled from the big one) and the app: on hold.
