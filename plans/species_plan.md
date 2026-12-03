# SnakeCheck species plan (India)

Status: proposal, 2026-11-25. Nothing in training code or `data/` has changed.

The plan follows Bolon et al. 2022, *An artificial intelligence model to identify
snakes from across the world* (PLoS NTD 16(8): e0010647,
https://pmc.ncbi.nlm.nih.gov/articles/PMC9426939/). That model was a ViT from timm,
trained at 224 or 384 px on 772 species. It reached 96% top-1 species accuracy. It
looked up venom status from the species name instead of learning a venomous class.
A country-by-species presence mask from the Reptile Database gave the largest
single gain: species F1 rose 3.1 points (89.1 to 92.2), and the error rate fell by
a third. We copy the same recipe, limited to India, and make it small enough to run
on a phone.

## 1. Species and data (from iNaturalist, pulled 2026-11-25)

Source: iNaturalist API, Serpentes, research grade, wild, with photos, place = India
(6681), each state, Telangana (96902) and Andhra Pradesh (6810). Subspecies are
rolled up into their species. Files:

- `plans/india_species.csv`: one row per species. It holds research-grade
  observations and distinct observers for India, Telangana and AP, the number of
  states, venom risk, and the class decision.
- `plans/venom_risk.csv`: the venom lookup (section 2).
- `plans/presence_by_state.csv`: observations per species per state (section 3).
- `plans/scripts/`: scripts that rebuild all three files (about 15 minutes at 1 request/s).

Counts are observations, not photos. The pipeline keeps at most 2 photos per
observation, so usable photos come to about 1 to 1.5 times the observation count.

| | India | Telangana | Andhra Pradesh |
|---|---|---|---|
| Species with ≥1 research-grade obs | **287** | 37 | 54 |
| Research-grade observations | 37,554 | 913 | 1,561 |

**Cutoff.** A species gets its own class if it has **≥150 observations and ≥60
distinct observers in India**. That is enough for about 100 training observations
plus val and test of about 20 each, split by observer. Because missing a dangerous
snake costs more than missing a harmless one, a dangerous species gets its own
class at a lower bar: **≥40 observations and ≥20 observers** (`own_class_watch`).
Everything else is pooled by risk.

| Class group | Species | Obs |
|---|---|---|
| `own_class` | 42 | 31,344 |
| `own_class_watch` (dangerous, lower bar) | 15 | 1,207 |
| own classes total | **57** | 32,551 (87%) |
| `other_harmless_snake` (pooled) | 185 (harmless + mild) | 4,553 |
| `other_dangerous_snake` (pooled) | 45 | 450 |
| `not_a_snake` (existing) | n/a | existing class |

The model would have **60 output classes**. Pooling the rest by risk, instead of
one "other snake" class, keeps the risk sum in section 4 exact. The 45 pooled
dangerous species are mostly sea snakes, Northeast pit vipers and rare kraits,
each with fewer than 40 observations.

Every species with ≥3 Telangana observations already gets its own class, except
*Sibynophis subpunctatus*, *Grypotyphlops acutus*, *Lycodon flavicollis*,
*L. nympha*, *Platyceps bholanathi*, *P. plinii* and *Pseudoindotyphlops porrectus*.
All of these are harmless and fall into `other_harmless_snake`.

Telangana's Big Four: *Naja naja* 85 obs, *Daboia russelii* 57, *Bungarus
caeruleus* 29, *Echis carinatus* 10.

## 2. Venom-risk lookup

`venom_risk.csv` gives each species one of three app-level risks:

- **dangerous**: every Elapidae and Viperidae species, plus *Rhabdophis*. Bites
  can kill or disable, so they need hospital and antivenom.
- **mild**: rear-fanged colubrids (*Boiga*, *Ahaetulla*, *Chrysopelea*,
  *Psammophis*, homalopsids such as *Cerberus*). They cause local symptoms only.
  The app shows "mildly venomous, not dangerous".
- **harmless**: everything else.

The `who_category_india` column holds WHO Category 1 or 2:

- **Category 1**: *Naja naja*, *N. kaouthia*, *Bungarus caeruleus*, *Daboia
  russelii*, *Echis carinatus*, *Hypnale hypnale*.
- **Category 2**: *Ophiophagus* (both species), other *Naja*, all other *Bungarus*,
  pit vipers (*Trimeresurus*, *Craspedocephalus*, *Protobothrops*, *Ovophis*,
  *Gloydius*), *Macrovipera*, and sea snakes.

**Caveat: the WHO categories are not verified yet.** The source is the WHO SEARO
*Guidelines for the management of snakebites*, 2nd ed. (2016), annex by country.
The guideline page loaded, but the PDF host (iris.who.int) refuses automated
fetches, and the WHO antivenom database now redirects to the WHO homepage. The
categories therefore come from my reading of that annex, and some were assigned by
genus (noted per row). They need a manual check against the PDF before the app
shows them. The 3-level `venom_risk` the app uses does not depend on them: every
elapid and viper counts as dangerous either way.

Marked uncertain in the file:

- *Rhabdophis* (keelbacks, including *R. plumbicolor*, which has its own class and
  9 Telangana obs). It is rear-fanged and has no WHO category. *R. subminiatus*
  has caused severe bites elsewhere in Asia. I put it in "dangerous" to be safe.
- *Calliophis* and *Sinomicrurus* (coral snakes). Their venom is potent but very
  few bites are recorded. They count as dangerous with no WHO category.

## 3. Presence by state and how the app uses location

`presence_by_state.csv` holds observations per species per state for all 36
states and UTs. iNaturalist data is sparse, so a 0 often means "not recorded",
not "absent". For example, *Echis carinatus* has only 10 Telangana obs. Before the
file is used as a mask:

1. Add Reptile Database distribution text per species (that is what Bolon used)
   and mark a species present in a state if either source lists it.
2. Use the mask **asymmetrically**. Absent harmless species are down-weighted
   (×0.05). Absent dangerous species are only lightly down-weighted (×0.5) and
   never removed. A wrong mask must never hide a cobra.

Example: a Telangana mask keeps 27 of the 57 own classes from iNat alone. A mask
built from Telangana and its neighbours keeps 48. That is too loose, because
Karnataka and Maharashtra include the Western Ghats. A later version could use a
0.5° grid built from observation coordinates instead of states.

**In the app:**

- Location is optional and coarse.
- Choice 1: "approximate location" permission, mapped on the device to a state or
  grid cell using a bundled lookup table of a few hundred KB.
- Choice 2: the user picks their state once in settings. Default is Telangana for
  the first release.
- Without location, the app uses an India-wide prior.
- The prior is applied after the softmax: `p'(s) ∝ p(s)·w(s, region)`. The model
  is unchanged, and the table can be updated without retraining.
- Nothing leaves the phone.

## 4. Model plan

1. **Labels.** Each image's class is its species (subspecies rolled up) if the
   species has its own class. Otherwise it goes to the pooled class for its risk.
   The manifests already hold `taxon_id` and `taxon_name`, so no relabelling or
   download is needed for the 25 species already in `catalog.csv`. The 6
   current classes map exactly onto the new ones.
2. **Data.** Extend `config/dataset.yaml` so each own-class species has its own
   taxon entry with a cap of about 1,000 obs. Keep the observer limits (≤25 photos
   per observer per class).
   - Small fix: `Ahaetulla nasuta` has **0** Indian research-grade obs. iNat now
     splits it into *A. oxyrhynca*, *borealis*, *farnsworthi* and *malabarica*, so
     that config entry downloads nothing.
3. **Quick ceiling check (one day).** Run frozen BioCLIP 2 image embeddings plus a
   logistic-regression head on the current data. This shows how far species-level
   training can go before any fine-tuning.
4. **Teacher** (Kaggle, 2×T4). Fine-tune BioCLIP 2 (ViT-L/14, pretrained on the
   tree of life) or DINOv2 ViT-B/14:
   - Train at 224 px first, then a short phase at 336 to 384 px.
   - Use class-balanced sampling, focal loss, and the same 4-view TTA as Bolon.
   - This part runs in PyTorch (open_clip or timm), because these weights are not
     available in Keras.
   - At the end, write the teacher's softened logits for every train image to a
     file (`teacher_logits.npz`).
5. **Student (phone).** Train EfficientNetV2-B0, or MobileNetV3-Large as a
   fallback, at 288 to 320 px in the existing Keras notebook:
   - Loss: 0.5 × cross-entropy + 0.5 × KL to the stored teacher logits (T = 2).
   - Export INT8 TFLite, about 7 to 8 MB.
   - Keeping the student in Keras means storing the teacher logits is the only
     link between the two frameworks.
6. **Risk call.** P(dangerous) = Σ P(dangerous species) + P(`other_dangerous_snake`),
   after the location prior. P(mild) and P(harmless) are computed the same way.
   - Pick the threshold on frozen val so that dangerous recall is ≥0.97, then make
     harmless recall as high as possible at that threshold. Today harmless recall
     is 0.25.
   - The app always shows the risk first and the species name second, with
     confidence.
7. **"Can't tell."** The app answers "can't tell, treat it as dangerous" when any
   of these holds:
   - the top risk is below its threshold;
   - P(`not_a_snake`) is between 0.3 and 0.7;
   - the image fails a blur or brightness check.
   Thresholds are tuned on val and reported on test.

**Frozen val/test: reusable (checked).** All 1,452 frozen rows
(`manifests/eval_frozen.csv`) have `taxon_name`. They cover 18 snake species and
`not_a_snake`, and every one of the 18 gets its own class. So:

- The existing val, test and test_external sets work unchanged for the 6-class
  comparison. Sum the species predictions back into the old classes, and the
  result is directly comparable with the 0.65 macro recall.
- The same sets also give species-level scores for those 18 species.
- Per-species eval has a gap: frozen test holds as few as 1 *Python molurus* and 2
  *Amphiesma stolatum*. Most new species have no frozen eval at all.
- To fill the gap, add an **append-only frozen extension**:
  - Only newly downloaded images join it. Existing frozen rows never move.
  - Observers already assigned to a split stay in that split.
  - Report per-species scores only where n ≥ 20. For the watch-list species,
    report genus and risk scores only.

## 5. Risks and PRD changes

- **About 10 times less data than the paper.** India has 37.5k research-grade obs,
  against Bolon's 386k images. The 15 watch-list dangerous species have 45 to 148
  obs each and will be weak at the species level. That is acceptable only because
  the risk sum pools them.
- **Weakest species near Hyderabad:**
  - *Echis carinatus* has 10 Telangana obs, and test_external has only 7 photos.
    Its local recall will be noisy, so local photos should be added.
  - Possible mix-ups: kraits vs. *Lycodon* wolf snakes, *Boiga* vs. saw-scaled
    viper, juveniles, and night or torch photos.
  - *Bungarus fasciatus* has 1 Telangana obs.
- **Label noise and name changes on iNat.** The *Ahaetulla* split above is one
  example. Key everything on `taxon_id` and re-run `resolve` before each batch.
- **Pooled classes are mixed.** `other_harmless_snake` is 185 species that look
  nothing alike, which can hurt calibration. If so, split it by family.
- **Mask errors.** Location data is sparse, which is why dangerous species are
  only lightly down-weighted and never removed.
- **Teacher compute.** ViT-L at 384 px on a T4 is slow. Start with ViT-B or
  BioCLIP 2 at 224 px.
- **PRD changes:**
  - Optional coarse location permission, or a state picker. The app must still
    work without either. Add a privacy line: location stays on the phone.
  - The output changes from "venomous: yes/no" to a risk level plus species name
    and confidence, with "can't tell" always meaning "treat as dangerous".
  - The app shows the "mildly venomous" level.
  - The app grows by about 1 to 2 MB (labels, prior table, larger model).
  - The medical disclaimer stays: always go to hospital after a bite.
