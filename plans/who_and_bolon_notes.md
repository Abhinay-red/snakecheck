# WHO category check and Bolon notebook notes

Checked 2026-12-03.

## 1. WHO categories

Source: WHO SEARO, *Guidelines for the management of snakebites*, 2nd ed. (2016),
section 4.7, India box. Read from the copy at
https://medbox.org/index.php/dl/5e148832db60a2044c2d1c04 (WHO's own host blocks
automated downloads). The text was compared with `venom_risk.csv` by script.

WHO's India list:

- **Category 1:** *Bungarus caeruleus, Naja kaouthia, N. naja, Daboia russelii,
  Echis carinatus, Hypnale hypnale*
- **Category 2:** *Bungarus fasciatus, B. niger, B. sindanus, B. walli, Naja oxiana,
  N. sagittifera, Ophiophagus hannah, Trimeresurus albolabris, T. erythrurus,
  T. purpureomaculatus, Craspedocephalus malabaricus, C. gramineus, Macrovipera lebetina*

Result for our 57 classes:

- All 6 Category 1 species match.
- 5 of our 16 Category 2 species match: *B. fasciatus, O. hannah, T. erythrurus,
  C. malabaricus, C. gramineus*.
- No species WHO lists for India is missing a category or marked harmless in our file.
  *T. albolabris, T. purpureomaculatus* and *M. lebetina* are not in our 287 species under those names.
- The 2 *Rhabdophis* and 3 *Calliophis* classes have no WHO India category in our file or in WHO's list.
- **11 species are Category 2 in our file but not on WHO's India list:**

| Species | What the 2016 document says |
|---|---|
| *Ophiophagus kaalinga* | Newer name. WHO lists *O. hannah* for south India, the region this species occupies |
| *Craspedocephalus anamallensis* | Not named. My reading: separated from *C. malabaricus* after 2016 |
| *Craspedocephalus travancoricus* | Not named. My reading: separated from *C. malabaricus* after 2016 |
| *Craspedocephalus macrolepis* | Not on the list, but named in the text as important in the hills of Tamil Nadu and Kerala |
| *Hydrophis schistosus* | Not on the India list. Named as an important sea snake for the region |
| *Laticauda colubrina* | Not on the India list. Named as an important sea snake for the region |
| *Gloydius himalayanus* | Not on the India list. Listed for Nepal |
| *Ovophis monticola* | Not on the India list. Listed for Nepal (and another country in the region) |
| *Trimeresurus septentrionalis* | Not on the India list. Listed for Nepal and one other country |
| *Trimeresurus andersonii* | Not named |
| *Trimeresurus salazar* | Not named (described in 2020) |

32 pooled species have the same issue (genus-level guesses, mostly sea snakes and
pit vipers). None of this changes the app's risk level: all of them are elapids or
vipers and stay "dangerous". `venom_risk.csv` is unchanged. Suggested fix: clear
`who_category_india` for these rows and put "not listed by WHO 2016 for India" in the notes.

## 2. Bolon 2022 notebooks (github.com/picekl/PlosNTD-GlobalSnakeID)

The repository has no licence file, so the code is not ours to copy. The project
context says non-commercial. Use the ideas and write our own code.

- **Model:** timm `vit_large_patch16_384`, ImageNet weights, new linear head, 384 px, 772 classes.
- **Stage 1:** 50 epochs, cross-entropy, SGD lr 0.01 momentum 0.9, ReduceLROnPlateau
  (factor 0.9, patience 1). Batch 4 with 64 accumulation steps.
- **Stage 2 (fine-tune):** 20 epochs from stage 1, focal loss gamma 2 with no class
  weights, SGD with OneCycleLR max lr 0.01. It trains on all the data, validation included.
- **Bug to avoid:** their focal loss averages the cross-entropy over the batch first, so it
  scales whole batches, not hard images. Ours should use `reduction="none"`.
- **Bug to avoid:** the optimizer steps on `(i - 1) % steps == 0`, and leftover gradients at
  the end of an epoch are dropped. The comment says batch x steps should be 64; the code gives 256.
- **Augmentation:** RandomResizedCrop scale 0.7-1.0, horizontal and vertical flip 0.5,
  shift/scale/rotate (0.0625, 0.25, 45 degrees) p 0.75, JPEG quality 50-100, light blur,
  brightness/contrast p 0.3, hue/saturation p 0.2. No mixup, cutmix or class-balanced sampling.
- **Test-time augmentation:** the notebook averages the softmax of 3 views (plain resize,
  pad + 1.2x centre crop, pad + 1.5x centre crop). Our plan says 4 views; the notebook has 3.
  Their README table shows macro F1 88.8 to 89.1 by species.
- **Presence mask:** hard 0/1 species-by-country table multiplied onto the averaged softmax.
  Unknown places skip the mask. Not renormalised, only argmax is used.
- **Other priors tried:** country and continent frequency weighting from training counts,
  divided by class priors, alone and with the mask.
- **For us:** keep the augmentation, focal gamma 2 (fixed), and the 3-view average for the
  teacher. Keep our soft mask (x0.05 harmless, x0.5 dangerous), because theirs can remove a
  dangerous species completely.
