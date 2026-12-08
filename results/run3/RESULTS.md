# Run 3 results (checkpoint 20261206_053533)

Kaggle, 2x T4, BioCLIP 2 backbone at 224 px, `--preset run3` (12 epochs, cobra/krait and look-alike class boost, danger weight 2, phone-photo augmentation). 60 classes trained. Best epoch 9 of 12 (val macro recall 0.768), about 13.3 minutes per epoch.

Thresholds were picked on val: dangerous if P(dangerous) >= 0.193, "can't tell" below 0.89 confidence, temperature 0.8. "Can't tell" counts as caught for venomous recall.

## Against the targets

| Metric | Target | India test (2,224 imgs, 60 cls) | Telangana test_external (759 imgs, 27 cls) |
|---|---|---|---|
| Venomous recall | >= 0.95 | **0.978** PASS | **0.938** FAIL (136 of 145) |
| Harmless snake recall | >= 0.85 | **0.909** PASS | **0.866** PASS |
| Cobra (Naja naja) recall | >= 0.80 | 0.857 PASS (n=91) | 0.818 PASS (n=66) |
| Krait (Bungarus caeruleus) recall | >= 0.80 | 0.879 PASS (n=91) | **0.632** FAIL (n=19) |
| Russell's viper (Daboia russelii) | >= 0.80 | 0.912 PASS (n=91) | 1.000 PASS (n=40) |
| Saw-scaled viper (Echis carinatus) | >= 0.80 | 0.933 PASS (n=90) | 1.000 PASS (n=7) |
| Macro recall (species) | | 0.783 | 0.842 (0.855 with Telangana prior) |
| Top-1 / top-3 | | 0.833 / 0.953 | 0.848 / 0.953 (0.863 / 0.959 with prior) |
| Can't-tell rate | | 2.8% | 4.1% |
| ROC-AUC dangerous vs harmless | | 0.993 | 0.980 |

The krait is called dangerous or "can't tell" in 17 of 19 Telangana photos (0.895), so the 0.632 is mostly kraits named as the wrong dangerous species, not called safe.

## Compared with run 2

| Metric | Run 2 | Run 3 |
|---|---|---|
| India test macro recall | 0.804 | 0.783 |
| Telangana macro recall (with prior) | 0.823 | 0.855 |
| Telangana venomous recall | 0.931 | 0.938 |
| Telangana harmless recall | 0.875 | 0.866 |
| Telangana krait recall | 0.579 | 0.632 |

## Verdict

Good enough on the India test, where every target passes. Not yet good enough on Telangana, the area the app is for: venomous recall is 0.938 against 0.95 (9 dangerous photos called harmless: 6 cobras, 2 kraits, 1 green pit viper) and krait recall is 0.632. Run 3 is a small step up from run 2 on Telangana, not a jump.

The Telangana krait and Echis numbers rest on 19 and 7 photos, so one photo moves them by 5 to 14 points.

Note: `topk_tradeoff_test_external` in `metrics.json` shows a "top-5 >= 0.05" warning rule giving Telangana venomous 0.952 and harmless 0.852 (both passing). That rule was found by looking at the Telangana results, so it would need confirming on fresh photos before it counts.

## Where it goes wrong

- Telangana dangerous missed: cobras called rat snake (Ptyas mucosa), Oligodon, Coelognathus helena; kraits called wolf snakes (Lycodon) or Fowlea piscator. See `misses_test_external.csv`.
- Weak classes on India test: Ahaetulla look-alikes (malabarica 0.23, farnsworthi 0.24, borealis 0.55), Craspedocephalus anamallensis 0.55 and travancoricus 0.50, Trimeresurus andersonii 0.11, Ophiophagus kaalinga 0.25, Naja kaouthia 0.57 (most have under 30 test photos).
- Telangana: other_harmless_snake 0.49, Lycodon fasciolatus 0.67, Boiga trigonata 0.69.

## Files

`metrics.json` (all numbers, per class, threshold trade-offs), `model_card.json` (classes, risks, thresholds), `history.csv` (per epoch), `confusion_*.csv`, `misses_*.csv` (every missed photo with its top 3). `eval_probs.npz` and the missed-photo thumbnails (2.4 MB) are kept out of the repo; they are in the run zip.
