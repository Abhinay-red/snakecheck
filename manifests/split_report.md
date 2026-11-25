# Split report

Generated 2026-11-25T10:57:36+00:00. Val/test are FROZEN.

| class | train | val | test | test_external | excluded |
|---|---|---|---|---|---|
| non_venomous | 2878 | 91 | 91 | 122 | 768 |
| cobra | 1080 | 91 | 91 | 66 | 153 |
| russells_viper | 781 | 91 | 91 | 40 | 73 |
| common_krait | 540 | 91 | 91 | 19 | 28 |
| sawscaled_viper | 514 | 90 | 90 | 7 | 24 |
| not_a_snake | 1566 | 91 | 91 | 108 | 294 |
| **total** | 7359 | 545 | 545 | 362 | 1340 |

Observers per split: train 1631, val 158, test 124, test_external 104
Observer overlap between splits: 0 (checked)

Hard negatives (look-alike harmless snakes): train 1447, val 55, test 74, test_external 88
Largest single-observer share of train: non_venomous 0.9%, cobra 2.3%, russells_viper 3.2%, common_krait 4.6%, sawscaled_viper 4.1%, not_a_snake 1.6%

Excluded: same observer/photo as frozen val (634); same observer/photo as frozen test (552); near duplicate (76); external photo shares observer/photo with main pool (51); same observer/photo as frozen test_external (24); duplicate photo with conflicting labels (3)
