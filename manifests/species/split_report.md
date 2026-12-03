# Split report

Generated 2026-12-03T14:35:55+00:00. Val/test are FROZEN.

| class | train | val | test | test_external | excluded |
|---|---|---|---|---|---|
| fowlea_piscator | 1098 | 61 | 61 | 108 | 301 |
| ptyas_mucosa | 1189 | 61 | 61 | 79 | 206 |
| naja_naja | 1069 | 91 | 91 | 66 | 169 |
| craspedocephalus_malabaricus | 955 | 61 | 61 | 0 | 217 |
| amphiesma_stolatum | 996 | 61 | 61 | 15 | 160 |
| daboia_russelii | 778 | 91 | 91 | 40 | 87 |
| coelognathus_helena | 639 | 55 | 45 | 11 | 148 |
| lycodon_aulicus | 757 | 61 | 61 | 2 | 68 |
| indotyphlops_braminus | 839 | 61 | 61 | 30 | 27 |
| craspedocephalus_gramineus | 629 | 61 | 61 | 5 | 61 |
| python_molurus | 692 | 61 | 61 | 19 | 40 |
| bungarus_caeruleus | 534 | 91 | 91 | 19 | 38 |
| dendrelaphis_tristis | 599 | 61 | 61 | 63 | 51 |
| echis_carinatus | 510 | 90 | 90 | 7 | 34 |
| oligodon_taeniolatus | 463 | 53 | 58 | 21 | 98 |
| hypnale_hypnale | 518 | 61 | 61 | 0 | 27 |
| eryx_conicus | 407 | 56 | 60 | 25 | 58 |
| ahaetulla_oxyrhynca | 485 | 61 | 61 | 39 | 20 |
| ahaetulla_borealis | 402 | 61 | 60 | 0 | 53 |
| lycodon_travancoricus | 402 | 61 | 61 | 0 | 11 |
| lycodon_fasciolatus | 258 | 22 | 28 | 12 | 34 |
| ahaetulla_farnsworthi | 282 | 35 | 29 | 0 | 13 |
| boiga_trigonata | 239 | 43 | 43 | 13 | 11 |
| rhabdophis_plumbicolor | 228 | 36 | 36 | 6 | 14 |
| oligodon_arnensis | 238 | 42 | 29 | 18 | 11 |
| sahyadriophis_beddomei | 273 | 45 | 45 | 0 | 3 |
| eryx_johnii | 209 | 38 | 38 | 5 | 19 |
| lycodon_striatus | 144 | 24 | 24 | 6 | 8 |
| hydrophis_schistosus | 150 | 24 | 24 | 0 | 4 |
| boiga_forsteni | 130 | 21 | 21 | 2 | 9 |
| oligodon_tillacki | 116 | 18 | 18 | 0 | 13 |
| ahaetulla_malabarica | 158 | 26 | 26 | 0 | 10 |
| dendrelaphis_chairecacos | 152 | 25 | 25 | 0 | 18 |
| atretium_schistosum | 138 | 23 | 17 | 1 | 6 |
| craspedocephalus_anamallensis | 134 | 22 | 22 | 0 | 5 |
| boiga_nuchalis | 146 | 22 | 22 | 0 | 18 |
| oligodon_russelius | 112 | 20 | 20 | 0 | 3 |
| chrysopelea_ornata | 81 | 16 | 16 | 0 | 7 |
| boiga_beddomei | 100 | 15 | 16 | 0 | 8 |
| calliophis_nigrescens | 110 | 19 | 19 | 0 | 5 |
| eryx_whitakeri | 116 | 21 | 21 | 0 | 1 |
| craspedocephalus_macrolepis | 128 | 13 | 18 | 0 | 4 |
| bungarus_fasciatus | 78 | 13 | 13 | 0 | 13 |
| trimeresurus_erythrurus | 78 | 15 | 15 | 0 | 0 |
| naja_kaouthia | 76 | 14 | 14 | 0 | 0 |
| ophiophagus_hannah | 70 | 5 | 8 | 0 | 1 |
| rhabdophis_helleri | 65 | 13 | 13 | 0 | 0 |
| ophiophagus_kaalinga | 51 | 8 | 8 | 0 | 9 |
| gloydius_himalayanus | 54 | 11 | 11 | 0 | 0 |
| trimeresurus_andersonii | 44 | 9 | 9 | 0 | 0 |
| ovophis_monticola | 52 | 11 | 11 | 0 | 0 |
| craspedocephalus_travancoricus | 52 | 5 | 8 | 0 | 5 |
| laticauda_colubrina | 40 | 8 | 9 | 0 | 1 |
| calliophis_melanurus | 24 | 4 | 3 | 2 | 5 |
| trimeresurus_septentrionalis | 49 | 9 | 7 | 0 | 0 |
| calliophis_bibroni | 28 | 5 | 5 | 0 | 0 |
| trimeresurus_salazar | 30 | 6 | 5 | 0 | 0 |
| other_harmless_snake | 1965 | 61 | 61 | 37 | 421 |
| other_dangerous_snake | 322 | 58 | 58 | 0 | 7 |
| not_a_snake | 1564 | 91 | 91 | 108 | 296 |
| **total** | 22245 | 2236 | 2224 | 759 | 2856 |

Observers per split: train 2915, val 393, test 379, test_external 178
Observer overlap between splits: 0 (checked)

Hard negatives (look-alike harmless snakes): train 1422, val 55, test 74, test_external 88
Largest single-observer share of train: fowlea_piscator 2.3%, ptyas_mucosa 2.1%, naja_naja 2.3%, craspedocephalus_malabaricus 2.6%, amphiesma_stolatum 2.5%, daboia_russelii 3.2%, coelognathus_helena 3.8%, lycodon_aulicus 3.3%, indotyphlops_braminus 3.0%, craspedocephalus_gramineus 4.0%, python_molurus 2.9%, bungarus_caeruleus 4.7%, dendrelaphis_tristis 4.2%, echis_carinatus 4.1%, oligodon_taeniolatus 2.4%, hypnale_hypnale 3.9%, eryx_conicus 4.4%, ahaetulla_oxyrhynca 5.2%, ahaetulla_borealis 6.2%, lycodon_travancoricus 5.0%, lycodon_fasciolatus 9.7%, ahaetulla_farnsworthi 8.9%, boiga_trigonata 7.1%, rhabdophis_plumbicolor 11.0%, oligodon_arnensis 10.5%, sahyadriophis_beddomei 9.2%, eryx_johnii 4.8%, lycodon_striatus 9.0%, hydrophis_schistosus 4.7%, boiga_forsteni 6.2%, oligodon_tillacki 5.2%, ahaetulla_malabarica 15.8%, dendrelaphis_chairecacos 4.6%, atretium_schistosum 18.1%, craspedocephalus_anamallensis 15.7%, boiga_nuchalis 4.1%, oligodon_russelius 9.8%, chrysopelea_ornata 9.9%, boiga_beddomei 10.0%, calliophis_nigrescens 9.1%, eryx_whitakeri 15.5%, craspedocephalus_macrolepis 7.8%, bungarus_fasciatus 10.3%, trimeresurus_erythrurus 19.2%, naja_kaouthia 14.5%, ophiophagus_hannah 14.3%, rhabdophis_helleri 16.9%, ophiophagus_kaalinga 11.8%, gloydius_himalayanus 24.1%, trimeresurus_andersonii 34.1%, ovophis_monticola 15.4%, craspedocephalus_travancoricus 17.3%, laticauda_colubrina 12.5%, calliophis_melanurus 16.7%, trimeresurus_septentrionalis 20.4%, calliophis_bibroni 25.0%, trimeresurus_salazar 13.3%, other_harmless_snake 1.3%, other_dangerous_snake 5.6%, not_a_snake 1.6%

Excluded: same observer/photo as frozen val (1426); same observer/photo as frozen test (938); near duplicate (250); same observer/photo as frozen test_external (117); external photo shares observer/photo with main pool (96); duplicate photo with conflicting labels (29)
