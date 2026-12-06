# Split report

Generated 2026-12-06T08:51:48+00:00. Val/test are FROZEN.

| class | train | val | test | test_external | excluded |
|---|---|---|---|---|---|
| fowlea_piscator | 1253 | 61 | 61 | 108 | 346 |
| ptyas_mucosa | 1408 | 61 | 61 | 79 | 287 |
| naja_naja | 1385 | 91 | 91 | 66 | 557 |
| craspedocephalus_malabaricus | 952 | 61 | 61 | 0 | 220 |
| amphiesma_stolatum | 996 | 61 | 61 | 15 | 160 |
| daboia_russelii | 778 | 91 | 91 | 40 | 87 |
| coelognathus_helena | 637 | 55 | 45 | 11 | 150 |
| lycodon_aulicus | 836 | 61 | 61 | 2 | 242 |
| indotyphlops_braminus | 837 | 61 | 61 | 30 | 29 |
| craspedocephalus_gramineus | 629 | 61 | 61 | 5 | 61 |
| python_molurus | 692 | 61 | 61 | 19 | 40 |
| bungarus_caeruleus | 689 | 91 | 91 | 19 | 146 |
| dendrelaphis_tristis | 689 | 61 | 61 | 63 | 78 |
| echis_carinatus | 510 | 90 | 90 | 7 | 34 |
| oligodon_taeniolatus | 520 | 53 | 58 | 21 | 270 |
| hypnale_hypnale | 517 | 61 | 61 | 0 | 28 |
| eryx_conicus | 407 | 56 | 60 | 25 | 58 |
| ahaetulla_oxyrhynca | 485 | 61 | 61 | 39 | 20 |
| ahaetulla_borealis | 402 | 61 | 60 | 0 | 53 |
| lycodon_travancoricus | 402 | 61 | 61 | 0 | 11 |
| lycodon_fasciolatus | 300 | 22 | 28 | 12 | 151 |
| ahaetulla_farnsworthi | 278 | 35 | 29 | 0 | 17 |
| boiga_trigonata | 237 | 43 | 43 | 13 | 13 |
| rhabdophis_plumbicolor | 228 | 36 | 36 | 6 | 14 |
| oligodon_arnensis | 238 | 42 | 29 | 18 | 11 |
| sahyadriophis_beddomei | 271 | 45 | 45 | 0 | 5 |
| eryx_johnii | 209 | 38 | 38 | 5 | 19 |
| lycodon_striatus | 166 | 24 | 24 | 6 | 13 |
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
| ovophis_monticola | 51 | 11 | 11 | 0 | 1 |
| craspedocephalus_travancoricus | 52 | 5 | 8 | 0 | 5 |
| laticauda_colubrina | 40 | 8 | 9 | 0 | 1 |
| calliophis_melanurus | 24 | 4 | 3 | 2 | 5 |
| trimeresurus_septentrionalis | 47 | 9 | 7 | 0 | 2 |
| calliophis_bibroni | 28 | 5 | 5 | 0 | 0 |
| trimeresurus_salazar | 30 | 6 | 5 | 0 | 0 |
| other_harmless_snake | 1957 | 61 | 61 | 37 | 429 |
| other_dangerous_snake | 322 | 58 | 58 | 0 | 7 |
| not_a_snake | 1561 | 91 | 91 | 108 | 299 |
| **total** | 23350 | 2236 | 2224 | 759 | 4003 |

Observers per split: train 2957, val 393, test 379, test_external 178
Observer overlap between splits: 0 (checked)

Hard negatives (look-alike harmless snakes): train 1420, val 55, test 74, test_external 88
Largest single-observer share of train: fowlea_piscator 2.0%, ptyas_mucosa 1.8%, naja_naja 4.3%, craspedocephalus_malabaricus 2.6%, amphiesma_stolatum 2.5%, daboia_russelii 3.2%, coelognathus_helena 3.8%, lycodon_aulicus 3.0%, indotyphlops_braminus 3.0%, craspedocephalus_gramineus 4.0%, python_molurus 2.9%, bungarus_caeruleus 6.0%, dendrelaphis_tristis 3.6%, echis_carinatus 4.1%, oligodon_taeniolatus 3.1%, hypnale_hypnale 3.9%, eryx_conicus 4.4%, ahaetulla_oxyrhynca 5.2%, ahaetulla_borealis 6.2%, lycodon_travancoricus 5.0%, lycodon_fasciolatus 8.3%, ahaetulla_farnsworthi 9.0%, boiga_trigonata 7.2%, rhabdophis_plumbicolor 11.0%, oligodon_arnensis 10.5%, sahyadriophis_beddomei 9.2%, eryx_johnii 4.8%, lycodon_striatus 7.8%, hydrophis_schistosus 4.7%, boiga_forsteni 6.2%, oligodon_tillacki 5.2%, ahaetulla_malabarica 15.8%, dendrelaphis_chairecacos 4.6%, atretium_schistosum 18.1%, craspedocephalus_anamallensis 15.7%, boiga_nuchalis 4.1%, oligodon_russelius 9.8%, chrysopelea_ornata 9.9%, boiga_beddomei 10.0%, calliophis_nigrescens 9.1%, eryx_whitakeri 15.5%, craspedocephalus_macrolepis 7.8%, bungarus_fasciatus 10.3%, trimeresurus_erythrurus 19.2%, naja_kaouthia 14.5%, ophiophagus_hannah 14.3%, rhabdophis_helleri 16.9%, ophiophagus_kaalinga 11.8%, gloydius_himalayanus 24.1%, trimeresurus_andersonii 34.1%, ovophis_monticola 15.7%, craspedocephalus_travancoricus 17.3%, laticauda_colubrina 12.5%, calliophis_melanurus 16.7%, trimeresurus_septentrionalis 21.3%, calliophis_bibroni 25.0%, trimeresurus_salazar 13.3%, other_harmless_snake 1.3%, other_dangerous_snake 5.6%, not_a_snake 1.6%

Excluded: same observer/photo as frozen val (1645); same observer/photo as frozen test (1138); near duplicate (967); same observer/photo as frozen test_external (129); external photo shares observer/photo with main pool (90); duplicate photo with conflicting labels (34)
