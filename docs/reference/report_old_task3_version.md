# Vision-only truck blind-spot monitoring: results

Data: nuScenes v1.0-mini (10 scenes), dev/test split by scene. The sample is small; read the numbers with their sample sizes. Training masks are approximated from 3D boxes.

Member 2 tables use simulated masks: see outputs/member2/RESULTS.md.

## a3_fsm_vs_markov

| split | group | model | frames | accuracy | macro_f1 | flicker_per_min | latency_frames | missed_events | false_alarms_per_min | matched | false_positives | misses | vehicle_instances | position_mae_m | zone_precision | zone_recall | zone_f1 | speed_mae_mps | ttc_mae_s | ttc_samples | ttc_lt3_precision | ttc_lt3_recall | id_switches | fragmentations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | all | markov | 968 | 0.916 | 0.811 | 5.579 | 2.0 | 15 | 0.248 | 492 | 572 | 1451 | 167 | 1.254 | 0.468 | 0.362 | 0.408 | 1.699 | 5.589 | 2 | 0.0 | nan | 92 | 75 |
| dev | all | rule_fsm | 968 | 0.874 | 0.609 | 9.669 | 0.727 | 6 | 2.479 | 492 | 572 | 1451 | 167 | 1.254 | 0.468 | 0.362 | 0.408 | 1.699 | 5.589 | 2 | 0.0 | nan | 92 | 75 |
| test | all | markov | 648 | 0.778 | 0.545 | 11.918 | 4.0 | 11 | 0.931 | 300 | 506 | 1454 | 178 | 1.23 | 0.308 | 0.218 | 0.255 | 2.316 | nan | 0 | 0.0 | nan | 45 | 25 |
| test | all | rule_fsm | 648 | 0.769 | 0.53 | 15.642 | 1.125 | 5 | 4.097 | 300 | 506 | 1454 | 178 | 1.23 | 0.308 | 0.218 | 0.255 | 2.316 | nan | 0 | 0.0 | nan | 45 | 25 |

## a4_vs_keypoint_dev

| predictor | frames | positives | precision | recall | f1 |
|---|---|---|---|---|---|
| detector_pipeline | 514 | 90 | 0.933 | 0.778 | 0.848 |
| keypoint_baseline | 514 | 90 | 0.128 | 0.467 | 0.201 |
| always_positive | 514 | 90 | 0.175 | 1.0 | 0.298 |

## a4_vs_keypoint_test

| predictor | frames | positives | precision | recall | f1 |
|---|---|---|---|---|---|
| detector_pipeline | 342 | 76 | 0.75 | 0.434 | 0.55 |
| keypoint_baseline | 342 | 76 | 0.227 | 0.803 | 0.354 |
| always_positive | 342 | 76 | 0.222 | 1.0 | 0.364 |

## a5_oracle_vs_detector

| input | split | matched | false_positives | misses | vehicle_instances | position_mae_m | zone_precision | zone_recall | zone_f1 | speed_mae_mps | ttc_mae_s | ttc_samples | ttc_lt3_precision | ttc_lt3_recall | id_switches | fragmentations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| detector | dev | 492 | 572 | 1451 | 167 | 1.254 | 0.468 | 0.362 | 0.408 | 1.699 | 5.589 | 2 | 0.0 | nan | 92 | 75 |
| detector | test | 300 | 506 | 1454 | 178 | 1.23 | 0.308 | 0.218 | 0.255 | 2.316 | nan | 0 | 0.0 | nan | 45 | 25 |
| oracle_boxes | dev | 663 | 876 | 1280 | 167 | 1.076 | 0.262 | 0.223 | 0.241 | 1.324 | 0.578 | 3 | 0.045 | 0.5 | 77 | 61 |
| oracle_boxes | test | 532 | 797 | 1222 | 178 | 1.06 | 0.367 | 0.364 | 0.365 | 2.123 | nan | 0 | 0.0 | nan | 50 | 20 |

## confusion_markov_dev

| gt \ predicted | CLEAR | MONITOR | WARNING | CRITICAL |
|---|---|---|---|---|
| CLEAR | 744 | 11 | 1 | 0 |
| MONITOR | 21 | 65 | 4 | 0 |
| WARNING | 27 | 17 | 78 | 0 |
| CRITICAL | 0 | 0 | 0 | 0 |

## confusion_markov_test

| gt \ predicted | CLEAR | MONITOR | WARNING | CRITICAL |
|---|---|---|---|---|
| CLEAR | 448 | 32 | 8 | 0 |
| MONITOR | 53 | 43 | 1 | 0 |
| WARNING | 31 | 19 | 13 | 0 |
| CRITICAL | 0 | 0 | 0 | 0 |

## confusion_rule_fsm_dev

| gt \ predicted | CLEAR | MONITOR | WARNING | CRITICAL |
|---|---|---|---|---|
| CLEAR | 751 | 2 | 1 | 2 |
| MONITOR | 40 | 7 | 30 | 13 |
| WARNING | 26 | 0 | 88 | 8 |
| CRITICAL | 0 | 0 | 0 | 0 |

## confusion_rule_fsm_test

| gt \ predicted | CLEAR | MONITOR | WARNING | CRITICAL |
|---|---|---|---|---|
| CLEAR | 456 | 10 | 13 | 9 |
| MONITOR | 58 | 18 | 14 | 7 |
| WARNING | 32 | 1 | 24 | 6 |
| CRITICAL | 0 | 0 | 0 | 0 |

## detector_coco_uncustomised_dev_summary

| model | scenes | objects | TP | FP | precision | recall |
|---|---|---|---|---|---|---|
| coco_uncustomised_dev | scene-0061 scene-0553 scene-0796 scene-0916 scene-1077 scene-1100 | 2788 | 1142 | 996 | 0.534 | 0.41 |

## detector_coco_uncustomised_test_summary

| model | scenes | objects | TP | FP | precision | recall |
|---|---|---|---|---|---|---|
| coco_uncustomised_test | scene-0103 scene-0655 scene-0757 scene-1094 | 2211 | 931 | 772 | 0.547 | 0.421 |

## detector_coco_uncustomised_val_summary

| model | scenes | objects | TP | FP | precision | recall |
|---|---|---|---|---|---|---|
| coco_uncustomised_val | scene-0553 | 279 | 173 | 235 | 0.424 | 0.62 |

## detector_finetuned_dev_summary

| model | scenes | objects | TP | FP | precision | recall |
|---|---|---|---|---|---|---|
| finetuned_dev | scene-0061 scene-0553 scene-0796 scene-0916 scene-1077 scene-1100 | 2788 | 1627 | 338 | 0.828 | 0.584 |

## detector_finetuned_test_summary

| model | scenes | objects | TP | FP | precision | recall |
|---|---|---|---|---|---|---|
| finetuned_test | scene-0103 scene-0655 scene-0757 scene-1094 | 2211 | 1108 | 402 | 0.734 | 0.501 |

## detector_finetuned_val_summary

| model | scenes | objects | TP | FP | precision | recall |
|---|---|---|---|---|---|---|
| finetuned_val | scene-0553 | 279 | 178 | 118 | 0.601 | 0.638 |

## inference_time

| device | median_ms | images |
|---|---|---|
| cpu | 205.5 | 20 |
| 0 | 22.1 | 20 |

## metrics_by_range

| split | range_m | matched | false_positives | misses | vehicle_instances | position_mae_m | zone_precision | zone_recall | zone_f1 | speed_mae_mps | ttc_mae_s | ttc_samples | ttc_lt3_precision | ttc_lt3_recall | id_switches | fragmentations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | 0-10 | 162 | 113 | 223 | 46 | 1.337 | 0.468 | 0.362 | 0.408 | 1.707 | 5.589 | 2 | 0.0 | nan | 24 | 11 |
| dev | 10-20 | 218 | 281 | 516 | 134 | 1.161 | nan | nan | nan | 2.086 | nan | 0 | nan | nan | 32 | 27 |
| dev | 20-30 | 112 | 178 | 712 | 136 | 1.317 | nan | nan | nan | 1.099 | nan | 0 | nan | nan | 10 | 9 |
| test | 0-10 | 128 | 118 | 166 | 62 | 1.07 | 0.308 | 0.22 | 0.257 | 4.644 | nan | 0 | 0.0 | nan | 14 | 3 |
| test | 10-20 | 147 | 283 | 462 | 119 | 1.34 | nan | 0.0 | nan | 1.266 | nan | 0 | 0.0 | nan | 10 | 5 |
| test | 20-30 | 25 | 105 | 826 | 140 | 1.396 | nan | nan | nan | 2.163 | nan | 0 | nan | nan | 0 | 2 |

## recall_by_condition_coco_uncustomised_dev

| condition | recall | objects |
|---|---|---|
| day | 0.436 | 2245 |
| night | 0.3 | 543 |

## recall_by_condition_coco_uncustomised_test

| condition | recall | objects |
|---|---|---|
| day | 0.464 | 1843 |
| night | 0.207 | 368 |

## recall_by_condition_coco_uncustomised_val

| condition | recall | objects |
|---|---|---|
| day | 0.62 | 279 |

## recall_by_condition_finetuned_dev

| condition | recall | objects |
|---|---|---|
| day | 0.531 | 2245 |
| night | 0.801 | 543 |

## recall_by_condition_finetuned_test

| condition | recall | objects |
|---|---|---|
| day | 0.526 | 1843 |
| night | 0.378 | 368 |

## recall_by_condition_finetuned_val

| condition | recall | objects |
|---|---|---|
| day | 0.638 | 279 |

## recall_by_range_coco_uncustomised_dev

| range | recall | objects |
|---|---|---|
| 0-10 | 0.636 | 385 |
| 10-20 | 0.437 | 734 |
| 20-30 | 0.414 | 824 |
| 30+ | 0.278 | 845 |

## recall_by_range_coco_uncustomised_test

| range | recall | objects |
|---|---|---|
| 0-10 | 0.68 | 294 |
| 10-20 | 0.545 | 609 |
| 20-30 | 0.35 | 851 |
| 30+ | 0.221 | 457 |

## recall_by_range_coco_uncustomised_val

| range | recall | objects |
|---|---|---|
| 0-10 | 0.667 | 123 |
| 10-20 | 0.8 | 5 |
| 20-30 | 0.723 | 47 |
| 30+ | 0.51 | 104 |

## recall_by_range_finetuned_dev

| range | recall | objects |
|---|---|---|
| 0-10 | 0.769 | 385 |
| 10-20 | 0.725 | 734 |
| 20-30 | 0.612 | 824 |
| 30+ | 0.349 | 845 |

## recall_by_range_finetuned_test

| range | recall | objects |
|---|---|---|
| 0-10 | 0.772 | 294 |
| 10-20 | 0.649 | 609 |
| 20-30 | 0.474 | 851 |
| 30+ | 0.182 | 457 |

## recall_by_range_finetuned_val

| range | recall | objects |
|---|---|---|
| 0-10 | 0.65 | 123 |
| 10-20 | 0.6 | 5 |
| 20-30 | 0.851 | 47 |
| 30+ | 0.529 | 104 |

## recall_by_truncated_coco_uncustomised_dev

| truncated | recall | objects |
|---|---|---|
| False | 0.393 | 1820 |
| True | 0.441 | 968 |

## recall_by_truncated_coco_uncustomised_test

| truncated | recall | objects |
|---|---|---|
| False | 0.432 | 1365 |
| True | 0.403 | 846 |

## recall_by_truncated_coco_uncustomised_val

| truncated | recall | objects |
|---|---|---|
| False | 0.588 | 131 |
| True | 0.649 | 148 |

## recall_by_truncated_finetuned_dev

| truncated | recall | objects |
|---|---|---|
| False | 0.577 | 1820 |
| True | 0.596 | 968 |

## recall_by_truncated_finetuned_test

| truncated | recall | objects |
|---|---|---|
| False | 0.518 | 1365 |
| True | 0.474 | 846 |

## recall_by_truncated_finetuned_val

| truncated | recall | objects |
|---|---|---|
| False | 0.626 | 131 |
| True | 0.649 | 148 |

## tracking_dev

| source | matcher | gate_m | noise | id_switches | tracked | total | speed_samples | speed_mae_raw | speed_mae_kalman |
|---|---|---|---|---|---|---|---|---|---|
| gt | BEV Hungarian | 2.0 | by range | 27 | 1559 | 1943 | 1253 | 0.15 | 0.19 |
| detector | BEV Hungarian | 2.0 | by range | 250 | 905 | 1390 | 536 | 1.72 | 1.39 |
| detector | BEV Hungarian | 2.0 | constant 1.88 | 237 | 901 | 1390 | 516 | 1.74 | 1.4 |
| gt | BEV Hungarian | 3.0 | by range | 32 | 1564 | 1943 | 1260 | 0.18 | 0.23 |
| detector | BEV Hungarian | 3.0 | by range | 227 | 982 | 1390 | 671 | 2.36 | 1.85 |
| detector | BEV Hungarian | 3.0 | constant 1.88 | 229 | 981 | 1390 | 675 | 2.39 | 1.87 |
| gt | BEV Hungarian | 5.0 | by range | 36 | 1568 | 1943 | 1271 | 0.27 | 0.33 |
| detector | BEV Hungarian | 5.0 | by range | 196 | 1049 | 1390 | 808 | 3.11 | 2.35 |
| detector | BEV Hungarian | 5.0 | constant 1.88 | 193 | 1045 | 1390 | 803 | 3.15 | 2.41 |
| detector | ByteTrack | nan | by range | 217 | 744 | 1390 | 642 | 5.89 | 5.08 |
| oracle | BEV Hungarian | 3.0 | by range | 157 | 1539 | 1990 | 1165 | 2.01 | 1.67 |

## tracking_test

| source | matcher | gate_m | noise | id_switches | tracked | total | speed_samples | speed_mae_raw | speed_mae_kalman |
|---|---|---|---|---|---|---|---|---|---|
| gt | BEV Hungarian | 2.0 | by range | 2 | 1418 | 1754 | 1105 | 0.12 | 0.15 |
| detector | BEV Hungarian | 2.0 | by range | 147 | 636 | 1007 | 353 | 2.56 | 2.2 |
| detector | BEV Hungarian | 2.0 | constant 1.74 | 153 | 631 | 1007 | 335 | 2.65 | 2.28 |
| gt | BEV Hungarian | 3.0 | by range | 8 | 1419 | 1754 | 1106 | 0.17 | 0.2 |
| detector | BEV Hungarian | 3.0 | by range | 135 | 695 | 1007 | 453 | 2.99 | 2.38 |
| detector | BEV Hungarian | 3.0 | constant 1.74 | 135 | 689 | 1007 | 442 | 3.07 | 2.48 |
| gt | BEV Hungarian | 5.0 | by range | 8 | 1420 | 1754 | 1109 | 0.19 | 0.22 |
| detector | BEV Hungarian | 5.0 | by range | 160 | 752 | 1007 | 559 | 3.87 | 3.07 |
| detector | BEV Hungarian | 5.0 | constant 1.74 | 135 | 742 | 1007 | 532 | 3.59 | 2.68 |
| detector | ByteTrack | nan | by range | 192 | 444 | 1007 | 368 | 7.8 | 7.22 |
| oracle | BEV Hungarian | 3.0 | by range | 193 | 1329 | 1721 | 990 | 2.63 | 2.22 |

## warning_dwell_tuning_dev

| k_up | m_down | frames | accuracy | macro_f1 | flicker_per_min | latency_frames | missed_events | false_alarms_per_min |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 968 | 0.916 | 0.811 | 5.579 | 2.0 | 15 | 0.248 |
| 1 | 2 | 968 | 0.907 | 0.796 | 3.967 | 2.0 | 15 | 0.248 |
| 1 | 3 | 968 | 0.896 | 0.78 | 3.719 | 2.0 | 15 | 0.248 |
| 2 | 1 | 968 | 0.909 | 0.802 | 3.099 | 3.0 | 15 | 0.124 |
| 2 | 2 | 968 | 0.904 | 0.795 | 2.603 | 3.0 | 15 | 0.124 |
| 2 | 3 | 968 | 0.899 | 0.79 | 2.479 | 3.0 | 15 | 0.124 |
| 3 | 1 | 968 | 0.9 | 0.782 | 2.355 | 4.0 | 15 | 0.124 |
| 3 | 2 | 968 | 0.898 | 0.785 | 2.107 | 4.0 | 15 | 0.124 |
| 3 | 3 | 968 | 0.895 | 0.783 | 1.983 | 4.0 | 15 | 0.124 |

## Main metrics (all scenes of each split)

| split | dev | dev.1 | test | test.1 |
|---|---|---|---|---|
| model | markov | rule_fsm | markov | rule_fsm |
| frames | 968.0 | 968.0 | 648.0 | 648.0 |
| accuracy | 0.9163223140495868 | 0.8739669421487604 | 0.7777777777777778 | 0.7685185185185185 |
| macro_f1 | 0.8108661444982731 | 0.6088559721151195 | 0.5448585018649693 | 0.5295928409030313 |
| flicker_per_min | 5.578512396694216 | 9.669421487603309 | 11.91806331471136 | 15.64245810055866 |
| latency_frames | 2.0 | 0.7272727272727273 | 4.0 | 1.125 |
| missed_events | 15.0 | 6.0 | 11.0 | 5.0 |
| false_alarms_per_min | 0.2479338842975207 | 2.4793388429752072 | 0.9310986964618252 | 4.09683426443203 |
| matched | 492.0 | 492.0 | 300.0 | 300.0 |
| false_positives | 572.0 | 572.0 | 506.0 | 506.0 |
| misses | 1451.0 | 1451.0 | 1454.0 | 1454.0 |
| vehicle_instances | 167.0 | 167.0 | 178.0 | 178.0 |
| position_mae_m | 1.2543044270288528 | 1.2543044270288528 | 1.2295348495066272 | 1.2295348495066272 |
| zone_precision | 0.4676616915422885 | 0.4676616915422885 | 0.3076923076923077 | 0.3076923076923077 |
| zone_recall | 0.3615384615384615 | 0.3615384615384615 | 0.2181818181818181 | 0.2181818181818181 |
| zone_f1 | 0.4078091106290672 | 0.4078091106290672 | 0.2553191489361702 | 0.2553191489361702 |
| speed_mae_mps | 1.699382638813247 | 1.699382638813247 | 2.3164620275624106 | 2.3164620275624106 |
| ttc_mae_s | 5.588749284327231 | 5.588749284327231 | nan | nan |
| ttc_samples | 2.0 | 2.0 | 0.0 | 0.0 |
| ttc_lt3_precision | 0.0 | 0.0 | 0.0 | 0.0 |
| ttc_lt3_recall | nan | nan | nan | nan |
| id_switches | 92.0 | 92.0 | 45.0 | 45.0 |
| fragmentations | 75.0 | 75.0 | 25.0 | 25.0 |