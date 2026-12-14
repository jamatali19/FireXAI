# Controlled Ensemble & Floor-Rule Ablation (W2 / §5.6.1)

- Images evaluated: 1659
- Fire confidence gate: 0.3 | Context confidence: 0.3 | Match IoU: 0.5

| Strategy | Precision | Recall | F1 | mAP@0.5 | Fire AP@0.5 | Smoke AP@0.5 | TP | FP | FN | Bg FAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| combined_fire_smoke | 0.2862 | 0.1165 | 0.1656 | 0.0497 | 0.0775 | 0.0219 | 480 | 1197 | 3640 | 0.0000 |
| yolov10_fire_smoke | 0.5338 | 0.3447 | 0.4189 | 0.2415 | 0.3039 | 0.1792 | 1420 | 1240 | 2700 | 0.0000 |
| yolo11_firedetect | 0.6888 | 0.4728 | 0.5607 | 0.4139 | 0.3563 | 0.4716 | 1948 | 880 | 2172 | 0.0000 |
| SaadCustom_v2_Adam | 0.7440 | 0.6876 | 0.7147 | 0.6307 | 0.5457 | 0.7158 | 2833 | 975 | 1287 | 0.0000 |
| ensemble_naive_union | 0.5214 | 0.6922 | 0.5948 | 0.5207 | 0.4353 | 0.6062 | 2852 | 2618 | 1268 | 0.0000 |
| ensemble_flat_majority_2plus | 0.6972 | 0.5153 | 0.5926 | 0.4484 | 0.3639 | 0.5330 | 2123 | 922 | 1997 | 0.0000 |
| ensemble_floor_rule | 0.8246 | 0.3138 | 0.4546 | 0.2911 | 0.2239 | 0.3583 | 1293 | 275 | 2827 | 0.0000 |
| full_pipeline_guard_floor_veto | 0.8246 | 0.3126 | 0.4534 | 0.2898 | 0.2231 | 0.3566 | 1288 | 274 | 2832 | 0.0000 |
