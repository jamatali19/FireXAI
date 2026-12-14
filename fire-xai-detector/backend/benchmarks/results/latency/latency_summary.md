# Hardware-Normalised Latency Benchmark (W14 / §5.6.7)

## Hardware & Runtime Environment
- **Image:** `synthetic_640x480_textured.jpg` (640x480)
- **OS:** Windows 11
- **CPU:** Intel64 Family 6 Model 191 Stepping 2, GenuineIntel (16 physical / 24 logical cores)
- **RAM:** 31.7 GB
- **Device / GPU:** CPU (None (CPU only))
- **Software:** Python 3.12.10 | PyTorch 2.15.0+cpu | Ultralytics 8.4.234

## Stage Latency Results
| Stage | Runs | Mean (ms) | Std (ms) | p50 (ms) | p95 (ms) | Throughput (FPS) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode_image | 3 | 6.84 | 1.10 | 6.21 | 8.17 | 146.21 |
| stage1_color_guard | 3 | 5.91 | 0.25 | 5.97 | 6.17 | 169.18 |
| voter_1_fire_smoke | 3 | 35.78 | 0.60 | 35.62 | 36.49 | 27.95 |
| voter_2_yolov10_fire_smoke | 3 | 36.77 | 1.33 | 36.57 | 38.30 | 27.20 |
| voter_3_yolo11_firedetect | 3 | 543.96 | 17.04 | 555.97 | 556.05 | 1.84 |
| voter_4_SaadCustom | 3 | 79.70 | 0.95 | 79.22 | 80.84 | 12.55 |
| context_yolo26x | 3 | 527.24 | 22.87 | 528.59 | 551.96 | 1.90 |
| stage2_3_vote_veto_risk | 3 | 0.04 | 0.00 | 0.04 | 0.04 | 25641.02 |
| annotate_pil | 3 | 3.69 | 2.81 | 1.74 | 7.07 | 271.13 |
| total_detect_pipeline_no_xai | 3 | 1239.96 | 28.18 | 1221.21 | 1273.92 | 0.81 |
