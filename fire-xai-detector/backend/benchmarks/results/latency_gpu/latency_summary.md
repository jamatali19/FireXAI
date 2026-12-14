# Hardware-Normalised Latency Benchmark (W14 / §5.6.7)

## Hardware & Runtime Environment
- **Image:** `synthetic_640x480_textured.jpg` (640x480)
- **OS:** Windows 11
- **CPU:** Intel64 Family 6 Model 191 Stepping 2, GenuineIntel (16 physical / 24 logical cores)
- **RAM:** 31.7 GB
- **Device / GPU:** CUDA (NVIDIA GeForce RTX 4080 Laptop GPU)
- **Software:** Python 3.12.10 | PyTorch 2.11.0+cu128 | Ultralytics 8.4.234

## Stage Latency Results
| Stage | Runs | Mean (ms) | Std (ms) | p50 (ms) | p95 (ms) | Throughput (FPS) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode_image | 10 | 4.22 | 2.10 | 3.46 | 7.65 | 236.74 |
| stage1_color_guard | 10 | 4.78 | 5.65 | 2.92 | 13.30 | 209.33 |
| voter_1_fire_smoke | 10 | 8.18 | 1.63 | 7.57 | 11.24 | 122.32 |
| voter_2_yolov10_fire_smoke | 10 | 8.22 | 0.92 | 7.82 | 9.83 | 121.64 |
| voter_3_yolo11_firedetect | 10 | 16.39 | 1.24 | 16.97 | 17.71 | 61.02 |
| voter_4_SaadCustom | 10 | 9.82 | 0.39 | 9.70 | 10.38 | 101.79 |
| context_yolo26x | 10 | 15.82 | 1.27 | 15.71 | 17.86 | 63.19 |
| stage2_3_vote_veto_risk | 10 | 0.02 | 0.00 | 0.02 | 0.02 | 59523.82 |
| annotate_pil | 10 | 1.19 | 0.03 | 1.19 | 1.24 | 840.24 |
| total_detect_pipeline_no_xai | 10 | 68.66 | 9.64 | 65.52 | 85.82 | 14.56 |
