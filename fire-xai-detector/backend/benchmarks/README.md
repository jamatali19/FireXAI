# FireXAI Evaluation & Benchmark Suite

Offline evaluation scripts addressing the evidentiary items in the thesis review report (**W2**, **W10**, **W11**, **W14**).

Run all commands from `fire-xai-detector/backend/` using the backend virtual environment.

---

## 1. Controlled Ensemble & Floor-Rule Ablation (W2 / §5.6.1)
Evaluates each individual voter, naive union, flat majority (`>= 2` voters), the agreement-dependent floor rule (`vote.py`), and the full pipeline (`color_guard` + `vote` + `context_veto`) on a YOLO-formatted test set (class `0 = smoke`, `1 = fire`).

```powershell
.\venv\Scripts\python.exe benchmarks\benchmark_ensemble.py `
    --images-dir "C:\path\to\D-Fire\test\images" `
    --labels-dir "C:\path\to\D-Fire\test\labels" `
    --output-dir "benchmarks\results\ensemble"
```

Outputs: `ensemble_ablation.csv`, `ensemble_ablation_summary.md`.

---

## 2. Hard-Negative Per-Stage Suppression Rates (W10 / §5.6.2)
Measures unique and sequential suppression across Stage 1 (Color Guard), Stage 2 (Vote Floor), and Stage 3 (Context Veto). Put categorized subfolders (e.g. `fruit_warm/`, `sunsets/`, `traffic_lights/`) inside `--negatives-dir`.

```powershell
.\venv\Scripts\python.exe benchmarks\benchmark_suppression.py `
    --negatives-dir "C:\path\to\hard_negatives" `
    --include-synthetic `
    --output-dir "benchmarks\results\suppression"
```

Outputs: `suppression_per_image.csv`, `suppression_summary.md`.

---

## 3. XAI Faithfulness — Deletion & Insertion Curves (W11 / §5.6.3)
Computes Deletion AUC (lower = better) and Insertion AUC (higher = better) for LIME, SHAP, and a Random baseline on true-positive fire/smoke images.

```powershell
.\venv\Scripts\python.exe benchmarks\benchmark_xai_faithfulness.py `
    --images-dir "C:\path\to\D-Fire\test\images" `
    --max-images 20 `
    --lime-samples 150 `
    --shap-samples 200 `
    --output-dir "benchmarks\results\xai"
```

Outputs: `xai_faithfulness_per_image.csv`, `xai_faithfulness_summary.md`, `xai_faithfulness_curves.png`.

---

## 4. Hardware-Normalised Latency Benchmark (W14 / §5.6.7)
Logs exact CPU/GPU/RAM/library specs and measures mean, std, p50, p95 latency and FPS for every stage.

```powershell
.\venv\Scripts\python.exe benchmarks\benchmark_latency.py `
    --image "C:\path\to\sample_fire.jpg" `
    --runs 10 `
    --include-xai `
    --xai-runs 2 `
    --output-dir "benchmarks\results\latency"
```

Outputs: `latency_benchmark.csv`, `latency_summary.md`.
