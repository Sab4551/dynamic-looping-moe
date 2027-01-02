# From Fixed-Depth to Dynamic Looping at Trillion-Parameter MoE Scale: A Systems Architecture and Validation Plan

**Author:** Sabrina Hennessy-Utsch  
**Affiliation:** Independent Author  
**Email:** [sabrann735@gmail.com](mailto:sabrann735@gmail.com)  
**Date:** December 27, 2026 (original submission; revised 2 January 2027)

This repository holds the paper, source, figures, simulators, and hardware measurements for `ByteDance/Ouro-2.6B` on Tesla T4, H100, 4× H200, B200, and the later 4× H100 rerun. No multi-node cluster measurement is claimed.


> **Revision notice (2 January 2027):** Following an independent post-submission code and manuscript audit, the submitted 30-page PDF (`98f9f3b8...`) is preserved untouched at tag `v1-submitted-jmld-2026-12-27` and branch `submitted-version`. The 2 January 2027 v2 PDF is preserved byte-for-byte as [`Paper-1-RESULTS-2-Jan-2027-v2.pdf`](Paper-1-RESULTS-2-Jan-2027-v2.pdf) (SHA-256 `390a2a1c639a8dc0d125083e2eef8f61273c16746023a19ffe79be4e4b8cb93c`). This branch contains the current paper, v8, PDF SHA-256 `8479c1fe5a3666c3505b626c210db29a5f9b3d76e7e915e08a2f8798343c1dd5`, which keeps the OLD run results and the 1 January 2027 NEW DATA reruns, plus explicit methodology disclosures, code bug fixes, and Kaggle T4 rerun notebooks. See [`ERRATA.md`](ERRATA.md) for the complete item-by-item log.

## Repository contents

| File | Role |
| --- | --- |
| [`trillion-scale-dynamic-looping-moe.pdf`](trillion-scale-dynamic-looping-moe.pdf) | Current paper PDF (v8; submitted 30-page PDF preserved at tag `v1-submitted-jmld-2026-12-27`) |
| [`Paper-1-RESULTS-2-Jan-2027-v2.pdf`](Paper-1-RESULTS-2-Jan-2027-v2.pdf) | Byte-for-byte copy of the 2 January 2027 v2 PDF already sent to the journal editor |
| [`Paper-1-RESULTS-2-Jan-2027-v3.pdf`](Paper-1-RESULTS-2-Jan-2027-v3.pdf) | Byte-for-byte copy of the v3 editorial PDF |
| [`Paper-1-RESULTS-2-Jan-2027-v4.pdf`](Paper-1-RESULTS-2-Jan-2027-v4.pdf) | Byte-for-byte copy of the v4 PDF |
| [`Paper-1-RESULTS-2-Jan-2027-v5.pdf`](Paper-1-RESULTS-2-Jan-2027-v5.pdf) | Byte-for-byte copy of the v5 PDF |
| [`Paper-1-RESULTS-2-Jan-2027-v6.pdf`](Paper-1-RESULTS-2-Jan-2027-v6.pdf) | Byte-for-byte copy of the v6 PDF |
| [`Paper-1-RESULTS-2-Jan-2027-v7.pdf`](Paper-1-RESULTS-2-Jan-2027-v7.pdf) | Byte-for-byte copy of the v7 PDF |
| [`Paper-1-RESULTS-2-Jan-2027-v8.pdf`](Paper-1-RESULTS-2-Jan-2027-v8.pdf) | Byte-for-byte copy of the v8 PDF (current paper) |
| [`trillion-scale-dynamic-looping-moe.tex`](trillion-scale-dynamic-looping-moe.tex) | LaTeX source of the paper |
| [`ERRATA.md`](ERRATA.md) | Item-by-item audit revision log (29 December 2026 to 2 January 2027) |
| [`kaggle_t4_rerun_gsm8k_100q.ipynb`](kaggle_t4_rerun_gsm8k_100q.ipynb) | Self-contained Kaggle T4 rerun notebook for 100-question GSM8K (stop-string, warmup, rotated order, 3 repeats, incremental JSON save) |
| [`kaggle_t4_rerun_gate2_serving_power.ipynb`](kaggle_t4_rerun_gate2_serving_power.ipynb) | Self-contained Kaggle T4 rerun notebook for Gate 2 & 2B serving speed, latency, and NVML power (`SlotCache` parity, warmup, rotated order, 3 repeats) |
| [`fig3_breakeven.pdf`](fig3_breakeven.pdf) | Vector Figure 1: analytical break-even analysis |
| [`fig4_gate0_sim.pdf`](fig4_gate0_sim.pdf) | Vector Figure 4: Pre-Gate discrete-event queue simulation |
| [`fig5_t4_ouro.pdf`](fig5_t4_ouro.pdf) | Vector Figure 5: Tesla T4 GPU reality check on `ByteDance/Ouro-2.6B` |
| [`sim_fscpq_gate0.py`](sim_fscpq_gate0.py) | Pre-Gate discrete-event queue simulator (`seed=42`) |
| [`verify_equations.py`](verify_equations.py) | Analytical equation verifier for the paper's equations |
| [`plot_audit_figures.py`](plot_audit_figures.py) | CPU-only script that regenerates Figures 7, 11, 17, 20, and 25 from the raw JSON measurements |
| [`make_fig5_t4_ouro.py`](make_fig5_t4_ouro.py) | CPU-only script that regenerates Figure 5 from the raw JSON measurements |
| [`colab_fscpq_ouro26b_gate1.ipynb`](colab_fscpq_ouro26b_gate1.ipynb) | Self-contained Google Colab T4 GPU benchmark notebook for `ByteDance/Ouro-2.6B` |
| [`gate1_t4_results.json`](gate1_t4_results.json) | Raw JSON measurements from the Tesla T4 GPU run on `ByteDance/Ouro-2.6B` |
| [`gate1_t4_chart.png`](gate1_t4_chart.png) | Summary PNG chart from the Tesla T4 GPU run |
| [`colab_ouro26b_gsm8k_eval.ipynb`](colab_ouro26b_gsm8k_eval.ipynb) | Google Colab T4 notebook for the Gate 2 GSM8K accuracy and batched-serving check (Section 7.3) |
| [`gate2_gsm8k_results.json`](gate2_gsm8k_results.json) | Raw JSON measurements from the Gate 2 GSM8K run |
| [`gate2_gsm8k_chart_clean.png`](gate2_gsm8k_chart_clean.png) | Clean summary chart of the Gate 2 GSM8K run (Figure 7; B=64 serving comparison superseded due to the SlotCache bug) |
| [`colab_power_cell_v2.py`](colab_power_cell_v2.py) | Live Tesla T4 power-sampling cell for the Gate 2B check (Section 7.4) |
| [`gate2_power_results.json`](gate2_power_results.json) | Raw JSON measurements from the Gate 2B live power run |
| [`gate2_power_chart_clean.png`](gate2_power_chart_clean.png) | Clean summary chart of the Gate 2B live power run (Figure 11; B=64 serving comparison superseded due to the SlotCache bug) |
| [`shared_kv_looping/`](shared_kv_looping/) | Loop-Shared KV proof-of-concept: design note, CPU/CUDA demo, and pytest suite |
| [`vllm_fscpq/`](vllm_fscpq/) | Installable FS-CPQ scheduler plugin, CLI benchmark, and pytest suite |
| [`benchmarks/modal_h100_b200/modal_fscpq_bench.py`](benchmarks/modal_h100_b200/modal_fscpq_bench.py) | Modal script for the live H100 and B200 `ByteDance/Ouro-2.6B` benchmark |
| [`benchmarks/modal_h100_b200/h100_results.json`](benchmarks/modal_h100_b200/h100_results.json) | Raw JSON measurements from the NVIDIA H100 80GB HBM3 run |
| [`benchmarks/modal_h100_b200/b200_results.json`](benchmarks/modal_h100_b200/b200_results.json) | Raw JSON measurements from the NVIDIA B200 run |
| [`benchmarks/modal_h100_b200/h100_b200_combined_results.json`](benchmarks/modal_h100_b200/h100_b200_combined_results.json) | Combined T4 / H100 / B200 JSON used for the cross-GPU comparison |
| [`figures/h100_b200_power_mfu_chart.png`](figures/h100_b200_power_mfu_chart.png) | Verified 3-panel chart comparing T4, H100, and B200 power, energy, and MFU |
| [`benchmarks/modal_p2_b200_gsm8k/modal_p2_b200_gsm8k.py`](benchmarks/modal_p2_b200_gsm8k/modal_p2_b200_gsm8k.py) | Modal script for the B200 live adaptive GSM8K check |
| [`benchmarks/modal_p2_b200_gsm8k/b200_live_gsm8k_adaptive.json`](benchmarks/modal_p2_b200_gsm8k/b200_live_gsm8k_adaptive.json) | Raw JSON from the B200 live adaptive GSM8K check |
| [`figures/b200_live_gsm8k_adaptive_chart.png`](figures/b200_live_gsm8k_adaptive_chart.png) | Chart of original B200 GSM8K raw accuracy (unreliable, no stop string), throughput, and energy |
| [`benchmarks/modal_p3_b200_stress/modal_p3_b200_stress.py`](benchmarks/modal_p3_b200_stress/modal_p3_b200_stress.py) | Modal script for the B200 scale and memory-wall stress test |
| [`benchmarks/modal_p3_b200_stress/b200_scale_stress.json`](benchmarks/modal_p3_b200_stress/b200_scale_stress.json) | Results JSON from the B200 scale and memory-wall stress test, assembled by hand from the run logs (see note below) |
| [`figures/b200_scale_stress_chart.png`](figures/b200_scale_stress_chart.png) | Verified chart of B200 scale throughput and the 192 GB memory wall |
| [`benchmarks/modal_p1_h200/modal_p1_multi_h100.py`](benchmarks/modal_p1_h200/modal_p1_multi_h100.py) | Modal script for the 4× H200 multi-GPU power-stability benchmark |
| [`benchmarks/modal_p1_h200/multi_h100_power_stability.json`](benchmarks/modal_p1_h200/multi_h100_power_stability.json) | Raw JSON and 20 Hz power series from the 4× H200 run |
| [`figures/multi_h100_power_fluctuation_chart.png`](figures/multi_h100_power_fluctuation_chart.png) | Verified 3-panel chart of 4× H200 4-GPU node power, slew rate, and energy |
| [`ts_fb_esrl_prototype.py`](ts_fb_esrl_prototype.py) | Tesla T4 script for the frozen-backbone TS-FB-ESRL proof-of-concept |
| [`ts_fb_esrl_results.json`](ts_fb_esrl_results.json) | Raw JSON from the Test 1 TS-FB-ESRL run on 100 GSM8K problems |
| [`ts_fb_esrl_chart.png`](ts_fb_esrl_chart.png) | Summary chart of the Test 1 TS-FB-ESRL proof-of-concept |
| [`figures/ts_fb_esrl_chart.png`](figures/ts_fb_esrl_chart.png) | Same Test 1 chart, as included by the paper source |
| [`arc_adaptive_exit_benchmark.py`](arc_adaptive_exit_benchmark.py) | Kaggle T4 script for the Test 2 ARC-Challenge non-math adaptive-exit benchmark |
| [`arc_adaptive_exit_results_NEW_1jan2027.json`](arc_adaptive_exit_results_NEW_1jan2027.json) | Raw JSON from the later Test 2 ARC-Challenge rerun on 100 questions |
| [`figures/arc_adaptive_exit_summary_NEW_1jan2027.png`](figures/arc_adaptive_exit_summary_NEW_1jan2027.png) | Summary chart of the later Test 2 ARC-Challenge adaptive-exit rerun |
| [`moe-test-results-1-jan-2027/kaggle/20270101-203526_real/`](moe-test-results-1-jan-2027/kaggle/20270101-203526_real/) | Later Kaggle serving follow-up run (not added to the paper PDF) |
| [`moe-test-results-1-jan-2027/modal/20270101-203359_real/`](moe-test-results-1-jan-2027/modal/20270101-203359_real/) | Later Modal serving follow-up run (not added to the paper PDF) |
| [`pyproject.toml`](pyproject.toml) | PEP 621 package metadata for `vllm-fscpq` 0.1.0 |
| [`README.md`](README.md) | This file |
| [`LICENSE`](LICENSE) | Dual license: CC BY 4.0 for the paper, documentation, and figures; MIT for code |
| [`.gitignore`](.gitignore) | Ignore rules for Python caches, macOS metadata, and LaTeX build artifacts |

## Reproducibility

From the repository root:

```bash
python3 verify_equations.py
python3 sim_fscpq_gate0.py
python3 plot_audit_figures.py
python3 make_fig5_t4_ouro.py
```

`plot_audit_figures.py` and `make_fig5_t4_ouro.py` require NumPy and Matplotlib; use `--output-dir` to write the images elsewhere.

`verify_equations.py` uses the Python standard library. `sim_fscpq_gate0.py` requires NumPy and Matplotlib; it is a deterministic discrete-event queue simulation in abstract pipeline ticks (`seed=42`), and it writes Figure 4 to `fig4_gate0_sim.pdf` in the same folder as the script.

To rerun the GPU reality check, open [`colab_fscpq_ouro26b_gate1.ipynb`](colab_fscpq_ouro26b_gate1.ipynb) on a free Google Colab T4 GPU (`Runtime` → `Change runtime type` → `T4 GPU`) and run all cells. The Colab notebook is also available here: [https://colab.research.google.com/drive/1JfPAaealM62hcWPx5KsJF6_eJr8bv8rx](https://colab.research.google.com/drive/1JfPAaealM62hcWPx5KsJF6_eJr8bv8rx).

## Tesla T4 GPU reality check

### OLD run

The recorded run used `ByteDance/Ouro-2.6B`, FP16, a single Tesla T4 GPU, decode-only execution, eager PyTorch, and exit threshold `tau=0.7`. Raw measurements are in [`gate1_t4_results.json`](gate1_t4_results.json).

- Starvation under a `B=32` hard-token wave dropped from `3/29` steps (plain FS-CPQ) to `0/29` steps (FS-CPQ + 10% reservation).
- Decode throughput at `B=64`: FS-CPQ achieved `182.6 ± 0.7 tok/s` (`1.08x` over naive barrier at `169.7 ± 17.1 tok/s`, `0.97x` of static baseline at `188.2 ± 2.0 tok/s`).

**Scope:** single-GPU eager-PyTorch decode reality check. The paper's multi-node Gate 1 cluster benchmark remains a prospective test.

![Tesla T4 decode reality check summary](gate1_t4_chart.png)

### NEW DATA rerun, 1 Jan 2027

The later Colab Tesla T4 decode rerun is in [`gate1_t4_results_NEW_1jan2027.json`](gate1_t4_results_NEW_1jan2027.json) and paper Table 5. At `B=64`, Static reached `172.3 ± 8.5 tok/s`, Naive Barrier `165.8 ± 21.8 tok/s`, FS-CPQ `168.8 ± 1.0 tok/s` (`0.98x` Static), and FS-CPQ + 10% reservation `129.5 ± 18.8 tok/s`.

## Gate 2: 50 real GSM8K questions

### OLD run

The recorded run used `ByteDance/Ouro-2.6B`, FP16, a single Tesla T4 GPU, greedy decoding, 2-shot prompting, and the first 50 GSM8K test questions. Raw measurements are in [`gate2_gsm8k_results.json`](gate2_gsm8k_results.json).

- Exact-match accuracy: `16/50` (32.0%) at Fixed 1 loop, `33/50` (66.0%) at Fixed 2 loops, `40/50` (80.0%) at Fixed 4 loops, and `40/50` (80.0%) with Adaptive exit (`tau=0.7`), which chose a mean depth of 3.50 of 4 loops.
- Adaptive exit holds the Fixed 4 accuracy with 12.5% fewer chosen loops, but Ouro's default code still computes all 4 loops and only selects the exit-step hidden state, so Adaptive exit (3.90 tok/s) is no faster than Fixed 4 (3.89 tok/s) for one question at a time.
- **OLD run allocation artifacts (SlotCache bug; paper Table 7 and Figure 7).** Decode-only batched serving on real GSM8K prompt prefixes at `B=64`: the original run recorded FS-CPQ at `173.9 ± 1.2 tok/s` versus `162.2 ± 7.6 tok/s` for Static `K_max=4` (+7.2%), with step P99 20.8% lower and token P99 11.4% lower. Every job ran to depth 4. In the original notebook, `run_batched` (Static and Naive Barrier) reallocated the 192-tensor KV `SlotCache` inside every batch loop, while `run_fscpq` allocated it once outside the loop. These differences are allocation artifacts; we withdraw their attribution to FS-CPQ. The original run also recorded 0 starvation steps but lower throughput for FS-CPQ with the 10% reservation. The cache bug is fixed in `colab_ouro26b_gsm8k_eval.ipynb` and in `kaggle_t4_rerun_gate2_serving_power.ipynb`. The NEW DATA rerun of 1 January 2027 is reported below and in the current paper. See [`ERRATA.md`](ERRATA.md).

![Gate 2 GSM8K accuracy and serving summary](gate2_gsm8k_chart_clean.png)

### NEW DATA rerun, 1 Jan 2027

The later GSM8K rerun is in [`gate2_gsm8k_results_NEW_1jan2027.json`](gate2_gsm8k_results_NEW_1jan2027.json) and paper Tables 8 and 9. Accuracy stayed `16/50`, `33/50`, `40/50`, and `40/50`. At `B=64`, Static reached `171.1 ± 1.8 tok/s`, Naive Barrier `172.1 ± 0.2 tok/s`, FS-CPQ `171.9 ± 0.4 tok/s`, and FS-CPQ + 10% reservation `108.9 ± 2.6 tok/s`. The old `+7.2%` serving gain does not reappear.

## Gate 2B: live Tesla T4 GPU power, energy, and inference MFU

### OLD run

Board power was sampled live with `nvidia-smi` every 0.05 s (20 Hz) during the same `ByteDance/Ouro-2.6B` FP16 workloads. The sustained power limit was 70.0 W and the idle baseline was 30.38 W. Raw measurements are in [`gate2_power_results.json`](gate2_power_results.json), and the sampling cell is [`colab_power_cell_v2.py`](colab_power_cell_v2.py).

- One question at a time: mean power was 61.30–63.41 W (87.6–90.6% of the 70.0 W limit) while `nvidia-smi` reported mean GPU utilization of only 38.2–39.0%.
- **OLD run allocation artifacts (SlotCache bug; paper Table 12 and Figure 11).** Batched serving at `B=64`: the original run recorded FS-CPQ at 160.16 tok/s versus 144.24 tok/s for Static (+11.0%), and 0.4112 J/token versus 0.4641 J/token for Static (-11.4%) and 0.4692 J/token for Naive Barrier (-12.4%). FS-CPQ with the 10% reservation used 0.6612 J/token (+42.5%). Static and Naive Barrier reallocated the 192-tensor KV `SlotCache` on every batch, while FS-CPQ allocated it once, and every token ran to depth 4. These batched-serving gains were allocation artifacts. We withdraw attribution of these throughput and energy differences to FS-CPQ. The NEW DATA rerun of 1 January 2027 is reported below. See [`ERRATA.md`](ERRATA.md).
- Inference MFU versus live power, using `2 × N_params × loops × tok/s` with `N_params = 2,667,974,657` and the T4 FP16 Tensor Core peak of 65 TFLOPS:
  - One question at a time (`B=1`): 0.10% MFU in all four modes (12.61, 6.31, 3.14 and 3.20 tok/s at 1, 2, 4 and 4 executed loops), while live power drew 87.6–90.6% of the 70.0 W limit.
  - `B=64`, 4 loops: Static 4.74% MFU (144.24 tok/s) at 95.6% of the limit (66.94 W); Naive Barrier 4.58% MFU (139.56 tok/s) at 93.5% (65.48 W); FS-CPQ 5.26% MFU (160.16 tok/s) at 94.1% (65.85 W); FS-CPQ + 10% reservation 3.02% MFU (91.89 tok/s) at 86.8% (60.76 W). **These OLD-run `B=64` MFU values use the allocation-artifact throughputs above.**
  - A naive FLOPs or MFU reading therefore vastly understates real power utilization in memory-bandwidth-bound inference.

![Gate 2B live Tesla T4 power and energy summary](gate2_power_chart_clean.png)

### NEW DATA rerun, 1 Jan 2027

The later power rerun is in [`gate2_power_results_NEW_1jan2027.json`](gate2_power_results_NEW_1jan2027.json) and paper Tables 13 and 14. One question at a time, mean power was 67.14–67.39 W (95.9–96.3%). At `B=64`, Static reached 169.18 tok/s and 0.3857 J/token, Naive Barrier 168.82 tok/s and 0.3831 J/token, FS-CPQ 167.98 tok/s and 0.3880 J/token, and FS-CPQ + 10% reservation 108.51 tok/s and 0.5692 J/token.

## Shared KV-cache across loops

[`shared_kv_looping/`](shared_kv_looping/) is a zero-download PyTorch proof-of-concept for the Ouro-2.6B KV bottleneck documented in [`shared_kv_looping/DESIGN_SHARED_KV.md`](shared_kv_looping/DESIGN_SHARED_KV.md). Ouro stores a separate KV slot per loop step (`current_ut * 48 + layer_idx`, 192 slots). Loop-Shared KV keeps one canonical slot per layer, written at the token exit step, so unused loops can be skipped exactly.

```bash
pip install torch
python3 shared_kv_looping/shared_kv_demo.py
pytest -v shared_kv_looping/
```

The demo compares Ouro-style `PerLoopKVLoopedTransformer` against `SharedKVLoopedTransformer` and reports slot mismatch, copy drift, shared-KV skip drift, 4.0× KV-cache reduction, FLOP/step reduction, and wall-clock decode speedup.

## Installable FS-CPQ scheduler plugin

[`vllm_fscpq/`](vllm_fscpq/) is the `vllm-fscpq` package (`version 0.1.0`). It implements static, naive barrier, FS-CPQ, and FS-CPQ with a reservation floor. The vLLM general-plugin entry point is `fscpq = vllm_fscpq.plugin:register`. If vLLM is installed, inject the adapter with `--scheduler-cls vllm_fscpq.plugin:VLLMFSCPQSchedulerAdapter`.

```bash
pip install -e .
python -m vllm_fscpq.bench --batch-size 64 --jobs 256 --trials 3
```

The benchmark auto-detects the GPU name, TDP, and live `nvidia-smi` power at 20 Hz when CUDA is available, and falls back to CPU otherwise. It reports tok/s, step P99 ms, token P99 ms, starvation steps, mean W, % TDP, J/tok, and inference MFU %, then writes a JSON report. Use `--quick` for a short smoke run:

```bash
python -m vllm_fscpq.bench --quick
pytest -v vllm_fscpq/
```

The CPU vLLM rerun is kept in [`vllm_fscpq/vllm_fscpq_bench_report_NEW_1jan2027.json`](vllm_fscpq/vllm_fscpq_bench_report_NEW_1jan2027.json). A later GPU vLLM rerun on a Kaggle Tesla T4 is saved beside it, not in place of it, as [`vllm_fscpq/vllm_fscpq_bench_report_GPU_NEW_1jan2027.json`](vllm_fscpq/vllm_fscpq_bench_report_GPU_NEW_1jan2027.json), with the raw power samples in [`vllm_fscpq/vllm_fscpq_raw_power_samples_GPU_NEW_1jan2027.json`](vllm_fscpq/vllm_fscpq_raw_power_samples_GPU_NEW_1jan2027.json) and the graph [`figures/vllm_chart_GPU_NEW_1jan2027.png`](figures/vllm_chart_GPU_NEW_1jan2027.png).

## Live H100 and B200 validation

### OLD run

The Modal runs on 26 December 2026 used `ByteDance/Ouro-2.6B`, BF16, one NVIDIA H100 80GB HBM3 (`sm_90`, 700 W TDP) and one NVIDIA B200 (`sm_100`, 1000 W TDP, 191.51 GB measured VRAM). Raw measurements are in [`benchmarks/modal_h100_b200/`](benchmarks/modal_h100_b200/).

**Exit depths:** These H100 and B200 runs used synthetic seeded random exit depths with probabilities `[0.20, 0.35, 0.30, 0.15]` for depths 1–4 (`E[k]=2.40`), not Ouro's learned exit gate. Ouro's real Gate 2 GSM8K mean depth is `3.498`. See [`ERRATA.md`](ERRATA.md) and Section 8 of the paper.

- At `B=512`, H100 FS-CPQ reached `2842.42 tok/s` (`+6.1%` versus Static `2679.09 tok/s`) and used `0.14099 J/tok` (`13.22%` less than Static `0.16246 J/tok`, `14.43%` less than Naive Barrier `0.16476 J/tok`). Mean/peak power was `400.76 W` / `430.74 W` (`57.3%` / `61.5%` of the 700 W limit).
- At `B=512`, B200 FS-CPQ reached `4217.46 tok/s` (`+10.18%` versus Static `3827.71 tok/s`) and used `0.14155 J/tok` (`15.72%` less than Static `0.16796 J/tok`, `16.26%` less than Naive Barrier `0.16904 J/tok`). Mean/peak power was `596.98 W` / `630.37 W` (`59.7%` / `63.0%` of the 1000 W limit).
- Across the plotted FS-CPQ points on T4, H100, and B200, live power is `25.6%–94.1%` of rated TDP, while `K=4`-equivalent inference MFU is only `0.874%–6.131%`. The T4 `B=64` comparison is from the OLD run: those batched-serving gains were allocation artifacts because of the `SlotCache` reallocation bug above. The NEW DATA rerun of 1 January 2027 is in the paper.
- Real-CUDA `SharedKVLoopedTransformer` verification on both H100 and B200: `4.0x` KV-cache memory reduction, `1.600x` fewer loop steps, `0.000000` max abs logit drift, and an exact greedy token match.
- Methodological caveat: Python `SlotCache.update` scatter/gather adds about `5–10 ms/step` of overhead to mixed-depth FS-CPQ. For this synthetic `E[k]=2.40` depth distribution, the Python scatter/gather overhead makes the `B=512` speedups in Tables 19 and 20 conservative relative to a fused CUDA implementation; however, real Ouro-2.6B GSM8K workloads exit later (mean depth 3.498) and therefore offer less theoretical speedup than `E[k]=2.40`.

![H100 and B200 power, energy, and MFU comparison](figures/h100_b200_power_mfu_chart.png)

### NEW DATA rerun, 1 Jan 2027

The later H100 rerun is in [`benchmarks/modal_h100_b200/h100_results_NEW_1jan2027.json`](benchmarks/modal_h100_b200/h100_results_NEW_1jan2027.json) and paper Table 21. At `B=512`, H100 FS-CPQ reached `3039.33 tok/s` (`+10.74%` versus Static `2744.66 tok/s`) and used `0.13960 J/tok`. The later B200 rerun is in [`benchmarks/modal_h100_b200/b200_results_NEW_1jan2027.json`](benchmarks/modal_h100_b200/b200_results_NEW_1jan2027.json) and paper Table 22. At `B=512`, B200 FS-CPQ reached `4204.91 tok/s` (`+10.31%` versus Static `3811.78 tok/s`) and used `0.14354 J/tok`.

## B200 live adaptive exit on 100 real GSM8K problems

### OLD run

The live adaptive-exit run used `ByteDance/Ouro-2.6B`, BF16, one NVIDIA B200 (`191.51 GB` measured VRAM, `1000 W` MaxP), the first 100 GSM8K test questions, and 20 Hz NVML sampling. Raw measurements are in [`benchmarks/modal_p2_b200_gsm8k/b200_live_gsm8k_adaptive.json`](benchmarks/modal_p2_b200_gsm8k/b200_live_gsm8k_adaptive.json).

**Unreliable accuracy; +11.0-point claim withdrawn.** The original run lacked the `"\nQuestion:"` stop string and pre-grading truncation. All 5 runs generated 256 tokens per question (25,600 total, zero EOS), and the last-`####` regex graded hallucinated follow-up questions, making both absolute and relative B200 accuracy unreliable. The headline GSM8K accuracy is the stop-string 100-question T4 evaluation in [`ts_fb_esrl_prototype.py`](ts_fb_esrl_prototype.py) (paper Table 31): Static `82/100`, `tau=0.7` `82/100`, and `tau=0.5` `86/100`. See [`ERRATA.md`](ERRATA.md).

- Static `K=4` (raw, unreliable accuracy): `58/100` (`58.0%`), depth `4.0`, `246.59 tok/s`, `2.2042 J/tok`, `54.35%` of MaxP. Static `K=4` ran cold first with no decode warmup, which confounds speed and energy comparisons against Static.
- Live adaptive `tau=0.7`, mean depth `3.484`: raw accuracy `69/100` (`69.0%`, unreliable; the claimed `+11.0` points versus Static is withdrawn), identical between Barrier and FS-CPQ. **Same-tau comparison:** FS-CPQ reached `269.83 tok/s` versus `268.41 tok/s` for Barrier (`+0.53%`) and used `2.06278 J/tok` versus `2.15438 J/tok` (`-4.25%`). The original versus-Static differences (`+9.42%` throughput, `6.42%` less energy) are confounded by the missing Static warmup.
- Live adaptive `tau=0.5`, mean depth `3.11`: raw accuracy `63/100` (`63.0%`, unreliable; the apparent `+5.0` points versus Static is not a reliable accuracy result), identical between Barrier and FS-CPQ. **Same-tau comparison:** FS-CPQ reached `308.11 tok/s` versus `267.64 tok/s` for Barrier (`+15.12%`) and used `1.79722 J/tok` versus `2.15676 J/tok` (`-16.67%`). The original versus-Static differences (`+24.95%` throughput, `18.46%` less energy) are confounded by the missing Static warmup.
- Barrier adaptive runs still record `1020` GPU loop steps, the same count as Static. FS-CPQ records `957` steps at `tau=0.7` and `834` at `tau=0.5`.
- The adaptive runs carried the KV state forward from the exit depth (`copy_exit_kv_batch`); see Sections 7.7 and 7.11 and Limitations. The original throughput and energy counts included 100 untimed prefill tokens, a `+0.39%` tok/s bias across all 5 rows.

![B200 live adaptive GSM8K accuracy and serving](figures/b200_live_gsm8k_adaptive_chart.png)

### NEW DATA rerun, 1 Jan 2027

The later B200 GSM8K rerun is in [`benchmarks/modal_p2_b200_gsm8k/b200_live_gsm8k_adaptive_NEW_1jan2027.json`](benchmarks/modal_p2_b200_gsm8k/b200_live_gsm8k_adaptive_NEW_1jan2027.json) and paper Table 24. Static `K=4` scored `82/100` at `122.87 tok/s` and `4.52584 J/tok`. Live adaptive FS-CPQ scored `85/100` at both `tau=0.7` (`140.35 tok/s`, `3.81871 J/tok`) and `tau=0.5` (`154.36 tok/s`, `3.48815 J/tok`).

## B200 scale stress test and 192 GB memory wall

### OLD run

The scale and memory-wall stress test used the same B200 and `ByteDance/Ouro-2.6B` BF16. Measurements (assembled from the run logs, see below) are in [`benchmarks/modal_p3_b200_stress/b200_scale_stress.json`](benchmarks/modal_p3_b200_stress/b200_scale_stress.json).

**Restored script:** [`benchmarks/modal_p3_b200_stress/modal_p3_b200_stress.py`](benchmarks/modal_p3_b200_stress/modal_p3_b200_stress.py) was truncated on 26 December 2026 by a partial read-and-rewrite edit. The first B200 run used the full script; the second run (Modal app `ap-PJdHDJHVBTLbhh6YWlhqCV`) used the already-truncated script, which printed Parts A and B but did not run the Part C drift check or save a JSON. `b200_scale_stress.json` was therefore assembled by hand from the run logs: Parts A and B from the second run, and the drift check from the first run (`ap-gEmNrpPGshJYgZ4wRKDWTm`). The printed values match the logs. A few fields (`modal_app_ids`, `runtime_s_approx`, the KV byte counts in the drift section, and the software-version fields) were added by hand and were not produced by the script. On 1 January 2027 the missing ending of this script was restored on GitHub. The current script ends by saving JSON. The earlier truncation note is kept.

**Synthetic workload:** This stress test used random Gaussian noise KV caches (`torch.randn * 0.02`) and synthetic seeded random exit depths `[0.20, 0.35, 0.30, 0.15]` (`E[k]=2.40`), not Ouro's learned gate (real Gate 2 GSM8K mean depth `3.498`). All performance and energy differences below apply to this synthetic workload.

- Across the five heavy Shared-KV configs, FS-CPQ throughput is `1.656x–1.696x` versus Static and `1.655x–1.697x` versus Naive Barrier. Energy per token falls `37.22%–39.95%` versus Static and `39.29%–41.3%` versus Barrier.
- At `B=1024`, `ctx=256`, FS-CPQ reached `13993 tok/s` and `0.0649 J/tok`. MFU at this point was `7.96%` executed versus `13.27%` `K=4`-equivalent; executed MFU is comparable to Static's `8.01%` (paper Table 25, at nominal `E[k]=2.40`).
- At `B=512`, `ctx=768`, FS-CPQ mean/peak power was `923.6 W` / `962.2 W` (`92.4%` mean of the `1000 W` MaxP) while executed MFU was `3.65%` and `K=4`-equivalent MFU was `6.08%`. Peak VRAM was `160.2 GB`.
- Per-loop KV OOMs starting at `(B=256, ctx=512)`, theoretical footprint `206.2 GB` versus `191.51 GB` device memory. Shared KV passes through `(B=512, ctx=768)` at `159.95 GB` measured, while the matching per-loop theoretical footprint is `618.5 GB`. The drift check reports `0.000000` max abs logit drift and an exact greedy token match.

![B200 scale stress and memory-wall crossover](figures/b200_scale_stress_chart.png)

### NEW DATA rerun, 1 Jan 2027

The later B200 scale-stress reruns are in [`benchmarks/modal_p3_b200_stress/b200_scale_stress_NEW_1jan2027.json`](benchmarks/modal_p3_b200_stress/b200_scale_stress_NEW_1jan2027.json) and [`benchmarks/modal_p3_b200_stress/b200_scale_stress_new_NEW_1jan2027.json`](benchmarks/modal_p3_b200_stress/b200_scale_stress_new_NEW_1jan2027.json), and in paper Tables 27 and 28. In the first rerun, at `B=1024`, `ctx=256`, FS-CPQ reached `13968.22 tok/s` and `0.06678 J/tok`. In the later rerun, the same point reached `13892.55 tok/s` and `0.06136 J/tok`.

## 4× NVIDIA H200: 4-GPU node power stability

### OLD run

The Modal 4-GPU run on 26 December 2026 requested 4× H100 and was placed on 4× NVIDIA H200 (`2,800 W` combined MaxP, `700 W` per GPU). It decoded `ByteDance/Ouro-2.6B` in BF16 with `K_max=4` and sampled all four GPUs at 20 Hz. Raw measurements are in [`benchmarks/modal_p1_h200/multi_h100_power_stability.json`](benchmarks/modal_p1_h200/multi_h100_power_stability.json). Full-window figures use samples with `t >= 0.4 s`. Steady-state swing and standard deviation are recomputed from the saved series on `t = 1.5–8.8 s`.

**What this benchmark measures:** Each microbatch uses one synthetic seeded random shared depth from `[0.20, 0.35, 0.30, 0.15]` (`E[k]=2.40`, versus the real Gate 2 GSM8K mean of `3.498`). The mode labeled FS-CPQ only removes `barrier.wait()`, with no per-token slot refill and no mixed-depth batches. It measures cross-GPU straggler-wait removal on a single 4-GPU node, not per-token FS-CPQ.

- At `B_total=2048` (512/GPU), FS-CPQ reached `15666.28 tok/s` (`1.488x` / `+48.76%` versus Static `10531.22`; `1.295x` / `+29.54%` versus Naive Barrier `12094.06`) and used `0.11496 J/tok` (`28.05%` less than Static, `7.32%` less than Barrier).
- In steady state at `B_total=2048`, Naive Barrier swung `204.97 W` peak-to-trough (std `46.00 W`, CV `2.93%`), while FS-CPQ held at `67.53%` of `2,800 W` MaxP with a `38.64 W` swing (std `8.71 W`, CV `0.46%`). That is an `81.15%` swing reduction and an `81.05%` standard-deviation reduction. Full-window mean `|dP/dt|` was `191.1 W/s` for FS-CPQ versus `319.2 W/s` for Barrier (`40.13%` lower).
- At `B_total=1024` (256/GPU), FS-CPQ reached `9098.89 tok/s` (`1.584x` versus Static, `1.323x` versus Barrier) and used `0.13913 J/tok` (`30.67%` less than Static, `10.72%` less than Barrier). Steady-state power swing fell `60.13%` (`49.96 W` versus `125.31 W`), and full-window slew rate fell `23.06%`.

![4x H200 4-GPU node power fluctuation and straggler stability](figures/multi_h100_power_fluctuation_chart.png)

### NEW DATA rerun, 1 Jan 2027

The later 4-GPU rerun recorded 4× NVIDIA H100 80GB HBM3 in [`benchmarks/modal_p1_h200/multi_h100_power_stability_NEW_1jan2027.json`](benchmarks/modal_p1_h200/multi_h100_power_stability_NEW_1jan2027.json) and paper Table 30. At `B_total=2048`, FS-CPQ reached `14994.25 tok/s` and used `0.12250 J/tok`. Table 30 reports the full-run swing, including the startup ramp (`927.19 W` for FS-CPQ). Paper Figure 26 plots the smaller steady-state swing on `t = 1.5–8.8 s`.

## Test 1: frozen-backbone TS-FB-ESRL on 100 GSM8K problems

### OLD run

The Tesla T4 FP16 proof-of-concept used frozen `ByteDance/Ouro-2.6B` on the first 100 `openai/gsm8k` test questions. Raw measurements are in [`ts_fb_esrl_results.json`](ts_fb_esrl_results.json), the script is [`ts_fb_esrl_prototype.py`](ts_fb_esrl_prototype.py), and the chart is [`figures/ts_fb_esrl_chart.png`](figures/ts_fb_esrl_chart.png).

- `static_k4`: `82/100` (`82.0%`).
- `ouro_gate_tau0.5`: `86/100` (`86.0%`) with `23.0%` loop reduction versus `static_k4`.
- `ouro_gate_tau0.7`: `82/100` (`82.0%`).
- `stage1_exit_head`: `50/100` (`50.0%`).
- `stage2_exit_rl_lambda0.1`: `49/100` (`49.0%`).
- `stage2_exit_rl_lambda0.25`: `47/100` (`47.0%`).
- Gate 4 did not pass. The frozen backbone SHA-256 was unchanged before and after training (`4132253670445d77fdeb5fa4e401d95fab0052d8c29b2a61be3a37263f31b73f`).

![TS-FB-ESRL Test 1 proof-of-concept](figures/ts_fb_esrl_chart.png)

### NEW DATA rerun, 1 Jan 2027

The later Test 1 rerun is in [`ts_fb_esrl_results_NEW_1jan2027.json`](ts_fb_esrl_results_NEW_1jan2027.json) and paper Table 32. Static `K=4` scored `82/100`, `tau=0.5` scored `86/100`, `tau=0.7` scored `82/100`, and the Stage 2 exit-RL policies scored `49/100` and `47/100`. Gate 4 did not pass.

## Test 2: ARC-Challenge non-math adaptive exit on 100 questions

### OLD run

The original Kaggle Tesla T4 FP16 run used frozen `ByteDance/Ouro-2.6B` on the first 100 `allenai/ai2_arc` ARC-Challenge test questions. Raw measurements are in [`arc_adaptive_exit_results.json`](arc_adaptive_exit_results.json).

- Static 4-loop: `88/100`, `5.62 tok/s`, `11.43294 J/tok`.
- Adaptive `tau=0.7`: `88/100`, mean depth `3.7419`, `5.79 tok/s`, `11.16221 J/tok`.
- Adaptive `tau=0.5`: `89/100`, mean depth `3.2279`, `6.56 tok/s`, `9.8382 J/tok`, `-13.95%` J/tok.

### NEW DATA rerun, 1 Jan 2027

The later Kaggle Tesla T4 FP16 rerun, marked NEW DATA, used frozen `ByteDance/Ouro-2.6B` on the first 100 `allenai/ai2_arc` ARC-Challenge test questions. Raw measurements are in [`arc_adaptive_exit_results_NEW_1jan2027.json`](arc_adaptive_exit_results_NEW_1jan2027.json), the script is [`arc_adaptive_exit_benchmark.py`](arc_adaptive_exit_benchmark.py), and the chart is [`figures/arc_adaptive_exit_summary_NEW_1jan2027.png`](figures/arc_adaptive_exit_summary_NEW_1jan2027.png).

- Static 4-loop: `88/100`, `5.39 tok/s`, `12.49456 J/tok`.
- Adaptive `tau=0.7`: `88/100`, mean depth `3.7419`, `5.54 tok/s`, `12.19579 J/tok`.
- Adaptive `tau=0.5`: `89/100`, mean depth `3.2279`, `6.27 tok/s`, `10.73524 J/tok`, `-14.08%` J/tok.

![NEW DATA. ARC-Challenge Test 2 adaptive-exit summary from the later rerun](figures/arc_adaptive_exit_summary_NEW_1jan2027.png)

## Later serving follow-up runs

Two later serving follow-up runs from 1 January 2027 are saved in this repository. They are named here only and are not added to the paper PDF.

- Kaggle: [`moe-test-results-1-jan-2027/kaggle/20270101-203526_real`](moe-test-results-1-jan-2027/kaggle/20270101-203526_real)
- Modal: [`moe-test-results-1-jan-2027/modal/20270101-203359_real`](moe-test-results-1-jan-2027/modal/20270101-203359_real)

## License

The repository [`LICENSE`](LICENSE) file is the controlling statement.

- Paper, documentation, figures, and raw measurement data (`trillion-scale-dynamic-looping-moe.pdf`, `trillion-scale-dynamic-looping-moe.tex`, `ERRATA.md`, `fig3_breakeven.pdf`, `fig4_gate0_sim.pdf`, `fig5_t4_ouro.pdf`, `gate1_t4_chart.png`, `gate2_gsm8k_chart_clean.png`, `gate2_power_chart_clean.png`, `figures/h100_b200_power_mfu_chart.png`, `figures/multi_h100_power_fluctuation_chart.png`, `figures/b200_live_gsm8k_adaptive_chart.png`, `figures/b200_scale_stress_chart.png`, `ts_fb_esrl_chart.png`, `figures/ts_fb_esrl_chart.png`, `arc_adaptive_exit_results.json`, and all other raw JSON measurement files in the repository root and under `benchmarks/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Code scripts, notebooks, and packages (`verify_equations.py`, `sim_fscpq_gate0.py`, `plot_audit_figures.py`, `make_fig5_t4_ouro.py`, `colab_fscpq_ouro26b_gate1.ipynb`, `colab_ouro26b_gsm8k_eval.ipynb`, `kaggle_t4_rerun_gsm8k_100q.ipynb`, `kaggle_t4_rerun_gate2_serving_power.ipynb`, `colab_power_cell_v2.py`, `ts_fb_esrl_prototype.py`, `arc_adaptive_exit_benchmark.py`, `shared_kv_looping/`, `vllm_fscpq/`, `pyproject.toml`, `benchmarks/modal_h100_b200/modal_fscpq_bench.py`, `benchmarks/modal_p1_h200/modal_p1_multi_h100.py`, `benchmarks/modal_p2_b200_gsm8k/modal_p2_b200_gsm8k.py`, `benchmarks/modal_p3_b200_stress/modal_p3_b200_stress.py`): [MIT](https://opensource.org/licenses/MIT)
