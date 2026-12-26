# From Fixed-Depth to Dynamic Looping at Trillion-Parameter MoE Scale: A Systems Architecture and Validation Plan

**Author:** Sabrina Hennessy-Utsch  
**Affiliation:** Independent Author  
**Email:** [sabrann735@gmail.com](mailto:sabrann735@gmail.com)  
**Date:** December 26, 2026

This repository holds the paper, LaTeX source, figures, verification scripts, Pre-Gate queue simulator, and the single-GPU Tesla T4 decode reality check for the manuscript above.

The paper is a systems design and validation architecture. It reports a seeded Pre-Gate discrete-event queue simulation of Fixed-Slot Cyclic Pipeline Queue (FS-CPQ) in abstract pipeline ticks, plus one real single-GPU, decode-only microbenchmark of FS-CPQ slot refill on `ByteDance/Ouro-2.6B`. No multi-node cluster measurement is claimed.

## Repository contents

| File | Role |
| --- | --- |
| [`trillion-scale-dynamic-looping-moe.pdf`](trillion-scale-dynamic-looping-moe.pdf) | Final paper PDF |
| [`trillion-scale-dynamic-looping-moe.tex`](trillion-scale-dynamic-looping-moe.tex) | LaTeX source of the paper |
| [`fig3_breakeven.pdf`](fig3_breakeven.pdf) | Vector Figure 3: analytical break-even analysis |
| [`fig4_gate0_sim.pdf`](fig4_gate0_sim.pdf) | Vector Figure 4: Pre-Gate discrete-event queue simulation |
| [`fig5_t4_ouro.pdf`](fig5_t4_ouro.pdf) | Vector Figure 5: Tesla T4 GPU reality check on `ByteDance/Ouro-2.6B` |
| [`sim_fscpq_gate0.py`](sim_fscpq_gate0.py) | Pre-Gate discrete-event queue simulator (`seed=42`) |
| [`verify_equations.py`](verify_equations.py) | Analytical equation verifier for the paper's equations |
| [`colab_fscpq_ouro26b_gate1.ipynb`](colab_fscpq_ouro26b_gate1.ipynb) | Self-contained Google Colab T4 GPU benchmark notebook for `ByteDance/Ouro-2.6B` |
| [`gate1_t4_results.json`](gate1_t4_results.json) | Raw JSON measurements from the Tesla T4 GPU run on `ByteDance/Ouro-2.6B` |
| [`gate1_t4_chart.png`](gate1_t4_chart.png) | Summary PNG chart from the Tesla T4 GPU run |
| [`README.md`](README.md) | This file |
| [`.gitignore`](.gitignore) | Ignore rules for Python caches, macOS metadata, and LaTeX build artifacts |

## Reproducibility

From the repository root:

```bash
python3 verify_equations.py
python3 sim_fscpq_gate0.py
```

`verify_equations.py` uses the Python standard library. `sim_fscpq_gate0.py` requires NumPy and Matplotlib; it is a deterministic discrete-event queue simulation in abstract pipeline ticks (`seed=42`), and it writes Figure 4 to `/workspace/dynamic-looping-paper/fig4_gate0_sim.pdf`.

To rerun the GPU reality check, open [`colab_fscpq_ouro26b_gate1.ipynb`](colab_fscpq_ouro26b_gate1.ipynb) on a free Google Colab T4 GPU (`Runtime` → `Change runtime type` → `T4 GPU`) and run all cells. The completed Colab notebook is also available here: [https://colab.research.google.com/drive/1JfPAaealM62hcWPx5KsJF6_eJr8bv8rx](https://colab.research.google.com/drive/1JfPAaealM62hcWPx5KsJF6_eJr8bv8rx).

## Tesla T4 GPU reality check

The recorded run used `ByteDance/Ouro-2.6B`, FP16, a single Tesla T4 GPU, decode-only execution, eager PyTorch, and exit threshold `tau=0.7`. Raw measurements are in [`gate1_t4_results.json`](gate1_t4_results.json).

- Starvation under a `B=32` hard-token wave dropped from `3/29` steps (plain FS-CPQ) to `0/29` steps (FS-CPQ + 10% reservation).
- Decode throughput at `B=64`: FS-CPQ achieved `182.6 ± 0.7 tok/s` (`1.08x` over naive barrier at `169.7 ± 17.1 tok/s`, `0.97x` of static baseline at `188.2 ± 2.0 tok/s`).

**Scope:** single-GPU eager-PyTorch decode reality check. The paper's multi-node Gate 1 cluster benchmark remains a prospective test.

![Tesla T4 decode reality check summary](gate1_t4_chart.png)

## License

- Paper and figures (`trillion-scale-dynamic-looping-moe.pdf`, `trillion-scale-dynamic-looping-moe.tex`, `fig3_breakeven.pdf`, `fig4_gate0_sim.pdf`, `fig5_t4_ouro.pdf`, `gate1_t4_chart.png`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Code scripts and notebook (`verify_equations.py`, `sim_fscpq_gate0.py`, `colab_fscpq_ouro26b_gate1.ipynb`): [MIT](https://opensource.org/licenses/MIT)
