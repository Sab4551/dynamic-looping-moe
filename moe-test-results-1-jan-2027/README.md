# NEW DATA: Small looped-MoE Tesla T4 runs (1 January 2027)

This folder holds the raw data for two later real runs of a small looped Mixture-of-Experts model. These runs do not show dynamic looping at trillion-parameter scale, and they are not multi-node results.

The model is `Kameshr/looped-moe-gpt2-reasoning`, a small looped MoE. The checkpoint loaded with no missing keys and no unexpected keys.

Two real runs were made on Tesla T4: one on Kaggle and one on Modal.

- Kaggle run folder: [`kaggle/20270101-192744_real/`](kaggle/20270101-192744_real/)
- Modal run folder: [`modal/20270101-192653_real/`](modal/20270101-192653_real/)
- Later Kaggle serving folder: [`kaggle/20270101-203526_real/`](kaggle/20270101-203526_real/) — GPU serving run of `Kameshr/looped-moe-gpt2-reasoning` on two Tesla T4 GPUs, recording Static, Naive Barrier, FS-CPQ, and FS-CPQ with reservation throughput.
- Later Modal serving folder: [`modal/20270101-203359_real/`](modal/20270101-203359_real/) — GPU serving run of `Kameshr/looped-moe-gpt2-reasoning` on two Tesla T4 GPUs, recording the same four scheduler policies.

Each run measured 33 tokens. Exit depth 2 was recorded for 12 tokens, and exit depth 3 was recorded for 21 tokens. The mean exit depth is 2.6363636363636362, which can be written as 2.64.

Saved file hashes were checked against each run's `MANIFEST.txt`: 27 files, all matched, for both runs.

The decode-cache comparison reuses the exit depths from the model's own full-sequence forward, so it is not an independent check.

Each run folder includes `raw/`, `graphs/`, `results/`, `MANIFEST.txt`, and `run_log.txt`.
