# Errata and Audit Revision Notes (29 December 2026)

This document records all corrections, disclosures, and benchmark-code fixes applied on **29 December 2026** following an independent post-submission code and manuscript audit of the submitted 30-page JMLD PDF.

- **Submitted version preserved at:** Git tag `v1-submitted-jmld-2026-12-27` and branch `submitted-version` (commit `19dd8b8fee8a6da691f1481bd9dd0d3f3814bde5`, PDF SHA-256 `98f9f3b8076888110a1626a8cff322201a7fdb244ea91e65d2de219b829771f4`).
- **Audit-revised manuscript:** 32 pages, PDF SHA-256 `9a8a6dae79e5ad8a15a1a7757aea4878c5c1fe54c1654bfbecd0f9c9faf4bcfc` (updated after correcting the B200 stress-test results-file wording; previous audit-revised PDF SHA-256 `a82c182e286f5e13f9e83048716a108ed92f35f4083989a83aae58f1a635eea0`).
- **v2, 2 January 2027:** 45 pages, PDF SHA-256 `390a2a1c639a8dc0d125083e2eef8f61273c16746023a19ffe79be4e4b8cb93c`. This is the PDF already sent to the journal editor. It is preserved byte-for-byte as `Paper-1-RESULTS-2-Jan-2027-v2.pdf`. The only v2 change was the AI-disclosure wording on page 44.
- **v3, 2 January 2027:** PDF SHA-256 `a58a2847fd3a2b5731b7fab8dab47eeb5eae297cc368dba85f1525e438a03a91`. This editorial revision keeps every result number. It updates the page 1 and Section 8 dates, labels OLD runs and NEW DATA reruns, removes “superseded pending rerun” wording, references every figure and table, keeps one Colab GSM8K chart with labels inside the plot, explains the two 4-GPU power-swing measures and the Table 18 energy-per-token method, fixes the Conclusion sentence, and moves draft file names to Appendix B. The v3 PDF is preserved as `Paper-1-RESULTS-2-Jan-2027-v3.pdf`.
- **v4, 2 January 2027:** PDF SHA-256 `5d79c01acc927b367fef69fd6bf43232a03a87a958323be6f1d003992f7473c4`. Table 36 now lists the Shared-KV rerun file at `shared_kv_looping/shared_kv_demo_results_NEW_1jan2027.json`. The v2 note no longer says that v2 changed the page 1 date line. The v4 PDF is preserved as `Paper-1-RESULTS-2-Jan-2027-v4.pdf`.
- **v5, 2 January 2027:** PDF SHA-256 `0d0c3ffd2b63283b404dbc4cc2fbb88e89950dae93b9f85f48918b40dcffb00f`. Figure 11 mean-power labels now sit inside the bars, clear of the 70 W line. Figures 27 and 28 use a legend so the run-ID labels no longer overlap the dots or the border. Threshold labels use τ in the prose, Tables 24, 33, and 35, and the regenerated chart labels. Seven unreferenced draft files were removed. No result number changed. The v5 PDF is preserved as `Paper-1-RESULTS-2-Jan-2027-v5.pdf`.
- **v6, 2 January 2027:** PDF SHA-256 `df6d9a15f9c7525c122255347118d5cae55ad9e86252dbd0d98e04aa4b931b5b`. The only page change is the page 45 repository sentence. The v6 PDF is preserved as `Paper-1-RESULTS-2-Jan-2027-v6.pdf`.
- **v7, 2 January 2027:** PDF SHA-256 `e270fb6cb39b7242b3b0685fecbf13894a68d4afbd11e0ef6879624d649c8108`. Table 10 now says its serving speeds come from that rerun's unsampled timing fields. The Grok company name is SpaceX Super Intelligence. Rerun Figures 18, 19, 21, 23, 24, 26, and 29 have specific titles, and Figure 21 follows the Table 24 order. Tables 23, 31, and 34 pad trailing zeros only. No result value changed. The v7 PDF is preserved as `Paper-1-RESULTS-2-Jan-2027-v7.pdf`.
- **v8, 2 January 2027:** PDF SHA-256 `8479c1fe5a3666c3505b626c210db29a5f9b3d76e7e915e08a2f8798343c1dd5`. Table 25 Static `vs Static` cells are padded to `1.000\times`. No value changed. The v8 PDF is `trillion-scale-dynamic-looping-moe.pdf` and `Paper-1-RESULTS-2-Jan-2027-v8.pdf`.
- **No numbers were invented or replaced:** All existing raw JSON files remain untouched; every paper revision reflects only existing raw JSON data and explicit disclosures.

---

## 1. Manuscript Corrections & Disclosures

1. **B200 GSM8K accuracy & warmup (Abstract p. 1, Sec. 7.7 p. 22–23, Table 12, Fig. 9):**
   - Disclosed that `benchmarks/modal_p2_b200_gsm8k/modal_p2_b200_gsm8k.py` lacked the `"\nQuestion:"` stop string and pre-grading truncation, causing all 5 runs to generate 256 tokens (25,600 total, zero EOS) and causing the last-`####` regex to grade hallucinated follow-up questions.
   - Withdrew the `+11 pp` B200 accuracy claim (`58/100` vs `69/100`) as unreliable and designated the stop-string 100-question T4 evaluation in `ts_fb_esrl_prototype.py` (Table 16: Static `82/100`, `tau=0.7` `82/100`, `tau=0.5` `86/100`) as the headline GSM8K accuracy result.
   - Disclosed that Static `K=4` ran first with no decode warmup (confounding vs.-Static speedup) and reported fair same-`tau` FS-CPQ vs. Naive Barrier comparisons: **`+0.53%`** at `tau=0.7` (`269.83` vs `268.41 tok/s`, `-4.25%` J/tok) and **`+15.12%`** at `tau=0.5` (`308.11` vs `267.64 tok/s`, `-16.67%` J/tok).
   - Disclosed KV carry-forward (`copy_exit_kv_batch`) in Sec. 7.7 and noted the 100 untimed prefill tokens (`+0.39%` tok/s bias across all 5 rows).

2. **T4 Gate 2 & Gate 2B `SlotCache` reallocation bug (Abstract p. 1, Secs. 7.3–7.4 p. 16 & 18, Tables 6 & 8, Figs. 6 & 7):**
   - Disclosed that `run_batched` in `colab_ouro26b_gsm8k_eval.ipynb` (Cell 12) reallocated the 192-tensor KV `SlotCache` inside every batch loop while `run_fscpq` allocated it once outside the loop, with every token running to depth 4.
   - Withdrew attribution of the `+7.2%` throughput, `-20.8%` step P99, and `-11.4%` J/tok differences to FS-CPQ and marked Tables 6 and 8 **superseded pending rerun**.

3. **Synthetic exit depths, noise KV caches, and 4x H200 design (Abstract p. 1, Secs. 7.6, 7.8, 7.9, Tables 10, 11, 13, 15):**
   - Disclosed synthetic seeded random exit depths `[0.20, 0.35, 0.30, 0.15]` (`E[k]=2.40`, not Ouro's learned gate whose real Gate 2 GSM8K mean is `3.498`) across Secs. 7.6, 7.8, and 7.9.
   - Disclosed random Gaussian noise KV caches (`torch.randn * 0.02`) in Sec. 7.8 (B200 heavy stress test).
   - Disclosed that Sec. 7.9 (4x H200) uses one synthetic shared depth per microbatch and that `"fscpq"` mode removes `barrier.wait()` without per-token slot refill (measuring cross-GPU straggler-wait removal, not per-token FS-CPQ).

4. **Table 13 MFU column (Sec. 7.8, p. 24):**
   - Relabeled the MFU column as `MFU % (exec / K=4)` and added executed-loop MFU computed from `b200_scale_stress.json` at nominal `E[k]=2.40` (e.g., `7.96%` executed vs `13.27%` `K=4`-equivalent at `B=1024, ctx 256`, matching Static's `8.01%`).

5. **Cosmetic & formatting fixes:**
   - Conclusion (p. 29): corrected `"Gate 1–5"` to `"Gates 1–4"` (noting Table 3 defines Gates 0–4).
   - Sec. 7.6 heading (p. 20) and regenerated Figure 8 (p. 22): unified `"NVIDIA H100 80GB HBM3"` (keeping the SXM5 989.5 TFLOP/s MFU peak note) and fixed Panel C's `0.99%` rounding to `0.995%` to match Table 10.
   - Reference [40] (p. 32): removed `\allowbreak` from inside `\url{...}` so the Thinking Machines URL renders cleanly.
   - Added Section 8: *Errata and Revision Notes (29 December 2026)* (p. 29–30).

---

## 2. Code Fixes & Kaggle T4 Rerun Notebooks

- `benchmarks/modal_p2_b200_gsm8k/modal_p2_b200_gsm8k.py`: added `"\nQuestion:"` / `"\n\nQuestion"` stop string and pre-grading truncation, added an untimed decode warmup pass, rotated mode order, and excluded the 100 untimed prefill tokens from decode `tok/s` and `J/tok`.
- `colab_ouro26b_gsm8k_eval.ipynb`: fixed `run_batched` to allocate `SlotCache` once outside the batch loop identically to `run_fscpq`.
- `benchmarks/modal_h100_b200/modal_fscpq_bench.py`, `benchmarks/modal_p3_b200_stress/modal_p3_b200_stress.py`, `benchmarks/modal_p1_h200/modal_p1_multi_h100.py`: removed the false `"matching Gate 2"` comment and added explicit comments documenting synthetic exit depths (`E[k]=2.40`), noise KV caches, and shared-depth microbatches.
- Added two self-contained, incremental-save Kaggle T4 rerun notebooks (CPU smoke-tested):
  - `kaggle_t4_rerun_gsm8k_100q.ipynb` (100 GSM8K questions 0–99, 2-shot greedy, `"\nQuestion:"` stop string, warmup, rotated mode order, 3 repeats, Static/Barrier/FS-CPQ at `tau=0.5, 0.7`).
  - `kaggle_t4_rerun_gate2_serving_power.ipynb` (Gate 2 & 2B speed, step/token P99 latency, and 20 Hz NVML power with identical `SlotCache` allocation, warmup, rotated mode order, and 3 repeats).

## 3. Follow-up Review Fixes (29 December 2026)

- Updated the README, Figures 6–11 (or their captions), Section 7.6, 4-GPU node power terminology, and Section 9 Disclosures to match the errata above. Regenerated Figures 6, 7, 8, 9, and 11 from the unchanged raw JSON data.
- The longer captions moved Figure 10 from page 24 to page 25 and Figure 11 from page 25 to page 26. Some later content also shifted by one page; the page references in the original lists above refer to the previous audit-revised PDF.

## 4. Remaining Minor Fixes (29 December 2026)

- Marked the B=64 MFU values in Section 7.4 (p. 18) as superseded pending rerun because they are computed from the Gate 2B throughputs affected by the SlotCache bug.
- Added plot_audit_figures.py to regenerate Figures 6, 7, 8, 9, and 11 on CPU, and changed the Figure 7 label from "FS-CPQ (Ours)" to "FS-CPQ".
- Removed the unused earlier gate2_gsm8k_chart.png, clarified the benchmark comments and license descriptions, and fixed two underfull lines in the Table 13 caption and Reference [40]. The page count remains 32, and pagination is unchanged from the previous audit-revised PDF.

## 5. Final Check Fixes (29 December 2026)

- Restored the end of `benchmarks/modal_h100_b200/modal_fscpq_bench.py`, which commit `a8ba28e` accidentally removed, from `v1-submitted-jmld-2026-12-27`, keeping the audit disclosure comments.
- **Restored script:** `benchmarks/modal_p3_b200_stress/modal_p3_b200_stress.py` was truncated on 26 December 2026 by a partial read-and-rewrite edit. The second B200 run used the truncated script, so `b200_scale_stress.json` was assembled by hand from the run logs (Parts A and B from the second run, the drift check from the first run); the printed values match the logs and no numbers were changed. Earlier wording calling it raw output of the full run was wrong. On 1 January 2027 the missing ending of this script was restored on GitHub. The current script ends by saving JSON. The earlier truncation note is kept.
- Adjusted only the layout of Figure 5 to separate overlapping labels and added its plotting script, `make_fig5_t4_ouro.py`. No plotted data changed.
- Added `ts_fb_esrl_prototype.py`, `arc_adaptive_exit_benchmark.py`, the two Kaggle T4 rerun notebooks, and `make_fig5_t4_ouro.py` to the MIT examples in `LICENSE`.


## 6. Current paper numbering (1 January 2027)

The sections above are the 29 December 2026 errata record. They are kept unchanged, including the 32-page count and the table and figure numbers used on that date.

The current paper is 45 pages. Fitting Figure 13 onto the power-window page filled the blank lower half of that page. That layout change removed no paper content, and the current paper remains 45 pages.

The new GPU vLLM table and graph are now numbered. They are Table 18 and Figure 16. The CPU vLLM table remains Table 17, and the CPU vLLM graph remains Figure 15.

Because those two items are now numbered, later table and figure numbers are one higher than before that numbering. Current numbers for items named in the old record:

- Gate 2 batched serving is Table 7 and Figure 7. Gate 2B batched serving is Table 12 and Figure 11.
- The old H100 table is Table 19, the old B200 table is Table 20, and the old H100/B200 graph is Figure 17.
- The old B200 GSM8K table is Table 23 and the old B200 GSM8K graph is Figure 20.
- The old B200 scale-stress tables are Table 25 and Table 26, and the old stress graph is Figure 22.
- The old 4-GPU table is Table 29 and the old 4-GPU graph is Figure 25. The old run recorded 4× NVIDIA H200. The later 4-GPU rerun recorded 4× NVIDIA H100 80GB HBM3.
- The stop-string TS-FB-ESRL table is Table 31, and the kept old TS-FB-ESRL graph is Figure 27.
- The old ARC table is Table 34. The old ARC energy saving is 13.95%. The later ARC rerun gives 14.08%.
