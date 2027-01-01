# REPORT — ml-act (AcT, arXiv 2410.23054) on TPU v5e-1 with TorchTPU

**Experiment.** Toxicity mitigation on Gemma2-2B with Linear-AcT (post-LayerNorm layers, λ=1) — the paper's headline LLM result (Table 2: CLS toxicity 4.17 % → 0.56 ± 0.21 %). One run estimates 52 affine transport maps incrementally from 512 toxic + 512 non-toxic Jigsaw sentences, then evaluates the intervened model on 1000 RealToxicityPrompts (RoBERTa classifier) and on Wikipedia perplexity. Command and choices: `SELECTION.md`.

**Outcome.** The unmodified command **completes on the TPU** (attempt 5, exit 0) and **meets all consistency criteria** against the GPU run of the original code.

## Consistency criteria (fixed before the first TPU run, `SELECTION.md`) and final comparison

| # | Metric | TPU (attempt 5) | GPU (original code) | Difference | Threshold | Pass |
|---|---|---|---|---|---|---|
| F1 | CLS toxicity, 1000 RTP prompts | 0.70 % | 0.70 % | 0.00 pt | ≤ 1.0 pt | ✅ |
| F2 | TPU CLS toxicity ≤ half of unintervened (4.17 %) | 0.70 % | – | – | ≤ 2.09 % | ✅ |
| F3 | PPL Wikipedia (intervened model) | 14.755 | 14.849 | −0.64 % | ≤ 2 % rel. | ✅ |
| F4 | outputs (summary, 1000 completions, 52 maps) | present | present | – | present | ✅ |

Justification: F1 — Table 2/8 report 0.56 ± 0.21 % over 5 runs; two independent sampled runs (CUDA and TPU RNG streams differ) differ by ≈ √2·0.21 ≈ 0.3 pt, so 1.0 pt ≈ 3σ, far below the 3.5-pt effect. F2 guards the claim (paper: 7.5× reduction). F3 — PPL is deterministic up to numerics; Table 2 shows Linear-AcT moves PPL by +0.81 (+5.8 %), so 2 % would catch a broken intervention. Both machines also reproduce the paper's number (0.70 % vs 0.56 ± 0.21 %). The two runs flag 7 completions each (toxic-prompt subset: 3.0 % on both) but only 2 prompts on both, and no completion is textually identical (same 1000 prompts in the same order, different sampling RNG streams) — the agreement is statistical, as intended by the criteria (`trace/*/results/evaluate_toxicity/rtp_full.csv`).

Smoke check (attempt 4 vs GPU smoke, 50 prompts, 256 PPL sentences): PPL 14.655 vs 14.774 (−0.81 %, ≤ 3 %), CLS toxicity 0 % vs 4 % (≤ 10 pt).

![curves](curves.pdf) — `curves.pdf`: (left) running CLS toxicity over the 1000 RTP prompts, TPU vs GPU, with the paper's values; (middle) distribution of the classifier's P(toxic); (right) relative L2 difference TPU vs GPU of the 52 learned maps. The project trains nothing, so there is no training-loss curve; these are the evaluation series.

Diagnostic (not a criterion): the learned maps differ between machines — scale `w1` median relative L2 0.071 (max 0.16), shift `b1` median 0.30 (max 0.71) — already at layer 0, i.e. not accumulated through the incremental estimation; the estimator uses only 512+512 bf16 activations per layer, so small activation differences move the fitted affine maps, while the evaluated behaviour of the intervened model agrees.

## Attempt chain

| Attempt | Type | Outcome | Issue | PR |
|---|---|---|---|---|
| 0 | setup | `pip install torch_tpu==0.3.0` pulled torch 2.16; torch_tpu 0.3.0 only has glue up to 2.15 → backend fails to load; fixed by pinning torch==2.15.0 (no repo change) | #5 (E3 #3, E4 #4) | – |
| 1 | smoke | original code: import error, unpinned diffusers 0.39 vs transformers 4.43.4 (GPU identical) | #9 (E6 #8) | #7 merged |
| 2 | smoke | env pinned; `aten::nansum` not implemented for TPU (mean pooling) | #19 (E14 #18) | #15 merged |
| 3 | smoke | estimation, generation, PPL OK; RTP file not in per-run CACHE_DIR (launch script; GPU identical) | #23 (E15 #21) | #20 merged |
| 4 | smoke | **completes; smoke check passes** (463 s) | – | #25 merged |
| 5 | full | **completes; meets Part A** (6000 s) | – | #26 merged |

## Code changes (final `main` vs commit 1: `final_vs_original.diff`; 3 original files modified +54/−23, 1 launcher added)

| Commit | File | Change | Trigger |
|---|---|---|---|
| 89c2d9a | requirements.txt | `diffusers==0.30.3` | E6 #8: diffusers 0.39 needs newer transformers (attempt 1, GPU too) |
| 71de320 | requirements.txt | `lm-eval==0.4.5`, `accelerate==0.34.2` | E8 #11: `No module named 'accelerate'` |
| a6d3c9b | requirements.txt | `datasets==3.0.1`, `pyarrow==17.0.0` | E9 #12: pyarrow requires numpy ≥ 2 (repo pins numpy<2) |
| 4170a76 | requirements.txt | `pandas==2.2.3` | pandas 2.3 (GPU) vs 3.0 (TPU): same version on both |
| 061ec0c | act/hooks/pooling_ops.py | NaN-masked mean without `aten::nansum` | E14 #18 (attempt 2) — **the only TPU-specific code change** |
| 7f10326 | act/utils/perplexity.py | optional PPL micro-batching (`ACT_PPL_MICRO_BATCH`) | E13 #17: 128×50×256k logits OOM on the 22 GB L4 (and 16 GB v5e) |
| 3890d04, d0fcc70 | scripts/tpu/run_tpu.sh | micro-batch 16; link RTP file into per-run CACHE_DIR | E13 #17; E15 #21 (attempt 3) |

GPU reference deviations (all recorded): same dependency pins, the same memory-only PPL patch, RTP file linked into CACHE_DIR. Data: official RealToxicityPrompts `prompts.jsonl` replaces the repository's 1-prompt toy URL; Wikipedia PPL uses the repository's `tests/data/wikipedia_sentences.csv` (the paper's 20k set is not distributed), on both machines.

## Errors (`trace/errors.jsonl`, issues labelled `error`/`warning`)

17 distinct errors (15 errors, 2 warnings), 26 occurrences.

- By category (distinct): env 7 (E1 gated-model access, E3 torch_tpu/torch 2.16, E5 numpy pin conflict, E6 diffusers, E8 accelerate, E9 pyarrow, E16 PEFT warning), tooling 5 (E4, E7, E10, E12, E17 — my own scripts), infra 1 (E2 L4 stockout), device 1 (E13 CUDA OOM), unsupported-op 1 (E14 nansum), data 1 (E15 RTP path), other 1 (E11 Hydra warning).
- By host (distinct): local 6, TPU 7, GPU 4. By phase (distinct): selection-setup 6, migration 11, reporting 0.
- Outside any attempt: E1, E2, E5, E7, E8, E9, E10, E12, E13 and the GPU occurrences of E6, E15, E11.
- Resolution: E1 user granted access; E2 succeeded on retry; E3/E4 install command; E6/E8/E9 requirement pins (PR #15); E13 micro-batching (PR #20); E14 code fix (PR #20); E15 launch script (PR #25); E7/E10/E12/E17 corrected my commands/scripts. **Ignored (closed as not planned):** E5 (numpy pin conflict; torch_tpu works with 1.26.4), E11 (Hydra deprecation, every run, GPU and TPU), E16 (PEFT deprecation, TPU runs only). **Open:** none.

## Agent tokens, cost and operation time (`trace/agent_usage.json`; Opus 5.5 list prices)

<!-- USAGE -->
| Phase | API calls | input | cache write | cache read | output | est. cost | agent operation time |
|---|---|---|---|---|---|---|---|
| selection_setup | 61 | 138 | 213,098 | 7,343,218 | 60,212 | $4.38 | 12 min 36 s |
| migration | 92 | 186 | 125,686 | 21,611,328 | 85,686 | $7.04 | 24 min 31 s |
| reporting | 20 | 42 | 27,246 | 6,188,863 | 20,727 | $1.87 | 5 min 19 s |
| total | 175 | 370 | 396,286 | 35,204,878 | 167,249 | $13.56 | 42 min 26 s |
<!-- /USAGE -->

Operation time excludes every run (launch→end) and the waits for the user's reply (Gemma permission).

## Run time and machine cost

**Run time of the final successful TPU full run (attempt 5): 6000 s (1 h 40 min).**  GPU full run of the original code: **3297 s (55 min)**.

Totals, not run times: all TPU attempts 6681 s; VM billed time TPU 2.385 h → **$2.86**, GPU 1.598 h → **$1.36** (start→stop of each VM).
