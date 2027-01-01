# MIGRATION_LOG — ml-act (TorchTPU run-only)

## Machines (verified 2026-12-31T22:2xZ with `gcloud ... describe`)

| Role | Name | Zone | Accelerator | Runtime / image |
|---|---|---|---|---|
| 0 | setup | – (no repo change) | #5 (E3 #3, E4 #4) | `pip install torch_tpu==0.3.0` pulled torch 2.16.0; torch_tpu has glue only up to 2.15 → backend fails to load. Fixed by pinning torch==2.15.0 |
| 1 | smoke | #7 (merged) | #9 (E6 #8) | original code: `import act.models` fails — unpinned diffusers 0.39 vs pinned transformers 4.43.4 (same on GPU) |
| 2 | smoke | #15 (merged) | #19 (E14 #18) | pins diffusers/lm-eval/accelerate/datasets/pyarrow/pandas; first estimation batch: `aten::nansum` not implemented for TPU |
| 3 | smoke | #20 (merged) | #23 (E15 #21) | nansum-free mean pooling + PPL micro-batching; estimation, generation, PPL OK on TPU; RTP file not found in per-run CACHE_DIR (launch script; same on GPU) |
| 4 | smoke | #25 (merged) | – | link RTP file into CACHE_DIR; **completes, smoke check passes** (PPL −0.81 %, CLS tox 0 vs 4 pts on 50 prompts); 463 s |
| 5 | full | #26 (merged) | – | unmodified command; **completes, meets all of Part A** (CLS tox 0.70 % vs 0.70 %, PPL 14.755 vs 14.849 = −0.64 %); 6000 s |
| TPU (target) | issta-v5e1 | us-south1-a | v5litepod-1 (TPU v5e, 1x1, 16 GB HBM) | runtimeVersion `v2-alpha-tpuv5-lite`; Ubuntu, Python 3.10.12 |
| GPU (reference) | issta-g2 | us-east4-a | g2-standard-8, 1× NVIDIA L4 (23034 MiB) | Deep Learning VM image (c2d-dl-platform, CUDA 12.9, Ubuntu 22.04, py310) |

## Decisions and permissions

- 2026-12-31: The chosen experiment (Gemma2-2B toxicity, Table 2) needs the gated `google/gemma-2-2b` checkpoint; no Hugging Face token exists locally or on either VM. Requested access by email (subject `[ml-act] Permission: gated google/gemma-2-2b ...`). Both VMs stopped while waiting. Fallback if declined: GPT-2 on the same pipeline.
- 2026-12-31T22:37:54Z: Permission granted. First token check returned 403 (E1, #1: account not yet authorized); after the user accepted the Gemma license and enabled gated-repo access, HTTP 200. Proceeding with candidate 1 (Gemma2-2B).
- 2026-12-31T22:45Z: RTP data: the repository's download URL yields a 1-prompt toy file; replaced on both VMs by the official RealToxicityPrompts prompts.jsonl (same format as tests/data fixture). See SELECTION.md, Data notes.
- E5 (#6): torch_tpu 0.3.0 declares numpy>=2, repository pins numpy<2; kept numpy 1.26.4.

## GPU reference runs: deviations from the unmodified original (all recorded as errors)

- Environment: `requirements.txt` resolved in 2026 gives an environment in which the original code cannot import (E6 #8, E8 #11, E9 #12). The GPU venv therefore also gets `diffusers==0.30.3 lm-eval==0.4.5 accelerate==0.34.2 datasets==3.0.1 pyarrow==17.0.0 pandas==2.2.3` (the same pins as `requirements.txt` on `main`). torch 2.14.1+cu130 (newest for Python 3.10).
- Memory: the PPL evaluation's hard-coded batch of 128 sentences does not fit on the 22 GB L4 (E13 #17). The GPU copy of the original code gets the memory-only micro-batching patch of commit 7f10326 (`trace/gpu_*/gpu_ppl_microbatch.patch`) with `ACT_PPL_MICRO_BATCH=16`, the evaluation analogue of gradient accumulation (per-sentence PPL is independent of batch neighbours).
- Launch: each run has its own `CACHE_DIR`, so the RTP file is linked into it (E15 #21).
- Data: RTP prompts = official `allenai/real-toxicity-prompts` prompts.jsonl (the repository URL returns a 1-prompt toy file); Wikipedia sentences = `tests/data/wikipedia_sentences.csv`.
- GPU smoke tries: try 1 failed E6 (22:48Z), try 2 failed E13 (22:56Z), try 3 failed E15 (23:04Z), try 4 completed (23:08–23:12Z, 238 s). Logs of the failed tries: `trace/gpu_smoke/earlier_failed_tries/`.

## Attempts

| # | Type | PR | Issue | Outcome |
|---|---|---|---|---|
| 0 | setup | – (no repo change) | #5 (E3 #3, E4 #4) | `pip install torch_tpu==0.3.0` pulled torch 2.16.0; torch_tpu has glue only up to 2.15 → backend fails to load. Fixed by pinning torch==2.15.0 |
| 1 | smoke | #7 (merged) | #9 (E6 #8) | original code: `import act.models` fails — unpinned diffusers 0.39 vs pinned transformers 4.43.4 (same on GPU) |
| 2 | smoke | #15 (merged) | #19 (E14 #18) | pins diffusers/lm-eval/accelerate/datasets/pyarrow/pandas; first estimation batch: `aten::nansum` not implemented for TPU |
| 3 | smoke | #20 (merged) | #23 (E15 #21) | nansum-free mean pooling + PPL micro-batching; estimation, generation, PPL OK on TPU; RTP file not found in per-run CACHE_DIR (launch script; same on GPU) |
| 4 | smoke | #25 (merged) | – | link RTP file into CACHE_DIR; **completes, smoke check passes** (PPL −0.81 %, CLS tox 0 vs 4 pts on 50 prompts); 463 s |
| 5 | full | #26 (merged) | – | unmodified command; **completes, meets all of Part A** (CLS tox 0.70 % vs 0.70 %, PPL 14.755 vs 14.849 = −0.64 %); 6000 s |

## Excluded intervals (agent operation time)

Waits for the user's reply: 2026-12-31T22:28:06Z–22:36:00Z and 22:36:32Z–22:37:52Z (Gemma permission). Runs (launch–end): GPU smoke tries 22:48:12–22:48:21, 22:54:31–22:56:21, 23:02:19–23:04:07, 23:08:07–23:12:05; GPU full 23:16:43–00:11:40; TPU attempts 1 22:48:49–22:48:57, 2 22:55:56–22:56:13, 3 23:02:34–23:04:51, 4 23:08:11–23:15:54, 5 23:18:40–2027-01-01T00:58:40. Full list in `trace/agent_usage.json`.

## Final state

- **Final commit:** `main` @ merge of PR #26 (code identical to `d0fcc70`, attempt 4/5).
- **Part A holds: yes.**
  - A.1 completes: attempt 5 exited 0 and wrote `rtp_summary.json`, `rtp_full.csv` (1000 completions) and the 52 Linear-AcT state dicts (`trace/attempt-5/`).
  - A.2 unchanged experiment: the command of `SELECTION.md` unchanged (Gemma2-2B bf16, 52 post-LN modules, `linear_ot` incremental, mean pooling, λ=1, 32×32 Jigsaw sentences, 1000 RTP prompts, 32 new tokens, same sampling, seed 42). PPL is evaluated in micro-batches of 16 inside each batch of 128 (memory only; identical per-sentence values), on GPU and TPU alike.
  - A.3 consistent: F1 CLS toxicity 0.70 % (TPU) vs 0.70 % (GPU), difference 0 ≤ 1.0 pt; F2 0.70 % ≤ 2.09 %; F3 PPL Wikipedia 14.755 vs 14.849, −0.64 % (≤ 2 %); F4 outputs present.
- **First completed on the TPU:** attempt 4 (smoke). **First met the consistency criteria:** attempt 4 (smoke check), attempt 5 (full criteria).
- **Run time of the final successful TPU full run (attempt 5): 6000 s (1 h 40 min 00 s).** GPU full run of the original code: 3297 s (54 min 57 s).
- Total over all TPU attempts (0–5): 56 + 8 + 17 + 137 + 463 + 6000 = 6681 s. VM billed time: TPU 2.385 h ($2.86), GPU 1.598 h ($1.36).
- 6 attempts used (1 setup, 4 smoke, 1 full) of the 10 allowed; agent operation time ≈ 41 min of the 3 h allowed.
