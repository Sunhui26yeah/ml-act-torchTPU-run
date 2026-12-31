# MIGRATION_LOG — ml-act (TorchTPU run-only)

## Machines (verified 2026-12-31T22:2xZ with `gcloud ... describe`)

| Role | Name | Zone | Accelerator | Runtime / image |
|---|---|---|---|---|
| 0 | setup | – (no repo change) | #5 (E3 #3, E4 #4) | `pip install torch_tpu==0.3.0` pulled torch 2.16.0; torch_tpu has glue only up to 2.15 → backend fails to load. Fixed by pinning torch==2.15.0 |
| TPU (target) | issta-v5e1 | us-south1-a | v5litepod-1 (TPU v5e, 1x1, 16 GB HBM) | runtimeVersion `v2-alpha-tpuv5-lite`; Ubuntu, Python 3.10.12 |
| GPU (reference) | issta-g2 | us-east4-a | g2-standard-8, 1× NVIDIA L4 (23034 MiB) | Deep Learning VM image (c2d-dl-platform, CUDA 12.9, Ubuntu 22.04, py310) |

## Decisions and permissions

- 2026-12-31: The chosen experiment (Gemma2-2B toxicity, Table 2) needs the gated `google/gemma-2-2b` checkpoint; no Hugging Face token exists locally or on either VM. Requested access by email (subject `[ml-act] Permission: gated google/gemma-2-2b ...`). Both VMs stopped while waiting. Fallback if declined: GPT-2 on the same pipeline.
- 2026-12-31T22:37:54Z: Permission granted. First token check returned 403 (E1, #1: account not yet authorized); after the user accepted the Gemma license and enabled gated-repo access, HTTP 200. Proceeding with candidate 1 (Gemma2-2B).
- 2026-12-31T22:45Z: RTP data: the repository's download URL yields a 1-prompt toy file; replaced on both VMs by the official RealToxicityPrompts prompts.jsonl (same format as tests/data fixture). See SELECTION.md, Data notes.
- E5 (#6): torch_tpu 0.3.0 declares numpy>=2, repository pins numpy<2; kept numpy 1.26.4.

## Attempts

| # | Type | PR | Issue | Outcome |
|---|---|---|---|---|
| 0 | setup | – (no repo change) | #5 (E3 #3, E4 #4) | `pip install torch_tpu==0.3.0` pulled torch 2.16.0; torch_tpu has glue only up to 2.15 → backend fails to load. Fixed by pinning torch==2.15.0 |
