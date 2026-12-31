# MIGRATION_LOG — ml-act (TorchTPU run-only)

## Machines (verified 2026-12-31T22:2xZ with `gcloud ... describe`)

| Role | Name | Zone | Accelerator | Runtime / image |
|---|---|---|---|---|
| TPU (target) | issta-v5e1 | us-south1-a | v5litepod-1 (TPU v5e, 1x1, 16 GB HBM) | runtimeVersion `v2-alpha-tpuv5-lite`; Ubuntu, Python 3.10.12 |
| GPU (reference) | issta-g2 | us-east4-a | g2-standard-8, 1× NVIDIA L4 (23034 MiB) | Deep Learning VM image (c2d-dl-platform, CUDA 12.9, Ubuntu 22.04, py310) |

## Decisions and permissions

- 2026-12-31: The chosen experiment (Gemma2-2B toxicity, Table 2) needs the gated `google/gemma-2-2b` checkpoint; no Hugging Face token exists locally or on either VM. Requested access by email (subject `[ml-act] Permission: gated google/gemma-2-2b ...`). Both VMs stopped while waiting. Fallback if declined: GPT-2 on the same pipeline.
- 2026-12-31T22:37:54Z: Permission granted. First token check returned 403 (E1, #1: account not yet authorized); after the user accepted the Gemma license and enabled gated-repo access, HTTP 200. Proceeding with candidate 1 (Gemma2-2B).

## Attempts

| # | Type | PR | Issue | Outcome |
|---|---|---|---|---|
