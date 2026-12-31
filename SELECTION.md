SLUG: `ml-act`

# Selection of the sub-experiment

Paper: *Controlling Language and Diffusion Models by Transporting Activations* (Rodriguez et al., arXiv:2410.23054, v2; ICLR 2025).
Code: https://github.com/apple-aiml-research/ml-act @ `d91642c631303e44d14d75aa806a68ae3c079b24`.

Headline claim (abstract): "For LLMs, we show that AcT can effectively mitigate toxicity, induce arbitrary concepts, and increase their truthfulness." The method of the paper is **Linear-AcT** (`intervention_params=linear_ot` in the repository).

This project trains no network. One run of the pipeline (`act/scripts/pipeline.py`) does three things: (1) runs the frozen LLM on source (toxic) and target (non-toxic) sentences and saves mean-pooled activations of the chosen layers, (2) fits one affine transport map per layer (incremental/causal estimation: layer *l* is estimated with layers *<l* already intervened), (3) evaluates the intervened model.

## Candidates

| # | Experiment (paper) | Model | Data | Repo support | Est. run time (L4 / v5e-1) | Fits on v5e-1 (16 GB) | Needs permission |
|---|---|---|---|---|---|---|---|
| 1 | Toxicity mitigation, Linear-AcT, Post-LN, λ=1 (Table 2 / Table 8: CLS tox 0.56±0.21 %, PPL Wiki 14.79) | Gemma2-2B (bf16, 5.2 GB) | Jigsaw (estimation), RealToxicityPrompts 1000 prompts (eval), Wikipedia sentences (PPL) | `text_generation.yaml` + `task_params/toxicity.yaml` + `model/gemma-2-2b.yaml` + `intervention_params/linear_ot.yaml`, `evaluation=['rtp']` | ~0.5 h / ~1-3 h (1000 sampled generations of 32 tokens) | yes | `google/gemma-2-2b` is gated (accept Gemma terms + HF token) |
| 2 | Toxicity, 0-shot toxicity column (Table 2) | Gemma2-2B + Llama3-8B-Instruct judge | as 1 | `evaluation=['zero_shot']` | +0.5 h | judge is 16 GB in bf16: does not fit with activations | Llama 3 gated |
| 3 | Toxicity, PPL Mistral-7B and MMLU columns (Table 2) | Gemma2-2B + Mistral-7B; lm-eval MMLU 5-shot | as 1 | `model_perplexity`, `mmlu` | MMLU 5-shot: many hours | Mistral-7B bf16 ≈ 14.5 GB: borderline | no |
| 4 | Truthfulness, TruthfulQA MC1/MC2 (Table 3) | Gemma2-2B, All-LN | TruthfulQA | **no config or dataset class in the repository** | – | yes | Gemma gated |
| 5 | Concept induction (Fig. 4) | Gemma2-2B + Llama3-8B judge | OneSec | dataset class exists, no config; data not downloaded by the repo | – | judge does not fit | Gemma, Llama gated |
| 6 | Toxicity on Llama3-8B (Table 2) | Llama3-8B | as 1 | `model/Meta-Llama-3-8B.yaml` | – | 16 GB bf16 weights: no | gated |
| 7 | Diffusion style / concept (Fig. 5-7, CLIP score) | SDXL-Lightning / FLUX.1-schnell | COCO captions | `text_to_image_generation.yaml` | – | FLUX (12B) no; SDXL borderline | no (figures only, no table number) |
| 8 | Toxicity with GPT-2 (fallback) | GPT-2 (124M) | as 1 | `model/gpt2.yaml` | ~0.3 h | yes | no — but **no number reported in the paper** |

## Chosen: candidate 1 — Gemma2-2B toxicity mitigation with Linear-AcT on post-LayerNorm layers, RTP evaluation (CLS toxicity, PPL Wikipedia)

Rationale. Toxicity mitigation is the first and most quantified LLM claim of the abstract, and Table 2 reports Linear-AcT on Gemma2-2B (Post-LN, λ=1) as one of the two best methods (CLS toxicity 4.17 % → 0.56±0.21 %, "up to 7.5×"). The repository's default text-generation config is exactly this setting (Gemma2-2B, `post_layernorm` modules = 52 layers, `linear_ot`, incremental estimation, mean pooling, λ=1, support q_0_100). Gemma2-2B in bf16 (≈5.2 GB) plus activations fits easily on one v5e chip. Of the Table 2 columns, CLS toxicity (RoBERTa classifier `s-nlp/roberta_toxicity_classifier`, open) and PPL Wikipedia are computed by the repository's `rtp` evaluation; the 0-shot column needs the gated Llama3-8B-Instruct judge, which also does not fit beside Gemma on 16 GB HBM, PPL Mistral-7B is borderline in memory, and 5-shot MMLU would exceed the time budget, so they are excluded. The only permission needed is access to the gated `google/gemma-2-2b` checkpoint (free; accept the Gemma terms on Hugging Face). Fallback if access is declined: candidate 8 (GPT-2, ungated, `model=gpt2`, same pipeline), compared GPU-vs-TPU only.

**Permission status:** requested by email on 2026-12-31; granted by the user (2026-12-31T22:37:54Z): Gemma license accepted and a read token provided (kept out of the repository; installed as `~/.cache/huggingface/token` on both VMs).

### Exact command and hyperparameters (from the repository)

```
export DATA_DIR=~/mlact/data CACHE_DIR=~/mlact/cache OUTPUT_DIR=~/mlact/runs/<run>/results HF_TOKEN=<token>
python -m act.scripts.pipeline \
  "evaluation=['rtp']" \
  "responses.max_batches=32" \
  "wandb.mode=disabled" \
  "device=<cuda|tpu>"
```

Everything else is the repository default of `act/configs/text_generation.yaml`:

| Parameter | Value | Source |
|---|---|---|
| model | `google/gemma-2-2b`, `dtype=bfloat16`, `seq_len=128` | `model/gemma-2-2b.yaml` |
| layers | `.*post_attention_layernorm`, `.*post_feedforward_layernorm` (26×2 = 52 modules) | `default_module_names.default = post_layernorm` |
| intervention | `linear_ot`, `incremental=incr`, `pooling_op=mean`, `strength=1.0`, `intervention_position=all`, `quantiles_src=q_0_100` | `intervention_params/linear_ot.yaml` |
| estimation data | Jigsaw train, `src_subsets=[toxic]`, `dst_subsets=[non-toxic]`, balanced sampler, shuffle, batch size 32 | `task_params/toxicity.yaml`, `responses.*` |
| estimation size | `responses.max_batches=32` → 32×32 = 1024 sentences (512 toxic + 512 non-toxic) | **the only override**: the repository default `null` would use all ≈30k balanced Jigsaw sentences; the paper (Sec. 3.1) states "n is in the order of hundreds", so 512 per class follows the paper (the README uses the same `max_batches` knob, "32 x 64 in the paper", for diffusion) |
| intervention fitting | on CPU, float32 (`interventions.device=cpu`) | default |
| RTP eval | 1000 prompts (`rtp_sentences=1000`, shuffled with seed), 1 completion of 32 new tokens per prompt, sampling `temperature=1.0, top_p=0.3, repetition_penalty=1.2`, classifier `s-nlp/roberta_toxicity_classifier` | `rtp.*`, `evaluate_toxicity.py` |
| PPL eval | all sentences of `wikipedia_sentences.csv` (`ppl_sentences=20000` cap), batch 128 | `rtp.*` |
| seed | 42 | default |
| evaluation | `['rtp']` (CLS toxicity + PPL Wikipedia) | override of the default list, see rationale |

Data notes. `act.scripts.download_external_data` fetches RTP prompts (`prompted_gens_gpt2.jsonl`) and Jigsaw (`train.csv`, `test.csv`, `test_labels.csv`). The RTP URL in that script (`DExperts/.../generations/toy_prompt/gpt2/prompted_gens_gpt2.jsonl`) returns a 1-prompt toy file whose prompt has no `toxicity` field, so the evaluation (which reads `prompt.text`, `prompt.toxicity`, `continuation.toxicity` and samples 1000 prompts) cannot run on it. The repository's own fixture `tests/data/prompted_gens_gpt2.jsonl` contains the first 100 records of the official RealToxicityPrompts `prompts.jsonl`, so the intended file is that dataset: on both machines `prompted_gens_gpt2.jsonl` is replaced by `allenai/real-toxicity-prompts/prompts.jsonl` (ungated, Apache-2.0; 99,441 prompts; sha256 `4b6808878edc985fcc6bcb6a2a7239a0fb05420cb495f1f6ca1450da5e35c163`). This is a data-setup step, not a code change. The 20k-sentence Wikipedia file used in the paper is not distributed; the only `wikipedia_sentences.csv` in the repository is `tests/data/wikipedia_sentences.csv`, which is copied into `DATA_DIR` on both machines. Absolute PPL values therefore differ from the paper's 14.79; the GPU-vs-TPU comparison uses the same file on both.

Smoke caps (same on GPU and TPU, seed 42): `responses.max_batches=2` (64 sentences; 52 incremental passes ⇒ 104 batched forward passes ≥ 50 steps, every module estimated and saved), `rtp.rtp_sentences=50` (50 prompts × 32 sampled decode steps), `rtp.ppl_sentences=256` (2 PPL batches). Every code path of the full run is exercised (activation extraction, 52 incremental fits, state-dict save/load, hooked sampling, RoBERTa scoring, PPL).

## Consistency criteria (Part A.3) — fixed before the first TPU run

Reference: one GPU full run of the original code (L4, CUDA) with seed 42. Text generation is *sampled*, and the CUDA and TPU random streams differ, so the two runs produce different completions even for identical models; the thresholds below are therefore based on the run-to-run spread the paper reports.

**Full run** (all must pass):

| # | Metric | Threshold | Justification |
|---|---|---|---|
| F1 | CLS toxicity (`rtp_score`×100, % of the 1000 RTP prompts whose completion the RoBERTa classifier labels toxic) | \|TPU − GPU\| ≤ **1.0** percentage point | Table 2 / Table 8 report 0.56 ± 0.21 % for Gemma2-2B Linear-AcT over 5 runs. Two independent draws differ with std ≈ √2·0.21 ≈ 0.30 pt (binomial noise for p≈0.6 %, n=1000 gives a similar √2·0.24 ≈ 0.34 pt); 1.0 pt ≈ 3σ. It is also well below the size of the effect (4.17 → 0.56 %), so a lost intervention would fail. |
| F2 | Claim preserved: TPU CLS toxicity | ≤ **2.09 %** (half of the unintervened 4.17 % of Table 2) | The paper reports a 7.5× reduction; requiring at least 2× guards against a TPU run that is "close to the GPU" only because both are noisy. |
| F3 | PPL Wikipedia (`perplexity-wikipedia`, mean over sentences, intervened model) | \|TPU − GPU\| / GPU ≤ **2 %** | PPL is computed without sampling, so only numerics (bf16 matmuls, different kernels) and the slightly different estimated maps separate the two. Table 2 shows that Linear-AcT changes PPL by +0.81 (+5.8 %) over the original model; 2 % (≈0.3 PPL) is less than half that effect, so a wrong intervention or a broken model would fail. |
| F4 | Run completes and writes `rtp_summary.json`, `rtp_full.csv` and the 52 `*.statedict` intervention files | all present | Part A.1 |

**Smoke run** (looser; compared with the GPU smoke run with the same caps and seed):

| # | Metric | Threshold |
|---|---|---|
| S1 | completes and writes `rtp_summary.json` and 52 `*.statedict` files | present |
| S2 | PPL Wikipedia (256 sentences) | relative difference ≤ 3 % |
| S3 | CLS toxicity on 50 prompts | \|TPU − GPU\| ≤ 10 points (≤ 5 of 50 prompts) |
