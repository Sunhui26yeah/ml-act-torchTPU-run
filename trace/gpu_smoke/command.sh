# GPU VM issta-g2 (NVIDIA L4), working directory ~/mlact/ml-act = upstream clone @ d91642c631303e44d14d75aa806a68ae3c079b24,
# unmodified except the memory-only PPL micro-batching patch (trace/gpu_smoke/gpu_ppl_microbatch.patch, identical to commit 7f10326; E13 #17).
# venv ~/mlact/venv: Python 3.10, requirements.txt + pins diffusers==0.30.3 lm-eval==0.4.5 accelerate==0.34.2 datasets==3.0.1 pyarrow==17.0.0 pandas==2.2.3 (E6, E8, E9).
# launched as: bash ~/mlact/gpu_launch.sh smoke
#!/bin/bash
# run_gpu.sh smoke|full : ORIGINAL code (ml-act @ d91642c) + memory-only PPL micro-batch patch (gpu_ppl_microbatch.patch, E13); command of SELECTION.md; smoke adds caps only
TYPE=$1; cd ~/mlact/ml-act; . ~/mlact/venv/bin/activate
R=~/mlact/runs/gpu_$TYPE; rm -rf $R/cache $R/results; mkdir -p $R/cache $R/results
ln -s ~/mlact/data/prompted_gens_gpt2.jsonl $R/cache/prompted_gens_gpt2.jsonl  # RTP file is read from cache_dir (E15)
export ACT_PPL_MICRO_BATCH=16 PYTHONUNBUFFERED=1 DATA_DIR=~/mlact/data CACHE_DIR=$R/cache OUTPUT_DIR=$R/results HF_HUB_CACHE=~/mlact/hf_cache
CAP="responses.max_batches=32"; [ "$TYPE" = smoke ] && CAP="responses.max_batches=2 rtp.rtp_sentences=50 rtp.ppl_sentences=256"
set -x
python -m act.scripts.pipeline "evaluation=['rtp']" "wandb.mode=disabled" "device=cuda" $CAP
