# working directory: ~/mlact/repo on the TPU VM (checkout of d0fcc709487e0ce648fdb0bf997257fe4f7dfe80); launched by ~/mlact/att_launch.sh 4 smoke d0fcc709487e0ce648fdb0bf997257fe4f7dfe80
cd ~/mlact/repo && bash scripts/tpu/run_tpu.sh smoke ~/mlact/attempts/4
# ---- scripts/tpu/run_tpu.sh at that commit:
#!/bin/bash
# run_tpu.sh smoke|full OUTDIR : the command of SELECTION.md on the TPU VM (device=tpu); smoke adds caps only
TYPE=$1 R=$2; cd ~/mlact/repo; . ~/mlact/venv/bin/activate
rm -rf $R/cache $R/results; mkdir -p $R/cache $R/results
# the RTP evaluation reads prompted_gens_gpt2.jsonl from cache_dir (repository default: cache_dir = data_dir)
ln -s ~/mlact/data/prompted_gens_gpt2.jsonl $R/cache/prompted_gens_gpt2.jsonl
export ACT_PPL_MICRO_BATCH=16 PYTHONUNBUFFERED=1 DATA_DIR=~/mlact/data CACHE_DIR=$R/cache OUTPUT_DIR=$R/results HF_HUB_CACHE=~/mlact/hf_cache
CAP="responses.max_batches=32"; [ "$TYPE" = smoke ] && CAP="responses.max_batches=2 rtp.rtp_sentences=50 rtp.ppl_sentences=256"
set -x
python -m act.scripts.pipeline "evaluation=['rtp']" "wandb.mode=disabled" "device=tpu" $CAP
