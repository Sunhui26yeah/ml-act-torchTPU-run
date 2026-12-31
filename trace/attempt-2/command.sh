# working directory: ~/mlact/repo on the TPU VM (checkout of 4170a762415234bdf004e93c00c8c70a119e0aca); launched by ~/mlact/att_launch.sh 2 smoke 4170a762415234bdf004e93c00c8c70a119e0aca
cd ~/mlact/repo && bash scripts/tpu/run_tpu.sh smoke ~/mlact/attempts/2
# ---- scripts/tpu/run_tpu.sh at that commit:
#!/bin/bash
# run_tpu.sh smoke|full OUTDIR : the command of SELECTION.md on the TPU VM (device=tpu); smoke adds caps only
TYPE=$1 R=$2; cd ~/mlact/repo; . ~/mlact/venv/bin/activate
rm -rf $R/cache $R/results; mkdir -p $R/cache $R/results
export PYTHONUNBUFFERED=1 DATA_DIR=~/mlact/data CACHE_DIR=$R/cache OUTPUT_DIR=$R/results HF_HUB_CACHE=~/mlact/hf_cache
CAP="responses.max_batches=32"; [ "$TYPE" = smoke ] && CAP="responses.max_batches=2 rtp.rtp_sentences=50 rtp.ppl_sentences=256"
set -x
python -m act.scripts.pipeline "evaluation=['rtp']" "wandb.mode=disabled" "device=tpu" $CAP
