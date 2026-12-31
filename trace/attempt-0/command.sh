# attempt 0 (setup) on TPU VM issta-v5e1, working directory ~/mlact; run as: bash ~/mlact/tpu_setup.sh
# tpu_setup.sh: fresh Python 3.12 venv with torch_tpu 0.3.0 + the original requirements (torch kept at the torch_tpu-matching version)
set -x
mkdir -p ~/mlact && cd ~/mlact
which python3.12 || (sudo apt-get update -q && sudo apt-get install -y -q python3.12 python3.12-venv) || ~/.local/bin/uv python install 3.12
rm -rf venv; (python3.12 -m venv venv || ~/.local/bin/uv venv --python 3.12 --seed venv) && . venv/bin/activate || { echo SETUP_FAILED; exit 1; }
python --version
[ -d repo ] || git clone -q https://github.com/Sunhui26yeah/ml-act-torchTPU-run.git repo; cd repo && git fetch -q && git checkout -q -f origin/main && git rev-parse HEAD
pip install -q -U pip setuptools wheel || { echo SETUP_FAILED; exit 1; }
pip install -q torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu || { echo SETUP_FAILED; exit 1; }
TV=$(python -c "import torch;print(torch.__version__.split('+')[0])")
pip install -q -r requirements.txt "torch==$TV" --extra-index-url https://download.pytorch.org/whl/cpu || { echo SETUP_FAILED; exit 1; }
python -c "import torch,torch_tpu,transformers; print(torch.__version__,transformers.__version__); x=torch.ones(3,device='tpu'); print((x+1).cpu())" || { echo SETUP_FAILED; exit 1; }
pip freeze > ~/mlact/pip_freeze.txt; echo SETUP_OK
