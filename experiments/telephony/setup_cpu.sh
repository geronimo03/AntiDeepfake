#!/usr/bin/env bash
# Isolated Linux x86-64 CPU setup for the telephony experiment only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset PYTHONPATH PYTHONHOME
export PIP_DISABLE_PIP_VERSION_CHECK=1
env_dir="$PWD/.venv-telephony"
python3.10 -c 'import sys; assert sys.version_info[:2] == (3, 10)'
if ! mkdir "$env_dir"; then
    echo "Need a new $env_dir directory. Existing environments are left untouched." >&2
    exit 1
fi
printf '*\n' > "$env_dir/.gitignore"
python3.10 -m venv "$env_dir"
py="$env_dir/bin/python"

# OmegaConf 2.0.6 uses legacy metadata rejected by pip >= 24.1.
"$py" -m pip install pip==24.0 setuptools==70.3.0 wheel==0.44.0
"$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0+cpu torchaudio==2.6.0+cpu
"$py" -m pip install numpy==1.26.4 scipy==1.13.1 soundfile==0.13.1 \
    safetensors==0.5.3 Cython==0.29.37 omegaconf==2.0.6 hydra-core==1.0.7 \
    filelock sympy==1.13.1 fsspec networkx jinja2 typing-extensions packaging \
    tqdm bitarray regex sacrebleu matplotlib==3.10.0

# Only the Python Wav2Vec2 path is needed. Verify the source archive before
# metadata processing and skip the optional Fairseq native extensions.
"$py" -m pip download --no-build-isolation --no-deps --no-binary fairseq \
    --dest "$env_dir" --require-hashes -r /dev/stdin <<'REQ'
fairseq==0.12.2 --hash=sha256:34f1b18426bf3844714534162f065ab733e049597476daa35fffb4d06a92b524
REQ
tar -xzf "$env_dir/fairseq-0.12.2.tar.gz" -C "$env_dir"
site_dir=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$env_dir/fairseq-0.12.2" > "$site_dir/fairseq.pth"
"$py" -m pip check
"$py" -c 'import fairseq, torch, torchaudio, soundfile, safetensors; from models.W2V import Model; print("Fairseq", fairseq.__version__, "Torch", torch.__version__)'
echo 'From the repository root, run source .venv-telephony/bin/activate'
