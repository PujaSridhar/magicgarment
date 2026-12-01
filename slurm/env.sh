# Sourced by setup.sh and every job. Change MG_ROOT to move everything big.
# /common/users/$USER has a larger quota than home, and compute nodes see it. /tmp is capped at 3 GB.
export MG_ROOT="${MG_ROOT:-/common/users/$USER/magicgarment}"
export MG_REPO="${MG_REPO:-$MG_ROOT/repo}"
export HF_HOME="${HF_HOME:-$MG_ROOT/hf-cache}"                 # DINOv2-large, about 1.2 GB
export HY3DGEN_MODELS="${HY3DGEN_MODELS:-$MG_ROOT/models}"      # Hunyuan3D-2.1 shape DiT + VAE, about 8 GB
export MG_HY3D_REPO="${MG_HY3D_REPO:-$MG_REPO/third_party/Hunyuan3D-2.1}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$MG_ROOT/pip-cache}"
export TMPDIR="$MG_ROOT/tmp"
export VENV="${VENV:-$MG_ROOT/venv}"
export PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.12}"
export HY3D_COMMIT="82920d643c0dc2f7bfd7255f45f62d386edfe60c"   # the Hunyuan3D-2.1 commit this code was written against
mkdir -p "$MG_ROOT" "$HF_HOME" "$HY3DGEN_MODELS" "$PIP_CACHE_DIR" "$TMPDIR"
