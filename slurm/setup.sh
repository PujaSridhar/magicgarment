#!/bin/bash -l
# Run on a Rutgers login node (iLab), never inside a job. scripts/rutgers.py calls these for you.
#   bash slurm/setup.sh env        venv + Hunyuan3D-2.1 code (about 10 minutes, about 8 GB)
#   bash slurm/setup.sh weights    Hunyuan3D-2.1 shape model + DINOv2-large into the caches (about 9 GB)
#   bash slurm/setup.sh data [PART..]  the MagicGarment zips training needs (cameras Mask RGB Mesh) into data/download
#   bash slurm/setup.sh check      what is in place
# Jobs then run offline from these caches.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
cd "$MG_REPO"

# MagicGarment V1's Google Drive folder holds 13 zips, about 188 GB in all. Training needs four of them (about 49 GB);
# the rest (depth, normals, point clouds, sketches, contours, text) are left on Drive. File ids of the dataset's folder:
declare -A DRIVE_ID=(
  [cameras]=1GjCBzjD2K_Nv650eNWr585nOFMZYcDpl       # 41 KB
  [Mask]=1t3YRkRS5xCoJGVjQuhZJryLZuUhl0lhF          # 0.16 GB
  [RGB]=1NukXZ1JfxkOjIWaLhcnmwxSb1AmeHBBN           # 23.9 GB
  [Mesh]=1sHFTPVkRQALLHabuGBBdVbYs2-Dt8_ur          # 25.3 GB
  [Text]=1vVfFpJx7rLIx-Al8OPLUIQNfQTDa0U8m          # 12 MB, optional
)
declare -A DRIVE_GB=([cameras]=0 [Mask]=1 [RGB]=24 [Mesh]=26 [Text]=0)
DEFAULT_PARTS="cameras Mask RGB Mesh"

free_gb() { df -P -BG "$1" | awk 'NR==2 {gsub("G","",$4); print $4}'; }

driver_cuda() {
  local v
  v="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  [ -n "$v" ] || v="$(srun -G 1 -t 2 nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  echo "${v:-12.8}"
}

torch_index_for_driver() {
  local v major minor tag
  v="$(driver_cuda)"; major="${v%%.*}"; minor="${v#*.}"; minor="${minor%%.*}"
  if [ "$major" -ge 13 ]; then tag=cu130
  elif [ "$major" -eq 12 ] && [ "$minor" -ge 8 ]; then tag=cu128
  elif [ "$major" -eq 12 ] && [ "$minor" -ge 6 ]; then tag=cu126
  else echo "GPU driver supports CUDA $v; PyTorch needs 12.6 or newer" >&2; exit 1
  fi
  echo "https://download.pytorch.org/whl/$tag"
}

case "${1:-check}" in
  env)
    if [ ! -d "$MG_HY3D_REPO/.git" ]; then
      git clone --filter=blob:none https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 "$MG_HY3D_REPO"
    fi
    git -C "$MG_HY3D_REPO" fetch -q origin "$HY3D_COMMIT" 2>/dev/null || true
    git -C "$MG_HY3D_REPO" checkout -q "$HY3D_COMMIT"
    [ -x "$VENV/bin/python" ] || "$PYTHON_BIN" -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    torch_index="${TORCH_INDEX:-$(torch_index_for_driver)}"
    want="${torch_index##*/}"
    have="$("$VENV/bin/python" -c "import torch; print('cu' + (torch.version.cuda or '').replace('.', ''))" 2>/dev/null || true)"
    echo "GPU driver supports CUDA $(driver_cuda); torch build wanted: $want; installed: ${have:-none}"
    if [ "$have" != "$want" ]; then
      "$VENV/bin/pip" uninstall -q -y torch torchvision 2>/dev/null || true
      "$VENV/bin/pip" install -q torch torchvision --index-url "$torch_index"
    fi
    "$VENV/bin/python" -c "import torch, torchvision; print(f'torch=={torch.__version__}'); print(f'torchvision=={torchvision.__version__}')" > "$MG_ROOT/torch-constraint.txt"
    "$VENV/bin/pip" install -q -r requirements.txt -c "$MG_ROOT/torch-constraint.txt"
    "$VENV/bin/python" - <<'PY'
import torch, diffusers, transformers, peft, trimesh, pymeshlab
from mg import hy3d
hy3d.setup_path()
import hy3dshape  # the Hunyuan3D package imports cleanly
from hy3dshape.models.autoencoders import attention_blocks
print("torch", torch.__version__, "cuda", torch.version.cuda, "| diffusers", diffusers.__version__,
      "| peft", peft.__version__, "| fps:", "torch_cluster" if attention_blocks.fps is not hy3d.fps_torch else "pure torch")
PY
    ;;
  weights)
    "$VENV/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download
# Hunyuan3D-2.1's shape model only (the texture model is another 20+ GB we don't use)
p = snapshot_download("tencent/Hunyuan3D-2.1", allow_patterns=[f"{d}/{f}" for d in ("hunyuan3d-dit-v2-1", "hunyuan3d-vae-v2-1")
                                                   for f in ("config.yaml", "model.fp16.ckpt")],
                      local_dir=os.path.join(os.environ["HY3DGEN_MODELS"], "tencent/Hunyuan3D-2.1"))
print("Hunyuan3D-2.1 shape model in", p)
p = snapshot_download("facebook/dinov2-large", allow_patterns=["*.json", "*.safetensors"])
print("DINOv2-large in", p)
PY
    ;;
  data)
    shift
    parts="${*:-$DEFAULT_PARTS}"
    mkdir -p data/download
    if pgrep -u "$(id -un)" -f "gdown.*data/download" >/dev/null; then
      echo "a download is already running; watch logs/data-download.log"; exit 1
    fi
    for part in $parts; do
      id="${DRIVE_ID[$part]:-}"
      [ -n "$id" ] || { echo "unknown part $part (known: ${!DRIVE_ID[*]})"; exit 2; }
      out="data/download/$part.zip"
      if [ -f "data/raw/$part/.unpacked" ]; then echo "$part: already unpacked, skipping"; continue; fi
      need=$(( ${DRIVE_GB[$part]} + 5 )); have=$(free_gb data/download)
      if [ -f "$out" ]; then need=$(( need - $(du -BG "$out" | cut -f1 | tr -d G) )); fi
      if [ "$have" -lt "$need" ]; then
        echo "not enough space for $part: needs about ${need} GB more, ${have} GB free on $(df -P data/download | awk 'NR==2 {print $6}')"; exit 1
      fi
      if [ "${DRIVE_GB[$part]}" -gt 0 ]; then echo "== $part (about ${DRIVE_GB[$part]} GB) =="; else echo "== $part =="; fi
      # --continue resumes a partial file, so running this again after a failure picks up where it stopped
      "$VENV/bin/gdown" --continue -O "$out" "$id"
    done
    du -sh data/download
    echo "download finished"
    ;;
  check)
    echo "root:     $MG_ROOT"
    echo "space:    $(free_gb "$MG_ROOT") GB free on $(df -P "$MG_ROOT" | awk 'NR==2 {print $6}'); this project uses $(du -sh "$MG_ROOT" 2>/dev/null | cut -f1)"
    [ -d "$MG_HY3D_REPO/.git" ] && echo "hunyuan:  $(git -C "$MG_HY3D_REPO" rev-parse --short HEAD)" || echo "hunyuan:  MISSING (setup.sh env)"
    [ -x "$VENV/bin/python" ] && echo "venv:     $VENV" || echo "venv:     MISSING (setup.sh env)"
    for s in hunyuan3d-dit-v2-1 hunyuan3d-vae-v2-1; do
      f="$HY3DGEN_MODELS/tencent/Hunyuan3D-2.1/$s/model.fp16.ckpt"
      [ -f "$f" ] && echo "weights:  $s ($(du -sh "$f" | cut -f1))" || echo "weights:  MISSING $s (setup.sh weights)"
    done
    [ -d "$HF_HOME/hub/models--facebook--dinov2-large" ] && echo "dinov2:   cached" || echo "dinov2:   MISSING (setup.sh weights)"
    [ -d data/download ] && echo "download: $(du -sh data/download | cut -f1) in data/download" || echo "download: none yet"
    [ -d data/raw ] && echo "raw:      $(du -sh data/raw | cut -f1) in data/raw" || echo "raw:      not unpacked yet"
    if [ -f data/prepared/prepare_summary.json ]; then echo "prepared: $(cat data/prepared/prepare_summary.json | tr -d '\n ' | cut -c1-200)"; else echo "prepared: not yet"; fi
    n=$(ls data/prepared/*/latents.pt 2>/dev/null | wc -l); echo "latents:  $n garments encoded"
    ls -d runs/*/ 2>/dev/null | sed 's/^/run:      /' || true
    quota -vs 2>/dev/null | tail -n +1 || true
    ;;
  *)
    echo "usage: bash slurm/setup.sh {env|weights|data|check}" >&2; exit 2 ;;
esac
