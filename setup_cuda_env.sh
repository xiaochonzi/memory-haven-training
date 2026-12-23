#!/usr/bin/env bash
# =============================================================================
# Linux/CUDA (Colab L4) environment bootstrap for the self-contained p1-training
# uv project (Python 3.10 + CUDA 12.1 matching the prebuilt pytorch3d & 3DGS wheels).
#
# Usage (from p1-training/):
#   bash setup_cuda_env.sh [huggingface|modelscope]
# =============================================================================
set -euo pipefail

ASSET_SOURCE="${1:-huggingface}"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Create Python 3.10 venv inside p1-training/.venv (matching cp310 CUDA wheels)
uv python install 3.10
uv venv --clear --seed --python 3.10 .venv
PY="$PROJECT_DIR/.venv/bin/python"

# 1. Install p1-training itself (editable) + pure-python cuda-runtime deps
uv pip install --python "$PY" -e ".[cuda-runtime,dev]"

# 2. Exact PyTorch 2.4.0 + CUDA 12.1 + PyTorch3D wheel (validated on Colab L4)
uv pip install --python "$PY" \
  "torch==2.4.0" "torchvision==0.19.0" \
  --index-url https://download.pytorch.org/whl/cu121
uv pip install --python "$PY" --no-index --no-cache-dir pytorch3d \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt240/download.html

# 3. Prebuilt CUDA rasterizer / knn / nvdiffrast wheels (LAM Space cp310 cu121)
LAM_SPACE="https://huggingface.co/spaces/3DAIGC/LAM/resolve/main"
WHEELS_DIR="$PROJECT_DIR/.venv/wheels"
mkdir -p "$WHEELS_DIR"
for pair in \
  "new_wheels/diff_gaussian_rasterization-0.0.0-cp310-cp310-linux_x86_64.whl diff_gaussian_rasterization.whl" \
  "wheels/simple_knn-0.0.0-cp310-cp310-linux_x86_64.whl simple_knn.whl" \
  "wheels/nvdiffrast-0.3.3-cp310-cp310-linux_x86_64.whl nvdiffrast.whl" \
  "wheels/chumpy-0.70-py3-none-any.whl chumpy.whl"; do
  src="${pair%% *}"
  dst="${pair##* }"
  [ -f "$WHEELS_DIR/$dst" ] || curl -sSL --retry 3 -o "$WHEELS_DIR/$dst" "$LAM_SPACE/$src"
done
uv pip install --python "$PY" --force-reinstall \
  "$WHEELS_DIR/diff_gaussian_rasterization.whl" \
  "$WHEELS_DIR/simple_knn.whl" \
  "$WHEELS_DIR/nvdiffrast.whl" \
  "$WHEELS_DIR/chumpy.whl"

# 4. VHAP STAR 68-point facial landmark detector + dlib
uv pip install --python "$PY" dlib "git+https://github.com/ShenhanQian/STAR/"

# 5. Re-pin numpy==1.23.0 + scikit-image==0.19.3 to keep torch2.4/cv2/skimage ABI aligned
uv pip install --python "$PY" "numpy==1.23.0" "scikit-image==0.19.3"

# 6. Fetch FLAME-2023 assets (flame2023.pkl + FLAME_masks.pkl) into assets/flame/
"$PY" -m p1_training.cli --stage fetch-assets --asset-source "$ASSET_SOURCE"

# 7. Smoke verification
"$PY" -c "import torch, numpy, skimage, pytorch3d, diff_gaussian_rasterization, simple_knn, nvdiffrast, vhap; print('CUDA env OK:', torch.__version__, 'cuda=', torch.cuda.is_available(), 'numpy=', numpy.__version__)"
echo "Ready! Run: .venv/bin/p1-train --stage all"
