# Shared FLAME-2023 Assets

This directory is shared by both vendored engines (`src/vhap` and `src/gaussian_avatars`).

Included in repository:
- `head_template_mesh.obj`
- `landmark_embedding_with_eyes.npy`
- `tex_mean_painted.png`
- `uv_masks.npz`

Must be downloaded before GPU tracking/training (excluded from Git due to license/size):
- `flame2023.pkl` (~53 MB)
- `FLAME_masks.pkl` (~215 KB)

Automatic download command (from `p1-training/`):

```bash
# HuggingFace (recommended on Colab / international networks)
uv run p1-train --stage fetch-assets --asset-source huggingface

# ModelScope (recommended on mainland China servers)
uv run p1-train --stage fetch-assets --asset-source modelscope
```
