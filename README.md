# p1-training · 自包含 FLAME 绑定动态 3DGS 离线建模工程（uv + src-layout）

本项目是 Memory Haven 的**纯离线数字人建模工厂**（`uv` + `hatchling` + `src`-layout），融合了静态 360° 三环绕重建（`src/p1_training/orbit/`，CLI `--stage orbit-build`）与内嵌自管的 **VHAP**（`src/vhap/`）+ **GaussianAvatars**（`src/gaussian_avatars/`）动态训练管线，唯一职责是将准备好的样本数据输出为 `gv_avatar.bin`（`GVA2` SH3）+ `flame_model.bin`（`FLM1`）+ 校准用 `drive_*.bin`（`DRV1`）。

> **深入文档**：
> - 完整架构、各阶段实现原理、现存问题与演进计划：[**`ARCHITECTURE_AND_ROADMAP.md`**](./ARCHITECTURE_AND_ROADMAP.md)
> - Colab L4 实操手册、数据同步与排错速查：[**`COLAB_RUNBOOK.md`**](./COLAB_RUNBOOK.md)
> - 在线实时语音驱动（任意音频 / 麦克风 → 118D FLAME）已独立拆分至 `../avatar-speech-driver/`。

---

## 1. 目录结构

```text
p1-training/
├── pyproject.toml                   # uv / hatchling 配置、ruff / mypy --strict / pytest 门禁
├── uv.lock                          # 锁定依赖版本
├── setup_cuda_env.sh                # Linux/CUDA (Colab L4) 一键构建环境与拉取 FLAME-2023 资产
├── assets/
│   └── flame/                       # VHAP 与 GaussianAvatars 共享的 FLAME-2023 资产目录
│       ├── head_template_mesh.obj   # (已入库)
│       ├── landmark_embedding_with_eyes.npy
│       ├── tex_mean_painted.png
│       ├── uv_masks.npz
│       ├── flame2023.pkl            # (需 fetch-assets 下载，不入 Git)
│       └── FLAME_masks.pkl          # (需 fetch-assets 下载，不入 Git)
├── src/
│   ├── p1_training/                 # 强类型编排与数据/导出层（通过 ruff + mypy --strict）
│   │   ├── enums.py                 # PipelineStage / FlameAssetSource / WebBinaryMagic / 常量
│   │   ├── schemas.py               # Pydantic V2 强类型配置与 Manifest 模型
│   │   ├── paths.py                 # 项目内部路径解析与 takes 自动发现
│   │   ├── assets.py                # FLAME-2023 资产校验与自动下载 (HF / ModelScope)
│   │   ├── alpha.py                 # RobustVideoMatting (ResNet50) 前景抠像
│   │   ├── vhap_track.py            # 抽帧 + alpha + VHAP 单目跟踪 (防 OOM 补丁) + NeRF 导出
│   │   ├── merge.py                 # Orbit + 动态 takes 合并 + Umeyama 枢轴对齐
│   │   ├── train_gv.py              # GaussianAvatars 训练调度与前置补丁校验
│   │   ├── export_web.py            # 完整导出 gv_avatar.bin + flame_model.bin + drive_*.bin
│   │   └── cli.py                   # 统一入口 `uv run p1-train`
│   ├── vhap/                        # [内嵌自管] 迁移自 ShenhanQian/VHAP，资产路径指向 assets/flame/
│   └── gaussian_avatars/            # [内嵌自管] 迁移自 ShenhanQian/GaussianAvatars（含 2 处兼容补丁）
└── tests/                           # 单元测试（路径/补丁、Umeyama 数学、Web 二进制格式）
```

---

## 2. 训练流程与代码执行逻辑

1. **`fetch-assets`** (`assets.py`)：从 HuggingFace (`3DAIGC/LAM-assets`) 或 ModelScope (`Damo_XR_Lab/LAM-assets`) 拉取 `LAM_human_model.tar`，提取 `flame2023.pkl` 与 `FLAME_masks.pkl` 到共享目录 `assets/flame/`（`src/vhap` 与 `src/gaussian_avatars` 均通过 `P1_FLAME_ASSETS_DIR` / 相对 `__file__` 读取，不依赖 cwd）。
2. **`track`** (`vhap_track.py` + `alpha.py`)：对 `face_dynamic/takes/take_XXXX/video.mp4` 按 15fps 抽帧 → RVM ResNet50 生成 `alpha_maps` → 调用内嵌 `vhap` 做 STAR 68 点 landmark 检测（`njobs=4`）与 landmark-only FLAME 跟踪（`--exp.no-photometric`，且覆盖 `GlobalTracker.evaluate` 仅执行 `save_result` 跳过 1080p 可视化防 22GB OOM），设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
3. **`export`** (`vhap_track.py`)：调用 `python -m vhap.export_as_nerf_dataset --background-color white --no-create-mask-from-mesh` 导出逐帧 `transforms.json` + `flame_param/*.npz` + 白底图。
4. **`merge`** (`merge.py`)：
   - **timestep 0** = 210 帧环绕静态图（白底合成，`shape` 与 `static_offset` 取自 Stage F 拟合的 `flame_param/00000.npz`）；
   - **timesteps 1..N** = 所有动态帧；每个 take 用第 0 帧 FLAME 网格与 orbit 网格做 Umeyama 相似变换 `(s, R, t)`，并用根关节枢轴公式 `(sR - I) @ J0 + s(R @ t) + t_align` 将动态帧姿态与相机外参对齐到 orbit 世界；
   - 写出 `transforms_train.json`、空 `transforms_val/test.json`、`canonical_flame_param.npz`（取自第一个 take）与 `merge_manifest.json`。
5. **`train`** (`train_gv.py`)：调用内嵌 `src/gaussian_avatars/train.py`：
   `--bind_to_mesh --white_background --iterations 50000 --interval 10000 -r 1 --sh_degree 3`（全帧 1080×1920，不裁图）。内嵌 GaussianAvatars 保留两处补丁：
   - `gaussian_renderer/__init__.py`：`rendered_image, radii = _r_out[0], _r_out[1]`（兼容 LAM 4 返回值 wheel 与原版 2 返回值光栅化器）；
   - `scene/dataset_readers.py`：`readDynamicNerfInfo(..., extension=".jpg")`。
6. **`export-web`** (`export_web.py`)：加载训练好的 `iteration_50000` checkpoint，**从同一 checkpoint 一次性导出**：
   - `flame_model.bin`（`FLM1`：**烘焙该人物专属的 `shape(300)` + `static_offset(5143,3)`**，换人必须重导！）；
   - `gv_avatar.bin`（`GVA1`：所有绑定高斯的局部坐标、旋转、尺度、不透明度、SH0/SH1 与三角面 `binding`）；
   - `drive_neutral.bin` 及各动态 take 的 `drive_*.bin`（`DRV1`：118 维**训练后微调的 `g.flame_param`**，与渲染高斯完全对齐）。

---

## 3. 与 Colab run3 代码的一致性说明

本重构工程与 Colab run3（50k、全帧 `-r 1`、39,971 高斯）的**核心算法、超参、数据对齐数学与训练命令完全一致**，可复现同等画质效果。以下 4 处具体差异均已明确核对（均为修复遗漏或无损提升）：

1. **输入无二次有损转码**：Colab 因上传带宽限制，曾把原始 HEVC 视频先转 H.264 CRF 20、orbit RGBA PNG 先转 JPEG q95；本工程直接读取原始 HEVC 与原始 RGBA PNG（已实测 RGBA alpha 与 `masks/*.png` 像素差为 0），画质等于或略优于 Colab。
2. **完整导出 `flame_model.bin` 且驱动轨道改用训练后微调参数**：Colab run3 当时只重导了 `gv_avatar.bin`，复用了 run1 (30k) 的 `flame_model.bin` 和 `drive_take2/5.bin`；本工程 `export_web.py` 统一从当前 `iteration_50000` checkpoint 的微调后 `g.flame_param` 导出全部三类二进制（更严谨，且换人不再复用旧人物脸型）。
3. **动态发现 takes & Python 3.10 `StrEnum` 兼容**：消除了硬编码 `take_0001..0005`（支持任意数量 take），并加入 Python 3.10 `StrEnum` 兼容层，避免在 Colab cp310 CUDA 环境下导入崩溃。
4. **CUDA 非确定性与口型瓶颈说明**：`diff_gaussian_rasterization` 反向传播存在 CUDA 原子加非确定性，重训结果视觉效果与收敛指标（~40k 高斯、loss ~0.06）一致但非逐字节相同；当前“口型略差”的根因是沿用了 Colab 的 `--exp.no-photometric`（landmark-only 粗跟踪）+ 15fps 抽稀 + 源视频人脸占画面仅 25–33%（如需进一步提升口型，可尝试开启 `--photometric` 并降跟踪分辨率，或按 P2 SOP 近距补采）。

---

## 4. 常用命令

> Colab 实操手册（环境/数据/启动/监控/回传/验收/坑）见 [`COLAB_RUNBOOK.md`](./COLAB_RUNBOOK.md)。

```bash
# 本地开发/静态门禁（macOS / Linux 均可）
cd p1-training
uv sync --extra dev
uv run ruff check . && uv run ruff format --check . && uv run mypy --strict . && uv run pytest -v

# Linux / Colab L4 训练环境一键初始化（含 PyTorch 2.4+cu121、PyTorch3D、3DGS wheels、STAR、FLAME-2023 资产）
cd p1-training
bash setup_cuda_env.sh huggingface   # 国内服务器改用 modelscope

# 端到端全流程（换新人物只需指定 --orbit-dir 与 --face-dynamic-dir）
.venv/bin/p1-train --stage all \
  --orbit-dir /path/to/new_subject/dataset_207_colmap \
  --face-dynamic-dir /path/to/new_subject/face_dynamic \
  --web-dir /path/to/avatar-360-web/public/flame
```
