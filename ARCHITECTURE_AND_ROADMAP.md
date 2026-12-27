# `p1-training` 技术架构、实现原理、现存问题与演进计划

> **文档定位**：本文档系统阐述 [`p1-training/`](./)（独立 Git 仓库 `xiaochonzi/memory-haven-training`，分支 `master`）的完整实现架构、各阶段核心算法原理、工程设计取舍、当前遗留问题及下一步优化路线。  
> **最后更新**：2026-12-27（阶段 A 全部落地 + Run v4 瑕疵修复代码合入：`GVA3` 3× 压缩格式 `124.7 MB → 41.6 MB`、`--stage qa` 接缝质检、`--stage bundle` + 断点续跑、STAR 帧间框复用提速，以及 F1–F5 单来源皮肤锚定与覆盖度/眼周密度控制；待 Colab Run v4 实测重训）  
> **配套文档**：实操运维与 Colab 排错见 [`COLAB_RUNBOOK.md`](./COLAB_RUNBOOK.md)；仓库总览见 [`README.md`](./README.md)。

---

## 一、项目定位与总体架构

### 1.1 职责边界：纯离线数字人建模工厂

在 Memory Haven 整体架构中，`p1-training` 的唯一职责是**将准备好的某位人物采集样本（静态 360° 三环绕视频 + 正面动态说话/表情视频），离线重建并训练输出为高保真可驱动数字人资产（`gv_avatar.bin` + `flame_model.bin` + 校准用 `drive_*.bin`）**。

自 2026-12-26 架构重组后，项目边界严格收敛：
- **向内收敛**：吸收了原 `avatar-360-preprocess` 中真正有价值的**三环绕静态 360° 重建与静态多视角 FLAME 贴合**模块（[`src/p1_training/orbit/`](./src/p1_training/orbit/)，CLI `--stage orbit-build`），彻底舍弃远程 T4 训练、Stage F 20 维手写形变基与 Stage G 5 滑杆规则；
- **向外解耦**：彻底剥离所有在线语音推理代码与 FastAPI/Torch 推理依赖；“任意新音频 / 麦克风 → 实时 118 维 FLAME 驱动”由独立项目 `../avatar-speech-driver/` 承载，两者零代码耦合，仅通过部署态二进制协议（`FLM1` / `DRV1`）协作。

```mermaid
flowchart LR
    subgraph Input["1. 原始采集样本 (samples/&lt;subject&gt;/)"]
        A["appearance_orbit/<br/>360° 三环绕静态视频"]
        B["face_dynamic/<br/>多段正面说话/表情视频"]
    end

    subgraph P1["2. p1-training 纯离线建模工厂"]
        S0["Stage 0: orbit-build<br/>Stage A-E 360° 重建 + 静态 FLAME 对齐<br/>(本地 macOS)"]
        S1["Stage 1: fetch-assets<br/>FLAME-2023 资产校验与下载"]
        S2["Stage 2-3: track + export<br/>RVM 抠像 + 70点瞳孔/粗到细 VHAP + TrackGate"]
        S4["Stage 4: merge<br/>拓扑分区 + 外壳亚毫米贴合 + 透视无偏对齐"]
        S5["Stage 5: train<br/>GaussianAvatars SH3 共光栅化 + 光照解耦<br/>(Colab L4 CUDA)"]
        S6["Stage 6: export-web<br/>水密无损 GVA2 + FLM1 + 平视稳态 DRV1"]
    end

    subgraph Output["3. 部署产物 (avatar-360-web/public/flame/)"]
        O1["gv_avatar.bin (GVA2 SH3)<br/>flame_model.bin (FLM1)<br/>drive_neutral / drive_take*.bin (DRV1)"]
    end

    subgraph Runtime["4. 下游独立运行时"]
        W["avatar-360-web<br/>WebGL2 114 FPS 实时渲染"]
        SP["avatar-speech-driver<br/>任意新音频/麦克风 → 118D DRV1"]
    end

    A --> S0
    S0 -->|"dataset_207_colmap + raw/avatar_360.ply"| S4
    S1 --> S2
    S1 --> S4
    B --> S2 --> S4 --> S5 --> S6 --> O1
    O1 --> W
    O1 -. "只读自动标定" .-> SP
    SP <-->|"/api/flame-speech"| W
```

### 1.2 代码目录与工程分层

项目采用 `uv` + `hatchling` + `src`-layout 管理，强制执行 `ruff`、`mypy --strict` 与 `pytest` 质量门禁：

```text
p1-training/
├── pyproject.toml                   # 依赖分组：base / dev / orbit-build / cuda-runtime
├── setup_cuda_env.sh                # Colab L4 CUDA 12.1 + PyTorch3D + 3DGS wheels + STAR 一键安装
├── assets/flame/                    # VHAP 与 GaussianAvatars 统一共享的 FLAME-2023 拓扑资产
│   ├── head_template_mesh.obj       # 5023 基础顶点 / 9976 基础三角面
│   ├── uv_masks.npz                 # 通用五官/眼睑/眼球/唇部 UV 语义掩码
│   ├── landmark_embedding.npy       # 纯 NumPy 68 点地标重心插值权重（无 PyTorch 依赖）
│   ├── landmark_embedding_with_eyes.npy # 70 点（68 + 左右瞳孔）地标权重
│   └── flame2023.pkl / FLAME_masks.pkl  # fetch-assets 自动拉取（不入 Git）
├── src/
│   ├── p1_training/                 # 强类型编排、拓扑、对齐与导出层（mypy --strict 0 错误）
│   │   ├── cli.py                   # 统一入口 `p1-train --stage <stage>`
│   │   ├── enums.py / schemas.py / paths.py  # StrEnum/IntEnum 具名常量与 Pydantic V2 Schema
│   │   ├── assets.py / alpha.py     # FLAME 资产拉取与 RVM ResNet50 抠像
│   │   ├── flame_topology.py        # 通用 FLAME-2023 + 牙列 10 区域纯拓扑语义分割
│   │   ├── vhap_track.py            # 70 点亚像素瞳孔检测 + 粗到细 VHAP 追踪 + TrackGate 门禁
│   │   ├── outer_shell.py           # 360° 外壳拉普拉斯贴合、眼球注视反求与拓扑热启动拆分
│   │   ├── merge.py                 # 主点居中、逐帧 6-DoF 射线深度对齐与 ROI 监督元数据构建
│   │   ├── train_gv.py              # GaussianAvatars 调度与内嵌补丁前置校验
│   │   ├── export_web.py            # GVA2/FLM1/DRV1 序列化、边缘融合与正视稳态导出
│   │   └── orbit/                   # 原静态 360° 环绕重建（Stage A–E + 静态 FLAME 对齐）
│   ├── vhap/                        # [内嵌自管] ShenhanQian/VHAP 源码（共享 assets/flame）
│   └── gaussian_avatars/            # [内嵌自管] GaussianAvatars + 定制训练器与光栅化器扩展
└── tests/                           # 26 项核心数学、拓扑、轨道与二进制格式单元测试
```

---

## 二、设计哲学：为什么选择这套混合拓扑解耦方案？

早期方案（原 `avatar-360-preprocess` 的 Stage F/G）尝试在静态 3DGS 点云上叠加 20 组手写几何/改色规则和 5 个表情滑杆，以及在导出阶段做眼球硬移/涂色、孔径挖洞补丁。实践证明这条路存在根本性死结：
1. **静态点云没有口腔内部与眼球旋转先验**：环绕拍摄全程闭嘴且视线偏右下，手写拉扯必然导致尖角嘴、黑洞、贴纸感假眼；
2. **硬编码人物毫米框不可泛化**：换一位脸型、焦距或打光不同的人物即失效；
3. **单一单目视频无法重建真实 360°**：仅靠正面说话视频训练 GaussianAvatars 只能得到正面头部，侧脑、发丝、后脑勺与衣领会糊成白团。

因此，`p1-training` Run v3 确立了**面向任意新人物、任意输入视频的 5 层通用拓扑解耦架构**：
- **双源互补**：用 360° 三环绕静态 3DGS 锚定发丝、耳朵、后脑与衣物的高频立体结构；用 FLAME-2023 三角面绑定的动态 3DGS 端到端学习面部五官、真眼、真实上下牙列与口腔黏膜；
- **纯拓扑无硬编码**：所有五官边界、唇缝、眼球关节、牙列与外壳过渡带均由 FLAME 标准拓扑（`head_template_mesh.obj` + `uv_masks.npz` + 程序化牙列 `5023..5142`）自动推导；
- **训练期联合共光栅化 + 零导出期挖洞补丁**：训练时将外层 360° 高斯与内层动态高斯放入同一次可微光栅化渲染，让梯度在边界处自然学会无缝衔接，彻底废弃“导出时硬挖洞/硬贴牙”的后处理补丁。

---

## 三、关键步骤实现原理与技术方案

统一 CLI 入口为 `uv run p1-train --stage {orbit-build,fetch-assets,track,export,merge,train,export-web,all}`。以下逐阶段拆解实现方案。

### 3.1 Stage 0：`orbit-build` —— 静态 360° 环绕重建与静态 FLAME 对齐

代码位于 [`src/p1_training/orbit/`](./src/p1_training/orbit/)，输入 iPhone `CaptureKit` 导出的三环绕素材（平视 `EYE_LEVEL`、俯视 `OVERHEAD`、仰视 `LOW_ANGLE`），输出 COLMAP 标定数据集 `dataset_207_colmap/`、高精静态 3DGS `raw_avatar_360.ply` / `avatar_360.ply` 与初始静态 FLAME 参数 `flame_param/00000.npz`。

1. **Stage A（[`stage_a_selector.py`](./src/p1_training/orbit/stage_a_selector.py)）—— 清晰度挑帧与跨环刚性对齐**：
   - 使用头肩加权 Laplacian + Sobel 梯度能量在 360° 方位角分桶挑选最清晰的 ~210 帧（无缝闭环窗口保证正脸 `[-60°, +60°]` 连续无跳变）；
   - 通过 58 点 2D 人脸关键点 DLT 三角化出 3D 人脸锚点，对俯视环与仰视环执行 **6-DoF 环级刚性 PnP-RANSAC 对齐**（使用四元数均值旋转 + 中位数平移），既消除多环 ARKit 轨迹漂移，又绝不扭曲单帧原图。
2. **Stage B（[`stage_b_matting.py`](./src/p1_training/orbit/stage_b_matting.py)）—— 软边缘抠图、去溢色与置信度掩码**：
   - 对原始前景掩码执行导向滤波（Guided Filter，`radius=10`）软化发丝边缘，再做前景 RGB 去背景溢色（Decontamination）与每环温和曝光均衡（增益限制在 `±2.5%` 内，保留真实肤色）；
   - 同步生成 COLMAP 特征提取掩码与分环区域置信度掩码。
3. **Stage C & D（[`stage_c_colmap_ba.py`](./src/p1_training/orbit/stage_c_colmap_ba.py), [`stage_d_densify.py`](./src/p1_training/orbit/stage_d_densify.py)）—— COLMAP 全局光束法平差与点云加密**：
   - 以 Stage A 的 ARKit 相机外参为初值运行词汇树匹配 + 全局 BA，并利用多视角稠密点云补全稀疏纹理区。
4. **Stage E（[`stage_e_brush_train.py`](./src/p1_training/orbit/stage_e_brush_train.py)）—— Brush 静态 3DGS 训练与视觉外壳裁剪**：
   - 调用本地 `brush_app` 训练 ~40 万点高保真静态 3DGS，保存不可覆写原档 `raw_avatar_360.ply`；
   - 执行多视角 Visual Hull 裁剪、浮游噪点清理与胸像规范化，输出 `avatar_360.ply`（**零任何眼部人工涂色/移眼后处理**）。
5. **Stage F0（[`stage_f_flame_align.py`](./src/p1_training/orbit/stage_f_flame_align.py)）—— 纯静态 FLAME 规范拟合**：
   - 基于 3D 人脸锚点交替求解 Umeyama 相似变换 $(s, R, t)$ 与 100 维 FLAME Shape PCA $\beta$（带岭回归正则），再使用高斯核 RBF（$\sigma = 28\text{ mm}$）拟合残余静态位移 `static_offset`，写出供后续动态管线使用的 `flame_param/00000.npz` 与 `transforms_train.json`。

---

### 3.2 Stage 1：`fetch-assets` —— 共享 FLAME-2023 资产管理

代码位于 [`src/p1_training/assets.py`](./src/p1_training/assets.py)。从 HuggingFace（`3DAIGC/LAM-assets`）或 ModelScope（`Damo_XR_Lab/LAM-assets`）自动拉取 `LAM_human_model.tar`，解包 `flame2023.pkl` 与 `FLAME_masks.pkl` 到项目内 `assets/flame/`。内嵌的 `src/vhap` 与 `src/gaussian_avatars` 均通过环境变量 `P1_FLAME_ASSETS_DIR` 或相对 `__file__` 路径定位，做到**零外部 `third_party/` 依赖、任意工作目录可运行**。

---

### 3.3 Stage 2 & 3：`track` + `export` —— 70 点瞳孔注视与两阶段粗到细 VHAP 追踪

代码位于 [`src/p1_training/vhap_track.py`](./src/p1_training/vhap_track.py) 与 [`src/p1_training/alpha.py`](./src/p1_training/alpha.py)。这一步直接决定动态口型是否张得开、眼神是否跟得上。

1. **视频标准化抽帧与 RVM 抠像**：
   - 以 `ffmpeg` 默认 `24 fps` 自动按 EXIF 旋转扶正抽帧；
   - 使用 RobustVideoMatting（ResNet50，`downsample_ratio=0.5`，10 帧递归状态预热）生成时序平滑的逐帧前景 `alpha_maps`。
2. **68 点 STAR → 70 点亚像素瞳孔地标增强**：
   - STAR 仅输出 68 点轮廓地标，缺乏眼球朝向监督；
   - `_detect_single_eye_pupil()` 在每个 6 点眼眶多边形内，先计算纵横比 $\text{EAR}$ 判定眨眼置信度（`EAR_BLINK_FLOOR = 0.14` 至 `EAR_FULL_OPEN = 0.21` 线性门控），在睁眼帧内通过暗度加权质心提取左右瞳孔亚像素坐标，自动扩展为匹配 FLAME 索引 `68/69` 的 **70 点地标**（同时兼容像素坐标与归一化 `STAR.npz`）。
3. **两阶段粗到细 VHAP 优化**：
   - **Stage 1（几何关键点粗追踪 `lmk_sequential_tracking`，60 步/帧）**：对内唇赋予 **`4.5×`** 权重、外唇 **`2.5×`** 权重、瞳孔注视 **`6.0×`** 权重，避免常规地标拟合中下巴与嘴唇被脸颊点平均掉而形成“死嘴”；
   - **Stage 2（540p 光度密集追踪 `rgb_sequential_tracking` 15 步/帧 + `rgb_global_tracking` 20 轮全局精修）**：以 `PHOTOMETRIC_SCALE_FACTOR = 0.5`（540×960）执行可微光栅化光度优化，精细贴合朱唇边缘、口腔开口与眼睑高度，同时避免 1080p 可视化导致的 22GB VRAM OOM（配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 与跳过高分辨率渲染评估的防 OOM 补丁）。
4. **自动运动学质量门禁 `[TrackGate]`（`verify_tracked_sequence_articulation`）**：
   - 追踪结束后立即自动统计该段视频的 2D 内唇开合范围、3D FLAME 实际张口动态范围（要求 $\ge 5.5\text{ mm}$）以及 2D/3D 张口曲线的 Pearson 相关系数（要求 $r \ge 0.55$）。一旦发现冻结嘴型或失锁，立刻在训练前报错拦截，避免浪费昂贵的 GPU 训练时长。
5. **NeRF 格式导出（`export`）**：调用内嵌 `vhap.export_as_nerf_dataset` 生成每段 take 的 `transforms.json`、逐帧 `flame_param/*.npz` 与白底合成图像。

---

### 3.4 Stage 4：`merge` —— 拓扑分区、360° 外壳亚毫米贴合与多源合并

代码位于 [`src/p1_training/flame_topology.py`](./src/p1_training/flame_topology.py)、[`src/p1_training/outer_shell.py`](./src/p1_training/outer_shell.py) 与 [`src/p1_training/merge.py`](./src/p1_training/merge.py)。这是连接静态 360° 与动态说话视频的核心桥梁。

1. **纯拓扑 10 大语义区域无重叠划分（`flame_topology.py`）**：
   - 结合 `head_template_mesh.obj`（5023 顶点 / 9976 面）、`uv_masks.npz` 与 VHAP/GaussianAvatars 固定程序化上下牙列拓扑（顶点 `5023..5142`，面 `9976..10143`），在纯 NumPy 下精确导出互不重叠的面掩码：`eyeball_faces`（2176）、`iris/sclera_faces`、`eyelid_faces`（584）、`upper/lower_outer_lip`、`inner_mouth_faces`（224）、`upper/lower_teeth`（168）与 `exterior_skin_faces`。
2. **坐标统一与 3 阶球谐奇偶变换（`outer_shell.py`）**：
   - 将 Stage E 产出的 `avatar_360.ply` 从 COLMAP 坐标系通过 `resolve_orbit_to_upright_canonical_transform` 刚性变换到 Upright Canonical FLAME 世界（`+X` 右、`+Y` 上、`+Z` 前）；
   - 同步对 45 维 `SH1..SH3` 系数应用精确的 `COLMAP_TO_UPRIGHT_SH_PARITY` 奇偶符号向量，杜绝坐标系翻转带来的侧光与肤色反相。
3. **FLAME `static_offset` 亚毫米双调和拉普拉斯贴合**：
   - 将 FLAME 表面顶点投影贴合至真实 3DGS 皮肤表面，同时**严格锁定左右眼球球体为刚性球体（`0.00 mm` 旋转形变）**，并将唇周位移平滑传播至上下牙弓，使动态网格在中性闭嘴态与 360° 静态外观达到亚毫米级重合。
4. **环绕眼部注视角反求与拓扑外壳拆分（`build_outer_shell_bundle`）**：
   - 自动反求环绕静态帧中人物双眼的真实俯仰/偏航注视角 `orbit_eyes_pose`（Run v3 实测 `L = +7.89°, R = +6.40°`），把暴露的角膜/虹膜高斯严格绑定到眼球关节 `J_3, J_4`（`eyeball_faces`）；
   - 利用 5 个刚性颈枢 LBS 锚点三角面（扩展 FLAME 拓扑至 **`5,158` 顶点 / `10,149` 面**，颈部权重梯度 `0.0, 0.25, 0.50, 0.75, 1.0`），按 `p0_w_out = clip(1 - w_perim, 0, 1)` 拆分出：
     - **外层 360° 静态壳**（`outer_*`，344k 点）：覆盖发丝、耳朵、后脑、耳饰与毛衣躯干，彻底清除 Brush 闭嘴点云藏在口腔/颅骨深处的暗色次表面填充点（杜绝张嘴黑斑/黑胡渣）；
     - **内层拓扑热启动点**（`inner_*`，~42.6k 点）：眼/睑/皮肤/外唇分别严格绑定各自拓扑区域，并在未在闭嘴环绕中曝光的上下牙唇面、内口腔黏膜与新露巩膜面上播撒低不透明度（`0.22–0.30`）可学习软起点，引导训练快速收敛。
5. **亚像素主点居中与逐帧 6-DoF 射线深度刚性对齐（`merge.py`）**：
   - 对 COLMAP 环绕图像及掩码执行亚像素平移，将主点 $(c_x, c_y)$ 严格校准至图像中心，确保 GaussianAvatars 居中针孔光栅化器与 `avatar_360.ply` 达到 **`0.00 px`** 对齐；
   - 对每段动态视频的每一帧执行**透视无偏的相机空间射线深度 6-DoF 刚性 Kabsch 对齐**（保持 `scale == 1.0`，避免焦距尺度畸变），将 2D 重投影一致性压至 `< 0.8 px`；
   - 合并为统一数据集 `merged/`（timestep `0` = 210 帧环绕图，timesteps `1..N` = 全部动态帧），并生成每帧 `roi_meta`（区分环绕帧高频皮肤保真权重与动态帧口型/正视眼神聚焦权重及前景肤色白平衡增益）。

---

### 3.5 Stage 5：`train` —— GaussianAvatars 共光栅化联合训练

代码位于 [`src/p1_training/train_gv.py`](./src/p1_training/train_gv.py) 与内嵌 [`src/gaussian_avatars/train.py`](./src/gaussian_avatars/train.py)、[`src/gaussian_avatars/gaussian_renderer/__init__.py`](./src/gaussian_avatars/gaussian_renderer/__init__.py)。

1. **FLAME 三角面局部标架绑定原理**：
   每个内层高斯点绑定在 FLAME 某个三角面 $f$ 的局部正交标架 $(c_f, M_f, s_f)$ 上（$c_f$ 为面心，$M_f \in SO(3)$ 由边向量与面法向正交化构成，$s_f$ 为三角面平均边长尺度）。渲染任意表情/姿态帧时，世界坐标与旋转实时变换为：
   $$p_w = s_f M_f p_l + c_f, \quad R_w = M_f R_l, \quad \Sigma_w = R_w \operatorname{diag}(s_f \cdot \sigma_l)^2 R_w^\top$$
   当 FLAME 网格随任意语音驱动变形时，绑定在眼睑、唇缘、牙列、颊部的高斯点自动跟随形变且保持局部皮肤纹理与高光方向一致。
2. **针对多源混合训练的 5 项关键改造**：
   - **训练期外层共光栅化（`OuterShellCoRasterState`）**：前向光栅化时实时将按颈枢姿态驱动后的 344k 外层静态高斯与正在优化的内层动态高斯拼接送入同一 `diff_gaussian_rasterization` 调用，迫使内层边缘高斯与外层 360° 壳在真实像素梯度下实现无缝光影过渡；
   - **跨采集分段光照解耦（`SequenceLightingAdapter`）**：每段动态视频独立学习一个 $3\times 3$ 仿射色彩矩阵 + 偏置 + 3D 法向方向光阴影，而 210 帧环绕基准保持恒等变换。训练完成后丢弃动态适配器，从根本上吸收室内顶光与环绕影棚光的色偏，消除正面“脏斑圆盘”；
   - **运动学重要性采样（`WeightedRandomSampler`）**：按 `roi_meta.sample_weight` 提高大开口、露牙、嘟嘴、正视清晰帧的采样概率，避免大量闭嘴中性帧稀释口腔与牙齿梯度；
   - **环绕帧显存常驻加速（`VRAMCache`）**：将 210 帧环绕 RGB+Alpha 预载入 Colab L4 显存（约 1.74 GB），跳过磁盘/CPU 瓶颈，整体训练提速约 `2.5×`；
   - **眼球注视自由度解锁与共轭正则**：解锁 `eyes_pose[0]` 参与梯度优化并施加左右眼共轭注视正则，使静态环绕眼与动态正视眼在同一套眼球骨骼下精确融合。
3. **默认训练超参（Run v3 实测）**：全画幅 `1080×1920`（`-r 1`）、`SH_DEGREE = 3`、`24,000` 步（每 8,000 步存盘）、`densify_grad_threshold = 0.00016`、公制尺度阈值 `threshold_scale = 2.6 mm` 与偏移阈值 `threshold_xyz = 4.0 mm`。

---

### 3.6 Stage 6：`export-web` —— 水密无损 `GVA2` SH3 导出与稳态标定

代码位于 [`src/p1_training/export_web.py`](./src/p1_training/export_web.py)，从训练完成的单一 checkpoint 一次性导出三类小端二进制文件（WebGL2 零解析开销直接上传 GPU）：

| 二进制文件 | Magic | 核心内容与内存布局 |
|---|---|---|
| `flame_model.bin` | `FLM1` | Header（28B：`nv=5158, nf=10149, nj=5, nexpr=100, npose=36`）+ **烘焙该人物专属 `shape(300)` 与 `static_offset` 的 `v_shaped_fixed`** + `expr_dirs` + `posedirs` + `J_regressor` + `lbs_weights` + `parents` + `faces` |
| `gv_avatar.bin` | `GVA2` | Header（16B：`N, nf`）+ 每高斯 **60 float32（240B）**：局部 `xyz(3)`、局部四元数 `rot_wxyz(4)`、局部尺度 `scale(3)`、`opacity(1)`、`SH0(3)`、`SH1..SH3(45)` + 三角面 `binding(int32)`（内层 `175,294` + 外层 `344,433` = `519,727` 点） |
| `drive_*.bin` | `DRV1` | Header（12B：`T, stride=118, fps`）+ 逐帧 118 维 `float32`：`expr(100)` + `rot(3)` + `neck(3)` + `jaw(3)` + `eyes(6)` + `trans(3)` |

导出阶段的关键质量保障逻辑：
1. **中央五官 100% 水密无损**：彻底移除旧版孔径挖洞补丁，完整保留训练所得的内层眼/睑/唇/牙/口腔高斯；
2. **边缘 Partition-of-Unity 融合与流形齐平**：仅在内外层交界过渡带执行光学密度羽化（`PERIMETER_OPACITY_GAMMA = 0.85`）、清理 RVM 残留极亮白边（`luma > 0.90`）与极暗漏光点、将外沿高斯沿法向齐平贴合至外层 3D 流形并做色相锁定的亮度和谐化；
3. **自动平视校准与颈枢稳态折叠（`stabilize_dynamic_drive_track`）**：
   - 从动态正视帧自动统计本人真实正视共轭俯仰角（Run v3 标定为 **`+3.73°`**）写入 `drive_neutral.bin`，无需人工调参；
   - 导出动态轨道时将 `translation` 锁定为 `t_orbit0`，并将相对头部微动经阻尼平滑（`NECK_NOD_DAMPING = 0.55`）折叠至 `neck_pose`，确保白毛衣与双肩完全静止不晃动。

---

## 四、当前实测基线（Run v3 生产产物 · 人物 `p_c8c2895d`）

| 指标项 | 实测结果 |
|---|---|
| 追踪输入与 `[TrackGate]` | 5 段 24fps 共 `2,514` 动态帧 + `210` 环绕帧 = `2,724` 帧；`take_0002` 最大张口 `32.2 mm / 0.1405 rad`、`take_0003` `40.7 mm / 0.2752 rad`、`take_0005` `31.9 mm / 0.1348 rad`（较旧版死嘴提升 >4.7×） |
| 训练收敛（Colab L4 23GB） | `24,000` 步 `1080×1920` 全画幅 SH3，最终 `roi` 损失 `0.028` |
| 导出资产规模 | `gv_avatar.bin` `124.73 MB`（`519,727` 点 = 内 `175,294` + 外 `344,433`）；`flame_model.bin` `8.81 MB`（`5,158` 顶点 / `10,149` 面）；`drive_neutral/take2/take5.bin` 共 `351 KB` |
| 渲染与驱动表现 | WebGL2 实时渲染 **`114 FPS`**；配合独立 `avatar-speech-driver`（MPS + `0.29 mm` FLAME-2020→2023 桥接）已完成任意新上传普通话语音实拍级口型同步录屏验收 |
| 代码质量门禁 | `ruff check` / `ruff format --check` / `mypy --strict`（30 文件 0 错）/ `pytest`（26/26 全绿） |

---

## 五、当前仍存在的问题与技术短板

尽管 Run v3 已实现高保真可驱动闭环，但从“原型跑通”迈向“可规模化换人、产品级逼真度与全端交付”，仍有 4 个层面的明确短板：

### 5.1 原始采集数据瓶颈（最主要的画质上限约束）
1. **动态视频人脸分辨率过低**：当前 5 段 `face_dynamic` 视频中人脸高度仅占画面 `25%–33%`（脸宽仅 `350–450 px`），远低于静态环绕近距画质；这导致大开口时牙齿釉质纹理、舌面湿润反光和微表情鱼尾纹的高频信息先天不足。
2. **缺少端侧原生 52 维 ARKit Blendshapes**：当前 `frames.jsonl` 仅存相机位姿与内参，离线单目视觉追踪（STAR + VHAP）在快速语流、微弱唇齿音（`f/v`）与闭眼瞬间仍存在不可避免的单目深度歧义。
3. **跨环境光场差异与环绕闭嘴斜视**：动态视频为室内顶光、静态环绕为多角度漫射且全程闭嘴+视线朝右下；虽然 `SequenceLightingAdapter` 与 `orbit_eyes_pose` 极大缓解了该问题，但强侧逆光或大幅度换光环境下仍可能残余轻微色温过渡痕。
4. **原始人声电平偏低**：动态采集音频电平仅 `-40 ~ -44 dB`，后续若用于本人音色克隆（P3）需做重采或高信噪比近距录音。

### 5.2 几何表达与动态建模局限
1. **外层 360° 壳体为刚性颈枢驱动**：发丝飘动、耳饰晃动、颈部胸锁乳突肌拉伸及肩部自然呼吸目前仍被刚性锚定在 5 个颈枢三角面上；大角度转头或点头时，发梢与衣领处缺乏真实物理形变。
2. **口腔深处与舌体运动学简化**：当前程序化牙列（`5023..5142`）可随下颌开合与唇偏联动，但**没有独立的舌头骨骼与可控舌面网格**；极端大视角仰拍或长元音发声时，口腔深部几何仍略显薄层。
3. **非确定性与边界敏感性**：`diff_gaussian_rasterization` 反向传播的 CUDA 原子加存在固有非确定性；对极少数强反光眼镜、浓密刘海遮眉或重度胡须的新人物，当前 `outer_shell.py` 的皮肤贴合与瞳孔暗度质心检测尚未做大样本鲁棒性验证。

### 5.3 工程自动化、算力与传输瓶颈
1. **全流程仍跨双端手工衔接**：`--stage orbit-build` 依赖本地 macOS ARM64 `third_party/ooosplat`（COLMAP + Brush），而 `track/merge/train/export-web` 依赖 Linux/CUDA（Colab L4），目前需要本地打包 `tar.gz` + `cloudflared` 隧道手动互传，尚未形成“放入新人物文件夹 → 单命令无人值守出模”的统一流水线。
2. **追踪阶段 CPU 瓶颈突出**：`track` 阶段 STAR 68 点检测跑在 CPU 上（~1.4s/帧，`2,514` 帧需 ~50–60 分钟），在 L4 GPU 闲置率高的情况下成为整条管线的最大耗时点；同时 Colab 免费/Pro VM 易失断连风险仍需人工守护。
3. **导出产物体积偏大**：`gv_avatar.bin` 未经压缩（`519,727` 点 × 240B = **`124.73 MB`**），在本地局域网秒开，但对公网 Web 首屏加载和移动端 App 内存占用过于沉重（尤其是外层 344k 点中有大量极小或低贡献高斯可剪枝/量化）。

### 5.4 多端消费尚未完全对齐
- 目前 `GVA2` SH3 + `FLM1` + `DRV1` 已在 WebGL2（`avatar-360-web`）完全跑通，但 **`MemoryHaven-iOS` 的 `DemoKit` Metal 渲染器**尚未升级接入 `GVA2` 与 FLAME 118D 实时变形管线。

---

## 六、下一步演进计划（Roadmap）

围绕上述问题，按投入产出比划分为三个递进阶段：

### 阶段 A（短期 · 1–2 周）：资产瘦身、追踪提速与“换人一键化” — ✅ 代码已全部落地（2026-12-27）

1. **✅ `GVA3` 紧凑二进制格式（[`web_codec.py`](./src/p1_training/web_codec.py) + `flameAvatar.ts`）**：
   - `local_xyz` 保留 `float32`，`rot/log_scale/dc` 量化为 `float16`，`opacity` 为 `uint8`，`SH1..SH3` 按每通道系数 abs-max 量化为 `int8`，`binding` 为 `uint16`（80 B/点 vs `GVA2` 240 B/点）；
   - 线上 `gv_avatar.bin` 已无损转换并备份原档至 `samples/current_subject/p1_eval/run_v3_gva2_backup/gv_avatar.bin`：**`124.73 MB → 41.58 MB`（压缩至 33.3%）**，Web 端解码与原 `GVA2` 逐属性数值校验全绿。
2. **✅ 接缝自动质检关卡（[`qa.py`](./src/p1_training/qa.py)，`p1-train --stage qa [--qa-strict]`）**：
   - 自动按全量 SH3 评估内外层接缝亮度差（门禁 `≤ 0.03`）、接缝覆盖度比（门禁 `≥ 0.80`）与内层相对 P0 原皮亮度漂移（门禁 `≤ 0.04`）；已记录 Run v3 基线（`seam_luma_diff=0.157`, `seam_coverage_ratio=0.362`, `inner_luma_drift=+0.046`）。
3. **✅ Run v4 瑕疵治本方案（F1–F5，待 Colab 重训实测）**：
   - **F1 单来源皮肤锚定 + 局部皮肤面深度裁剪**：`outer_shell.py` 估计每面局部 P0 皮肤高度避免脸颊可见点被误删，扩展过渡带，并在 `flame_gaussian_model.py` / `train.py` 加入 `anchor_dc / anchor_rest / anchor_op` 锚定损失，让皮肤锁定环绕高清原色；
   - **F2 眼周监督收紧**：`merge.py` 将环绕眼部软遮挡收窄至虹膜核心（`±7×4.5 mm`），眼睑与眼下皮肤恢复高清环绕监督；
   - **F3 全景前景覆盖度损失**：`train.py` 新增 `_build_alpha_weight_map`（`LAMBDA_ALPHA=0.40`），要求前景内渲染不透明度匹配抠图掩码；
   - **F4 按面密度上限**：`gaussian_model.py` / `flame_gaussian_model.py` 区分皮肤面（`1.6×`）、眼周皮肤（`1.25×`）与可学习区域（眼球/口腔/牙齿 `8.0×`）的增密上限，杜绝眼周堆叠发糊；
   - **F5 下颌与过渡带覆盖保护**：扩大下巴下方内层延伸并保护过渡带 Partition-of-Unity 覆盖率。
4. **✅ 追踪提速 + 一键打包与断点续跑（`landmark_detector_star.py`, [`bundle.py`](./src/p1_training/bundle.py)）**：
   - STAR 检测器优先沿用上一帧人脸框，仅在尺度/位移超阈值或首帧时在缩半图上回退 dlib HOG；
   - 新增 `p1-train --stage bundle` 自动组装最小训练包 `p1_bundle.tar.gz` + SHA-256 清单，并在 `<work-dir>/.stage_done/` 写入阶段完成标记支持 `--stage all` 断线自动跳过已完成阶段（上游重跑时自动失效下游标记）。

### 阶段 B（中期 · P2 采集升级与画质跃升）

1. **落实 P2 高质量采集 SOP 与 iOS `CaptureKit` 升级**：
   - 环绕采集规范：正前方 1 米设固定注视标记，消除初始斜视偏差；
   - 动态采集规范：40–50 cm 近距录制 2–3 分钟，使**人脸高度占画面 ≥ 50%**（脸宽 ≥ 700 px），覆盖标准音素表、露齿笑、嘟嘴、自然眨眼与轻度转头，同步保证高信噪比近距录音（> -20 dB）；
   - 在 `MemoryHaven-iOS/CaptureKit` 开启 `ARFaceTracking`，采集时直接随帧落盘 52 维 ARKit blendshapes 与眼球注视先验，作为 `vhap_track.py` 的强初始化与正则约束，彻底根除单目嘴型与眨眼歧义。
2. **动态细节与重光照能力增强**：
   - 引入更精细的口腔/舌体程序化模板或轻量隐式口腔场，提升大开口及侧视口型真实感；
   - 探索可重光照/镜面反射解耦（将 `SequenceLightingAdapter` 进一步升级为环境光球谐系数解耦），支持 Web/iOS 端在暖光/冷光/回忆场景下自然换光而不发灰；
   - 评估为颈部/发丝外沿引入轻量化残差 LBS 权重或次级形变场，缓解大角度转头时的僵硬感。

### 阶段 C（中长期 · 端侧闭环与 P3 产品级验收）

1. **iOS `DemoKit` Metal 端侧全对齐**：
   - 将 `FLM1` + 紧凑 `GVA2/GVA3` + `DRV1` 运行时协议移植至 `MemoryHaven-iOS/DemoKit` Metal Compute Shader，实现手机端 60 FPS 离线渲染与语音实时驱动，与 Web 端共用同一套 `p1-training` 产出资产。
2. **P3 本人音色融合与自动化盲测验收体系**：
   - 结合高质量采集的本人语料，打通「LLM 对话 → 本人音色 TTS → `avatar-speech-driver` 实时 118D FLAME 驱动 → `p1-training` 3DGS 数字人实时渲染」完整陪伴体验闭环；
   - 建立自动化验收流水线：每次模型升级自动输出「渲染视频 vs 本人实拍视频」并排 H.264 `.mp4`、定量指标（PSNR / SSIM / LPIPS / 唇部 SyncNet 同步分 / 帧率 / 显存），辅以人工并排盲测作为上线硬门禁。
