# P1 Colab 训练运行手册（给后续 AI 工具）

> 适用仓库：`xiaochonzi/memory-haven-training`（默认分支 `master`，本目录）
> 本文记录 2026-12-23 在 Google Colab L4 上从零跑完一整轮 P1 训练（VHAP 跟踪 → merge → GaussianAvatars 50k → export-web → 回传本地验收）的**可复现步骤、踩坑与注意事项**。
> 先读 §8「质量天花板与已知问题」，避免重复无效重跑。

---

## 0. 当前状态快照（2026-12-23）

| 项 | 状态 |
|---|---|
| 云端训练 | 已完成一轮 run4：50000 iters / 53:52 / 最终 loss `0.0770924` / **40,522 高斯** |
| 云端产物 | `/content/work/web/` 5 个 bin（仅 VM 本地磁盘，VM 回收即丢） |
| 本地 Web | **已回滚到 run3**（`gv_avatar.bin` 39,971 高斯，sha `5b23a884b8fd…`）；run3 备份在 `samples/current_subject/p1_eval/run3_flame_bak/` |
| run4 产物 | 临时留在 `/tmp/colab_up/`（本机 `/tmp`，重启会清）；质量与 run3 同档，未采用 |
| 代码 | `p1-training` 已推 GitHub `master`（含 `8f011d7` 等 3 个修复提交）；根仓库其它改动未 commit |
| 已知未修 | `export_web.py` neutral 的 expr 漂移（曾临时修后按回滚撤回）；SH 仅导 SH1；白底无 mask 监督（详见 §8） |

---

## 1. 原理与阶段（`p1-train` 一条命令串起来）

`uv run` 入口：`p1-train --stage {fetch-assets,track,export,merge,train,export-web,all}`

1. **`fetch-assets`**：从 HuggingFace `3DAIGC/LAM-assets`（或 ModelScope `Damo_XR_Lab/LAM-assets`）下载 `LAM_human_model.tar`，抽出 `flame2023.pkl`（53MB）+ `FLAME_masks.pkl` 到 `assets/flame/`。
2. **`track`**：对 `face_dynamic/takes/take_XXXX/video.mp4` 按 `--fps`（默认 15）抽帧 → RVM ResNet50 抠图 → 调内嵌 `vhap` 跑 STAR 68 点 landmark（`njobs=4`）+ landmark-only FLAME 优化（`--exp.no-photometric`，`GlobalTracker.evaluate` 被改成只 `save_result`，避免 1080p 可视化 OOM）。
3. **`export`**：`python -m vhap.export_as_nerf_dataset --background-color white` 导出每段 take 的 `transforms.json` + `flame_param/*.npz` + 白底图。
4. **`merge`**：orbit 210 帧 + 5 段动态帧合成 `merged`：所有图白底合成（`composite_over_white`），动态帧按 per-take Umeyama 对齐到 orbit 世界（根关节枢轴公式），写出 `transforms_train.json` + `canonical_flame_param.npz` + `merge_manifest.json`。
5. **`train`**：内嵌 GaussianAvatars：`train.py -s <merged> -m <ga_out> --bind_to_mesh --iterations 50000 --interval 10000 -r 1 --sh_degree 3 --white_background`（L4 ~15 it/s，约 54 分钟）。
6. **`export-web`**：加载 `iteration_50000` checkpoint，导出 `flame_model.bin`（FLM1，烘焙该人物 shape+static_offset）、`gv_avatar.bin`（GVA1，局部高斯+SH0/SH1+binding）、`drive_neutral.bin` + `drive_take2.bin` / `drive_take5.bin`（DRV1，读取**训练后微调的** `g.flame_param`）。

---

## 2. Colab 环境准备（新 VM 一次，约 5–8 分钟）

1. 浏览器打开 Colab，`Runtime → Change runtime type` 选 **L4 GPU**（23GB；也可 A100，显存更宽裕）。
2. 用 Colab MCP / 终端在 `/content` 克隆仓库（默认分支 `master`！）：
   ```bash
   cd /content
   rm -rf /content/memory-haven-training
   git clone https://github.com/xiaochonzi/memory-haven-training.git /content/memory-haven-training
   cd /content/memory-haven-training
   ```
3. 后台跑环境安装并等日志出现 `CUDA env OK:`：
   ```bash
   nohup bash setup_cuda_env.sh huggingface > /content/p1_setup.log 2>&1 < /dev/null &
   tail -n 20 /content/p1_setup.log
   ```
   `setup_cuda_env.sh` 内容：uv 装 Python 3.10 → `.venv` → `uv pip install -e ".[cuda-runtime,dev]"` → torch 2.4.0+cu121 / torchvision 0.19.0 → pytorch3d 0.7.8 wheel → LAM Space 4 个预编译 wheel（`diff_gaussian_rasterization` / `simple_knn` / `nvdiffrast` / `chumpy`）→ `dlib` + ShenhanQian/STAR（cmake 编译，最慢的一步 ~3–5 分钟）→ 钉回 `numpy==1.23.0`、`scikit-image==0.19.3` → `fetch-assets` → import smoke。
   预期末尾：
   `CUDA env OK: 2.4.0+cu121 cuda= True numpy= 1.23.0`

### 环境注意事项
- `.venv` 必须放 Colab **本地盘**（不要放 Drive，FUSE 小文件会极慢）。VM 被回收需要重跑 `setup_cuda_env.sh`。
- **不要删除/改动** `setup_cuda_env.sh` 里 wheel 的真实文件名（`diff_gaussian_rasterization-0.0.0-cp310-...whl` 等）；`uv pip` 要求文件名带版本，之前改名为无版本文件报 `invalid wheel filename`（已修于 commit `7ef81ed`）。
- `p1_training/__init__.py` 在包导入时强制 `os.environ["MPLBACKEND"]="Agg"`（commit `8f011d7`），`vhap_track._build_subproc_env` 也给子进程设 `MPLBACKEND=Agg`：**不能删**，否则 Colab 的 `module://matplotlib_inline.backend_inline` 会让主进程 merge 或子进程 VHAP 直接 `ValueError: Key backend`。
- `numpy` 必须 1.23.0：VHAP/STAR/nvdiffrast 对更高版本 ABI 不兼容。
- 若 `setup_cuda_env.sh` 中途失败（比如网络），先看 `/content/p1_setup.log` 报错行；脚本本身无幂等断点，重跑即可（uv 缓存会加速）。

---

## 3. 数据准备与上传（本机 → Colab，~180MB / ~8 分钟）

### 3.1 本机所需原始数据
- orbit 数据集：`avatar-360-preprocess/workspace/dataset_207_colmap/`（至少需要 `transforms_train.json`、`images/frame_*.png`（RGBA）、`masks/mask_*.png`、`flame_param/00000.npz`）
- 动态视频：`samples/current_subject/face_dynamic/takes/take_0001..0005/video.mp4`（原始 1920×1080 HEVC 等）

### 3.2 打精简包（本次实际做法）
> 目的：绕开隧道带宽限制；代价是 orbit 图再压一次 JPG q95、视频转 15fps H.264 crf22（评测与 run3 同档，若带宽充足直接用原始 PNG/视频更好）。

```bash
B=/tmp/p1_bundle
rm -rf "$B" && mkdir -p "$B/orbit/images" "$B/orbit/masks" "$B/orbit/flame_param" "$B/face_dynamic/takes"
python3 - <<'PY'
import json
from pathlib import Path
from PIL import Image
src = Path("/Users/stone/亲人回忆/avatar-360-preprocess/workspace/dataset_207_colmap")
dst = Path("/tmp/p1_bundle/orbit")
doc = json.loads((src / "transforms_train.json").read_text())
for fr in doc["frames"]:
    rel = fr["file_path"]
    Image.open(src / rel).convert("RGB").save(dst / str(Path(rel).with_suffix(".jpg")), quality=95)
    fr["file_path"] = str(Path(rel).with_suffix(".jpg"))
(dst / "transforms_train.json").write_text(json.dumps(doc))
PY
cp avatar-360-preprocess/workspace/dataset_207_colmap/masks/*.png "$B/orbit/masks/"
cp avatar-360-preprocess/workspace/dataset_207_colmap/flame_param/00000.npz "$B/orbit/flame_param/"
for t in 0001 0002 0003 0004 0005; do
  mkdir -p "$B/face_dynamic/takes/take_$t"
  ffmpeg -y -i "samples/current_subject/face_dynamic/takes/take_$t/video.mp4" \
    -vf "fps=15,scale=1080:1920" -c:v libx264 -preset faster -crf 22 -pix_fmt yuv420p -an \
    "$B/face_dynamic/takes/take_$t/video.mp4"
done
tar -C /tmp -czf /tmp/p1_data.tar.gz p1_bundle
shasum -a 256 /tmp/p1_data.tar.gz
```
结果约 183MB（orbit images 82M + masks 28M + 视频 73M）。注意 `merge.py` 的 mask 路径回退规则：`masks/mask_<file stem 最后一段>.png`，所以 `frame_000000.jpg` 对应 `mask_000000.png`。

### 3.3 本机 → Colab 传输（cloudflared + Range 并行）
1. 本机起支持 Range 的 HTTP 服务（Colab 用 `Range` 头并行拉）：
   ```bash
   # /tmp/http_range_server.py（SimpleHTTPRequestHandler 支持 Range: bytes=a-b -> 206，端口 8099，root=/tmp）
   nohup python3 /tmp/http_range_server.py > /tmp/bundle_http.log 2>&1 < /dev/null &
   nohup /opt/homebrew/bin/cloudflared tunnel --url http://localhost:8099 --no-autoupdate > /tmp/bundle_cf.log 2>&1 < /dev/null &
   # 等 ~15s，取随机 URL：
   grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /tmp/bundle_cf.log | head -1
   ```
2. Colab 上用 16 路 Range 并行拉（单连接只有 ~45–50KB/s，16 路 ~400KB/s→200KB/s 总带宽 8 分钟；文件 `/tmp/pdl.py` 要点见下），完成后校验大小/sha：
   ```python
   import concurrent.futures, urllib.request, os
   u = "https://<隧道随机域名>/p1_data.tar.gz"
   size = int(urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=30).headers["Content-Length"])
   n = 16
   parts = [(i*size//n, (i+1)*size//n-1) for i in range(n)]
   # 每 part 用 Range 请求下载到 /content/p1_part{i}，容错重试，最后顺序拼接 /content/p1_data.tar.gz
   ```
3. 解压：
   ```bash
   mkdir -p /content/work && tar -C /content/work -xzf /content/p1_data.tar.gz
   # 得到 /content/work/p1_bundle/{orbit,face_dynamic}
   ```
- 起隧道后 **等 10–15 秒**再请求，否则 cloudflared 返回 530。
- `python3 -m http.server` 在 Python 3.11+ 不支持 Range；用 Range server。
- 备选：Google Drive（需人工挂载/上传，慢）；不推荐把人脸数据传 GitHub。

---

## 4. 在 Colab 启动训练 & 监控

### 4.1 启动（必须 `setsid` 脱离进程组！）
```bash
cd /content/memory-haven-training
rm -rf /content/work/run /content/work/web
setsid .venv/bin/p1-train --stage all \
  --orbit-dir /content/work/p1_bundle/orbit \
  --face-dynamic-dir /content/work/p1_bundle/face_dynamic \
  --work-dir /content/work/run \
  --web-dir /content/work/web \
  > /content/p1_run.log 2>&1 < /dev/null &
```
- **`setsid` 不可省**：Colab notebook 里跑前台/普通 `&` 的进程同属 kernel 进程组；MCP 调用超时后的中断/`Interrupt execution` 会发 SIGINT 把训练一起杀掉（本次曾把 take_0001 跟踪到 57/107 时误杀，只能整段重跑）。
- 启动用的 cell 不要长时间等待（`time.sleep` 等），否则 MCP `run_code_cell` 超时后 kernel 显示 `Waiting/Executing`，需要手动 `Runtime → Interrupt execution` 才能继续执行查询 cell——这会打断 cell，但 `setsid` 的 `p1-train` 不受影响。
- 分阶段续跑（track/export 已完成时不要 `--stage all`，否则从头重跑 VHAP）：
  ```bash
  nohup/setsid .venv/bin/p1-train --stage merge   --orbit-dir ... --face-dynamic-dir ... --work-dir /content/work/run --web-dir /content/work/web
  ...                      --stage train        （同上参数）
  ...                      --stage export-web   （同上参数）
  ```
  本次因为 merge 遇到 matplotlib bug 失败，写 `/content/resume.sh` 依次执行 `merge → train → export-web` 并用 `setsid bash /content/resume.sh > /content/p1_resume.log 2>&1 < /dev/null &` 续跑，避免重跑 56 分钟 tracking。

### 4.2 阶段耗时参考（L4，5 段 take / 1572 动态帧 + 210 orbit）
| 阶段 | 耗时 | 备注 |
|---|---:|---|
| setup_cuda_env.sh | 5–8 min | 新 VM 一次 |
| track + export | **~56 min** | RVM+STAR 1.4s/帧 CPU 主导；GPU 仅 ~938MB（landmark-only 不渲染！） |
| merge | ~4 min | 1782 张白底合成，CPU；输出 `merged/images` 1782 + `transforms_train.json` |
| train 50k | 53:52 | 14.3–15.5 it/s；GPU ~60% / 11GB 内；chkpnt 每 10k；最终 40,522 高斯 |
| export-web | ~1 min | 写出 5 个 bin |
| 合计 | **~2 小时** | |

### 4.3 监控方式（Colab MCP）
- 每个查询用新的短 python cell（`subprocess.run(..., timeout=10)` 跑只读 shell），约 2–3 分钟一次：
  - 进程：`pgrep -af 'p1-train|train.py|vhap_track'`
  - 进度：`tr '\r' '\n' < /content/p1_resume.log | grep 'Training progress' | tail -n 2`
  - 产物：`ls /content/work/web`、`ls /content/work/run/ga_out/point_cloud`
- **不要在 Colab cell 里跑长 sleep / 长命令**（MCP tool call 60–90s 超时，会留下挂起 cell）；间隔用本机 `bash sleep 150`。
- **不要 `Runtime → Restart/Interrupt`**；不要 `pkill -f "pattern"` 匹配到自己那条 shell 命令行（会自杀，比如 `pkill -f "curl.*p1_data"` 会杀自己；用 `pkill -f "pdl[.]py"` 之类括号写法）。
- 停不下来的 cell 才用 Chrome DevTools UI 点击 `Runtime → Interrupt execution` 解锁（进程组需提前 `setsid` 才不受影响）。

---

## 5. 产物回传本机

Colab 端 `/content/work/web/` **只有 5 个 bin**（没有 export_manifest.json；`used_finetuned_params: true` 等摘要只打印在 stdout 日志里）：
- `flame_model.bin` 8,782,588 B
- `gv_avatar.bin`（GVA1：`magic + N u32 + nFaces u32 + pad`）run4 3,890,128 B / N=40522；run3 3,837,232 B / N=39971
- `drive_neutral.bin` 484 B
- `drive_take2.bin` 124,620 B（264 帧）
- `drive_take5.bin` 94,884 B（201 帧）
（run3 的 `flame_model.bin` 与 run4 同 sha `22bd97…`（shape 导出相同）；`take_0002.m4a` / `take_0005.m4a` 本机已有不用替换。）

回传做法（本次）：本机 `/tmp/upload_server.py`（`do_PUT` 写到 `/tmp/colab_up/<basename>`，端口 8098）+ `cloudflared tunnel --url http://localhost:8098`；Colab 用 python `urllib.request.Request(url, data=bytes, method="PUT")` 逐个推送 5 个文件（12.8MB 约 30s），本机 `shasum -a 256` 校验与 Colab 一致。
- 覆盖前先备份现有 `avatar-360-web/public/flame/*.bin`（本次备到 `samples/current_subject/p1_eval/run3_flame_bak/`）。
- 覆盖 5 个 `.bin`，保留 `take_*.m4a`。
- 回滚：`cp -p samples/current_subject/p1_eval/run3_flame_bak/*.bin avatar-360-web/public/flame/`。
- 回传/验收结束记得 kill 掉本地 upload_server、cloudflared、vite 进程。

---

## 6. 本地门禁与可视化验收

```bash
cd avatar-360-web
npx tsc --noEmit
npm run build
node --experimental-strip-types scripts/flameAvatar.test.ts      # 断言 avatar.n >= 27652 && nf===10144
node --experimental-strip-types src/utils/gaussianMath.test.ts
node --experimental-strip-types src/utils/emotionalSpeechDriver.test.ts
```
（本次全绿；注意 `flameAvatar.test.ts` 只要高斯数 >= 27652 即过。）

可视化验收（ego-browser）：
```bash
cd avatar-360-web && npm run dev -- --host 127.0.0.1 --port 5173 > /tmp/vite_flame.log 2>&1 &
ego-browser skill          # 每次浏览器任务先读使用说明
ego-browser nodejs <<'EOF'
const task = await createTaskSpace("flame visual check");   // 已有则 useTaskSpace
const page = task.page("p1");
await page.goto("http://127.0.0.1:5173/?flame=1");
await page.waitForTimeout(3000);
await page.screenshot({ path: "/absolute/path/flame_neutral.png" });
// 取按钮中心坐标后用真实鼠标点击（JS .click() 不触发音频 autoplay）
const rect = async (t) => await page.evaluate((txt) => {
  const b = [...document.querySelectorAll("button")].find(x => x.textContent.trim() === txt || x.textContent.includes(txt));
  const r = b.getBoundingClientRect(); return { x: r.x + r.width/2, y: r.y + r.height/2 };
}, t);
const b2 = await rect("take_0002 朗读"); await page.mouse.click(b2.x, b2.y);
const bp = await rect("播放");           // 注意：页面有两个"播放"，取顶部 ?flame 工具栏那个（y 最小），不要点 Stage G 的
await page.mouse.click(bp.x, bp.y);
await page.waitForTimeout(3000);
await page.screenshot({ path: "/absolute/path/take2_playing.png" });
EOF
```
- 页面 HUD 会显示 `flame_avatar_p1 · 40,522 高斯点 · 120 FPS` 和帧号（`51/264` 等），确认真的在播放。
- 截图归档：`samples/current_subject/p1_eval/screens/`。
- 已知：`?flame=1` 是 P1 动态模式；`/` 是 P0 静态 382k Brush 模式（两者不同模型，不要混比）。

---

## 7. 排错速查

| 现象 | 原因 / 处理 |
|---|---|
| GitHub 仓库根 URL 404 | 仓库默认分支是 `master`，本地却推了 `main`。统一推 `master`，删掉 `main` |
| `setup_cuda_env.sh` 报 `invalid wheel filename` | wheel 保存时别改名，保留原始 `name-version-cp310...whl`，`--no-deps` 安装 |
| 子进程/merge 报 `Key backend: 'module://matplotlib_inline...'` | 包导入 `p1_training/__init__.py` 已强制 `MPLBACKEND=Agg`；保持此修复、`_build_subproc_env` 也设 |
| VHAP 跟踪 OOM（22GB） | `photometric` 默认 True 会 1080p 光栅化渲染；必须 `--exp.no-photometric`（`p1-train` 已默认） |
| VHAP 阶段 GPU 才 ~938MB / 慢 | 正常：landmark-only 不做像素渲染；慢在 CPU STAR 68 点检测（~1.4s/帧 × 1572 帧 ≈ 37min） |
| Colab cell 一直 `Executing/Waiting` | cell 里有阻塞命令；用 UI `Runtime → Interrupt execution` 解锁。若 p1-train 是 `setsid` 启动则不受影响 |
| `--stage all` 重启花掉 1 小时 | 已完成的阶段不要重跑；用单阶段 `--stage merge/train/export-web` 并传相同目录 |
| Colab `/tmp`、`/content` 东西没了 | VM 被回收（本次会话丢过 3 次）；训练产物必须尽快回传，或先备份到 Drive |
| 本机 `pkill -f "xxx"` 把自己 shell 杀了 | 模式匹配了当前命令行；用 `pkill -f "pdl[.]py"` 或分开命令 |
| `tar` 提示 `LIBARCHIVE.xattr.com.apple.provenance` | macOS 打的 tar 扩展属性，Linux 忽略即可，数据无损 |
| 训练/验证 loss 正常但视觉差 | 见 §8，不是训练没跑完 |

---

## 8. 质量天花板与已知问题（重要！不要盲目反复重跑）

本次 run4 与 run3 视觉同档、**没有质变**，根因不在“代码跑歪”：

1. **容量上限**：`--bind_to_mesh` 从 FLAME 10,144 个三角面各 1 高斯起步，densify 后 ~4 万，且绑死在网格表面 + LBS；P0 Brush 是 382,474 个自由高斯直接拟合 210 张 1080×1920 图。差一个数量级。
2. **导出截断 SH**：训练 `--sh_degree 3`，但 `export_web.py` 只取 `rest[:, 0:3, :]` 导出 SH1；前端 `flameAvatar.ts` 布局也只有 SH0+SH1（24 floats/splat）→ 高光/侧光/颜色表达缺失（与脸颊蓝紫斑块相关）。
3. **neutral 漂移（run3/run4 都有）**：`export_web.py` 直接 `pack_drive_track_bytes(all_118[0:1])`，把 orbit timestep 0 自由微调后的 `expr/jaw/eyes` 当 neutral（run3 exprmax 4.82，run4 6.44）→ “静止”嘴部扭曲。修法：导出 neutral 时把 `expr`、`jaw`、`eyes` 置 0（保留 rot/neck/trans）；本次临时修过、按用户要求回滚掉了，需重新合入。
4. **白底无 mask 监督**：`merge.py` 调 `composite_over_white` 后 `new_frame.pop("fg_mask_path", None)`；`dataset_readers.readCamerasFromTransforms` 只加载 RGB + `--white_background`，不用前景 mask → 发丝/轮廓周围长出白色高斯（白色绒毛团）和边界杂色。
5. **源数据弱**：5 段 15fps 视频、人脸只占 1080×1920 的 25–33%（350–450px）；VHAP 为 landmark-only 粗跟踪；网页拉到 0.62m/FOV 30° 满屏放大 → 糊。
6. 其他：`run3` 与 `run4` 的 `flame_model.bin` sha 一致，差异仅是 `gv_avatar.bin`（39,971→40,522）和 `drive_*`（run4 从 50k finetune 导出）。

**下一步真正可能有用的方向**（按性价比）：
- (a) neutral 零漂移修复（一行代码，立即改善静止态）；
- (b) 导出 SH2/SH3 并扩展前端 GPU 布局 / 或把 SH 烘焙进 dc；
- (c) 给训练加前景 alpha 监督（恢复 fg_mask_path，或白底图加 mask loss）压掉白毛团/杂色；
- (d) 降低分辨率/分块开 `photometric` 跟踪，或 `--fps 30`；
- (e) 架构升级：P0 的 382k 静态外层 + FLAME 内层 hybrid，或换 RGBAvatar reduced blendshapes / LAM 类方案；
- (f) 按 P2 SOP 重新采集（近距 40–50cm、脸占画面 ≥50%、ARKit 52 维 blendshape、平视）。

---

## 9. 复跑清单（Checklist）

- [ ] Colab 选 L4 GPU；`git clone` 到 `/content/memory-haven-training`（分支 `master`）
- [ ] `bash setup_cuda_env.sh huggingface` → 等 `CUDA env OK: 2.4.0+cu121 cuda= True numpy= 1.23.0`
- [ ] 本机打包 `p1_data.tar.gz`（~183MB）→ cloudflared Range 并行拉 → `tar -C /content/work -xzf`
- [ ] `setsid p1-train --stage all --orbit-dir ... --face-dynamic-dir ... --work-dir /content/work/run --web-dir /content/work/web > /content/p1_run.log 2>&1 < /dev/null &`
- [ ] 每 ~3 分钟短 cell 查进度（不打断 kernel；不 pkill 到自己）
- [ ] 任一阶段失败：修代码 `git pull` 后用单阶段续跑，不要重跑 track
- [ ] 确认 `Training complete` + `/content/work/web` 5 个 bin + N 高斯数
- [ ] `upload_server.py + cloudflared` 把 5 个 bin 拉回本机并 sha256 校验
- [ ] 备份旧 `avatar-360-web/public/flame/*.bin` → 覆盖 → 跑前端 5 项门禁 → ego-browser `?flame=1` 截图验收（真实鼠标点击播放）
- [ ] 清理本地 vite / cloudflared / upload_server 后台进程
- [ ] 对照 §8 判断是否真的值得替换线上产物；不满意按回滚命令恢复
