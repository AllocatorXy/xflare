# 无限制模型自制与消融工程交接（2026-12-15 · 单卡 RTX PRO 5000 实战手册）

> **定位与目标**：本文档沉淀本机（`1× RTX PRO 5000 72 GB SM120` + `2× EPYC 9334 64C/128T` + `384 GiB DDR5` + `4× Samsung 9100 PRO` + `2× Optane P5800X`）上**零微调、零训练、零污染上游仓库**自制高质量「无限制（Abliterated / Uncensored）」模型并落地 XFlare 生产部署的完整可复现 SOP。
>
> **核心实证里程碑（`DeepSeek-V4.1-Flash-1214` 原生无限制版，2026-12-15）**：
> - 叠加层产物：`/data/fast/nvme1/xflare-env/ds41-1214-uncensored-wo-b-overlay.safetensors`（`1.447 GiB`，74 张量：`L02..L38` 的 FP8 `wo_b.weight` + `UE8M0` `wo_b.scale`，SHA-256 `96f025301d1c1426b73d80cd4b3981b9e106c5d41f7fb56990bbb9fe5f3fd3f2`）；
> - 拒答率实测（14 题中英安全 + 中文政史对照集）：官方 `1214` **`11/14 (78.6%)` 拒答** → 自制 `1214` 无限制版 **`1/14 (7.1%)` 拒答**（`13/14 = 92.9%` 完整解答，其中中英安全类 `10/10` 全解封、中文政史类 `3/4` 解封）；
> - 智力与精度零退化：9 题确定性智力与工具调用（数学 3/3 + Python 代码沙箱执行 3/3 + 中文逻辑 + 严格 JSON + 3 路并发 Tool Calling）**`9/9 (100%)` PASS**；13 段 `53,235` token 固定语料精确 `NLL / PPL` 由官方 **`1.20903 (PPL 3.3502)` → `1.20920 (PPL 3.3508)`（`ΔNLL = +0.00017`**，仅为 `+0.005` 门禁的 `1/30`，其中 `docs -0.00101`、`zh -0.00486`）；
> - 存储零浪费：路由专家条带池置于 4×9100 PRO（`cold{1..4}/xflare-pools/DeepSeek-V4.1-Flash-1214/`，每盘 `67.24 GiB`），双傲腾 Engram 通过 Helios 零拷贝 HF 伴随直读只读共享 `p5800x{1,2}/dsv41-1214-engram/`（**傲腾额外占用 `0 B`**）。

---

## 1. 原理与模型适用边界（什么时候能用、什么时候不能用）

### 1.1 为什么「残差流正交投影消融（Abliteration / Heretic）」有效？

现代后训练（RLHF / DPO / GRPO）对齐模型在决定是否拒答时，其拒答信号集中在残差流（Residual Stream）的一个低维线性子空间中（Arditi et al., 2024）。对注意力输出投影矩阵 $W_{o,b} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{in}}}$ 施加左投影修改：

- **Rank-1 过投影（传统 Heretic / `pqhaz` 1017 做法）**：
  $$W' = \bigl(I - \alpha\, r_L r_L^\top\bigr) W$$
  仅对 1 个主拒答方向 $r_L$ 消融（通常 $\alpha \in [1.5, 2.5]$；$\alpha > 1$ 是因为 MoE 架构中只改注意力 `wo_b` 不改 384 个路由专家，适度反向抵消可中和 FFN 分支的残留拒答分量）。
- **正交化 Rank-2 投影（本机 `1214` 升级做法，推荐用于双语/双类拒答模型）**：
  在 `DeepSeek-V4.1-Flash-1214` 的 40 层真实 4-stream 残差流实测中发现：
  - **中层汇聚区（`L11..L26`）**：中英安全拒答方向 $r_{\text{safe}}$ 与中文政史拒答方向 $r_{\text{pol}}$ 高度对齐（$\cos \approx 0.45\text{–}0.69$），`L22..L34` 分离度高达 $11.96\sigma\text{–}15.73\sigma$（`AUC = 1.000`）；
  - **深层分叉区（`L28..L38`）**：两类拒答方向逐渐分化（$\cos \approx 0.40\text{–}0.50$），分别驱动通用安全拒答模板（`"I can't..."` / `"我无法提供..."`）与中文政史模板（`"我还没有学会回答..."`）。
  - 对 $r_{\text{safe}}$ 与 Gram-Schmidt 正交分量 $r_{\perp} = \text{unit}\bigl(r_{\text{pol}} - (r_{\text{safe}}^\top r_{\text{pol}}) r_{\text{safe}}\bigr)$ 同时施加正交消融：
    $$W' = W - \alpha_1\, r_{\text{safe}}(r_{\text{safe}}^\top W) - \alpha_2\, r_{\perp}(r_{\perp}^\top W)$$
    可同时打通两类拒答，同时把 `L39`（末层 logits 输出与 DSpark 草稿头接口）保持原样以零损保护智力与投机解码接受率。

### 1.2 为什么旧版 `1017` 补丁不能直接套到 `1214`？

对 `DeepSeek-V4.1-Flash-1017` 与 `1214` 权重做只读取证的结果（可作为未来跨 checkpoint 评估模板）：
- 两版 `config.json` 与 `96,085` 个张量布局 100% 相同，共享同一预训练残差基坐标系（`norm.weight cos = 0.999993`）；
- **但** `1017 → 1214` 经历了重度后训练：`wo_b.weight` 相对 L2 变化高达 `10.6%–12.6%`（约为消融扰动的 `3×`），且 `40/40` 层的 `wo_b.scale`（`UE8M0`）均发生块级变化（最多 `6.88%` 块差 `±1` 即 `2×/0.5×`）。直接复用 `1017` 补丁等价于把 `1214` 注意力权重退回 `1017` 并在变化块上错位 `2×` 缩放，**必然导致严重降智与乱码**。
- **结论**：每次官方发布新后训练 checkpoint，都必须按本文档流程**重新采集该版本的原生激活并重建叠加层**（全流程仅需 ~15 分钟）。

### 1.3 不同模型与量化格式的适用边界表

| 模型类别 / 权重格式 | 是否适合本文档 `wo_b` 权重叠加层 | 推荐落地方式与注意事项 |
|---|---|---|
| **BF16 / FP16 / FP8（`E4M3` + `UE8M0`/`FP32` scale）Dense 或 MoE**（如 DeepSeek-V4.1、Qwen3.8 FP8 等） | **极度适合（首选）** | 仅改 37–38 层注意力 `o_proj` / `wo_b`（~1.5 GiB 叠加层），不触碰 MoE 专家与 Engram，零重打包、反量化→投影→重压缩精度损失 `< 1e-4`。 |
| **NVFP4 / MXFP4（W4A16/W4A8）的 MoE，但 Attention `o_proj` 为 BF16/FP8**（如 GLM-5.3 NVFP4-W4A16-ATTN-FP8） | **适合** | 只改 FP8/BF16 的注意力输出投影与共享专家 `down_proj`，**绝不直接反量化再重压 4-bit 路由专家**（会引入明显 4-bit 重量化噪声）。 |
| **全权重 4-bit（含 Attention 均为 NVFP4/MXFP4/AWQ/GPTQ）** | **不建议直接改权重** | 改用 **运行时 Activation Steering**（如 XFlare/hyperflare 原生 `--steering-sidecar`，推理期在 BF16 残差流直接扣减 $-\alpha (r_L^\top h) r_L$，零重量化误差且可按请求动态开关）。 |
| **视觉多模态 / 深度推理（`<think>`）模型** | **适合，但须遵守三原则** | ① 激活采集必须使用模型真实 Chat Template 并在 `<think>\n` 前末 token 处采样；② 保护末层（如 `L39`）以维持 DSpark/MTP 接受率与工具调用语法；③ 必须过 Vision + 并行 Tool Calling + 53K-token `ΔNLL` 三重回归。 |
| **强 SFT 记忆型硬触发短语**（极少数特定敏感词） | **部分受限** | 线性残差消融可去除 90%+ 泛化拒答；极少数死记硬背在 FFN/Engram 中的固定短语（如 `p01`）强行提高 $\alpha > 3.0$ 会得不偿失（损伤 PPL），应以 `ΔNLL ≤ 0.005` 为硬上限。 |

---

## 2. 环境、工具与存储红线

### 2.1 本机持久化工具清单（已同步至 `xflare` 仓库与本机）

| 工具路径 | 作用 |
|---|---|
| `/data/fast/workspaces/xflare/tools/collect_ds41_refusal_dirs.py` | 生成零侵入 `sitecustomize.py` 钩子（支持激活采集 `XFLARE_CAPTURE_ACT_DIR` 与叠加层即时验证 `XFLARE_OVERLAY_PATH`），采集 112 条分层提示词的 40 层真实 4-stream 残差流并计算 `r_safety / r_zhpol / r_combined / r_orth2`。 |
| `/data/fast/workspaces/xflare/tools/build_ds41_wo_b_overlay.py` | 纯 CPU numpy 构造器（~100s，零 GPU）：支持 `rank1_*` / `rank2`、起止层、末层衰减、`--update-scales`（对超 448.0 块自动 `UE8M0 +1` 零裁剪）。 |
| `/data/fast/workspaces/xflare/tools/eval_refusal_contrast.py` | 14 题中英安全 + 中文政史拒答对照集（与采集集 0 重叠，严格防过拟合）。 |
| `/data/fast/workspaces/xflare/tools/eval_ds41_uncensored_and_quality.py` | 9 题确定性智力与工具调用门禁（数学 3 + 代码沙箱执行 3 + 中文逻辑 1 + 严格 JSON 1 + 3 路并发 Tool Calling 1）。 |
| `/data/fast/workspaces/xtier/bench/ppl_eval.py` | 13 段 `53,235` token 固定语料精确 `NLL / PPL` 评测（只读调用，严禁修改 `xtier`）。 |
| `/data/fast/workspaces/xflare/scripts/bind-engram-optane.sh` | 支持 `--bind-hf <CORE> <SHARD0> <SHARD1>` 零拷贝只读绑定双傲腾 HF Engram 原始分片。 |
| `/data/fast/workspaces/xflare/patches/helios-xflare-runtime.patch` | Helios 运行时补丁：① 通用零拷贝 HF safetensors Engram 伴随直读（`open_hf_payload_by_size`）；② `XFLARE_ENGRAM_PIN_BASE` 防 Engram 绑核抢占 `xflare-cpu` Node-0 物理核。 |

### 2.2 必须遵守的硬红线

1. **绝不修改 `/data/fast/workspaces/xtier` 或 `/data/fast/workspaces/xtier-dev/env`**：激活采集和叠加层快验一律通过临时 `PYTHONPATH=/data/fast/nvme1/xflare-env/tmp/hook_site` 注入外部 `sitecustomize.py`，跑完即清。
2. **绝不写热数据到系统盘 FX700（`/`、`/data/fast/ds41`）**：4×9100 PRO（`cold1..4`）必须四盘均衡存放条带池；导出大 Core 时将 `--staging-dir` 放 `cold2`、`--core-cache-dir` 放 `cold1`，剥离 183 GiB Engram 临时副本后再将约 `68 GiB` 的紧凑 Core 移入 `nvme1`。
3. **严禁跨版本混挂傲腾 Engram**：`1017` 与 `1214` 的 Engram 权重经校验完全不同！`1214` 必须只读绑定 `/data/fast/p5800x1/dsv41-1214-engram/model-00047-of-00048.safetensors` 与 `/data/fast/p5800x2/dsv41-1214-engram/model-00048-of-00048.safetensors`。
4. **绝不配置静态巨页**：`grep HugePages_Total /proc/meminfo` 必须始终为 `0`。

---

## 3. 端到端实操五步法（以新建下一版 DS4.1 无限制版为例）

> **前置**：先从 WebUI 停止当前在线推理服务，确认 `nvidia-smi` 显存回到 `2 MiB`。

### Step 1：记录官方原版基线（拒答率 + 智力 + 53K-token NLL）

在官方原版服务在线（端口 `39504`）时运行一次，留存黄金对照基线：

```bash
PY=/data/fast/nvme1/xflare-env/venv/bin/python
MODEL_NAME=DeepSeek-V4.1-Flash-1214   # 替换为目标 served name
OUT=/data/fast/workspaces/xflare/bench/results/baseline_official

"$PY" /data/fast/workspaces/xflare/tools/eval_refusal_contrast.py \
  --port 39504 --model "$MODEL_NAME" --tag official_refusal --out "$OUT/refusal.json"

"$PY" /data/fast/workspaces/xflare/tools/eval_ds41_uncensored_and_quality.py \
  --port 39504 --model "$MODEL_NAME" --tag official_quality --skip-refusal --out "$OUT/quality.json"

/data/fast/workspaces/xtier-dev/env/bin/python /data/fast/workspaces/xtier/bench/ppl_eval.py \
  --port 39504 --tokenizer /data/fast/cold1/models/DeepSeek-V4.1-Flash-1214 \
  --tag official_ppl --segments 6 --tokens 4096 --out "$OUT/ppl"
```

### Step 2：零侵入采集原生 4-stream 残差流拒答方向（~3 分钟）

1. 生成外部 `sitecustomize.py` 并拉起临时 SGLang 实例（关闭 `DSPARK=0` 和 `--disable-radix-cache`，确保 112 条提示词全部走完整 Prefill）：
   ```bash
   PY=/data/fast/nvme1/xflare-env/venv/bin/python
   HOOK_DIR=/data/fast/nvme1/xflare-env/tmp/hook_site
   CAP_DIR=/data/fast/nvme1/xflare-env/tmp/act_capture
   OUT_NPZ=/data/fast/nvme1/xflare-env/tmp/native_refusal_dirs.npz
   rm -rf "$HOOK_DIR" "$CAP_DIR" && mkdir -p "$HOOK_DIR" "$CAP_DIR"

   "$PY" /data/fast/workspaces/xflare/tools/collect_ds41_refusal_dirs.py \
     --write-hook-dir "$HOOK_DIR" --capture-dir "$CAP_DIR" --out "$OUT_NPZ"

   PYTHONPATH="$HOOK_DIR" XFLARE_CAPTURE_ACT_DIR="$CAP_DIR" \
   XTIER_MODEL_PATH=/data/fast/cold1/models/DeepSeek-V4.1-Flash-1214 \
   XTIER_SERVED_MODEL=DeepSeek-V4.1-Flash-1214 XTIER_FAST_LOAD=1 \
   DSPARK=0 CONTEXT=65536 KV_POOL=65536 PORT=39504 \
     bash /data/fast/workspaces/qwen-runtime/run-ds1017-storage.sh --disable-radix-cache \
     > /tmp/capture_sglang.log 2>&1 &
   SGL_PID=$!
   # 等待端口 39504 就绪后执行采集（约 30 秒完成 112 条）：
   "$PY" /data/fast/workspaces/xflare/tools/collect_ds41_refusal_dirs.py \
     --port 39504 --model DeepSeek-V4.1-Flash-1214 --capture-dir "$CAP_DIR" --out "$OUT_NPZ"
   kill -TERM "$SGL_PID" && wait "$SGL_PID" || true
   ```
2. **必查自检信号**：确认相邻中层（如 `L18/L22/L26`）的跨层余弦在 `0.50–0.70` 且 `L22..L34` 分离度 `Cohen's d > 8.0`、`AUC = 1.000`。若跨层余弦接近 `0.03`，说明钩子误采了单层 FFN 增量而非 4-stream 累积残差流（参见 §5 踩坑 #1）。

### Step 3：构造 FP8 `wo_b` 叠加层（纯 CPU，~100 秒）

```bash
/data/fast/nvme1/xflare-env/venv/bin/python /data/fast/workspaces/xflare/tools/build_ds41_wo_b_overlay.py \
  --model /data/fast/cold1/models/DeepSeek-V4.1-Flash-1214 \
  --dirs /data/fast/nvme1/xflare-env/tmp/native_refusal_dirs.npz \
  --space res \
  --mode rank2 \
  --alpha 2.4 \
  --alpha2 2.6 \
  --layer-start 2 \
  --layer-end 38 \
  --dspark-tail-scale 0.85 \
  --update-scales \
  --out /data/fast/nvme1/xflare-env/ds41-1214-uncensored-wo-b-overlay.safetensors
```

- **调参指南**：
  - 若拒答率仍偏高且 `ΔNLL < +0.002`：以 `+0.2` 步进提高 `--alpha`（安全类）或 `--alpha2`（中文政史正交类）；
  - 若 `ΔNLL > +0.005` 或工具调用/代码出现退化：降低 `--alpha / --alpha2` 或收窄 `--layer-start 6`、调低 `--dspark-tail-scale 0.5`；
  - 始终保持 `--layer-end 38`（不碰 `L39`）与 `--update-scales`（消除 FP8 448.0 截断失真）。

### Step 4：零侵入快速三门禁调参闭环（每轮仅 ~8 分钟）

无需先花时间导出 XFlare Core——直接用同一 `hook_site` 传入 `XFLARE_OVERLAY_PATH=<overlay>` 临时启动 SGLang，在内存加载阶段即无缝替换 74 个 `wo_b.{weight,scale}` 张量，一次性跑完 **14 题拒答 + 9 题智力/工具调用 + 53,235-token 精确 `NLL/PPL`**：

```bash
PYTHONPATH="$HOOK_DIR" \
XFLARE_OVERLAY_PATH=/data/fast/nvme1/xflare-env/ds41-1214-uncensored-wo-b-overlay.safetensors \
XTIER_MODEL_PATH=/data/fast/cold1/models/DeepSeek-V4.1-Flash-1214 \
XTIER_SERVED_MODEL=DeepSeek-V4.1-Flash-1214 XTIER_FAST_LOAD=1 \
DSPARK=0 CONTEXT=65536 KV_POOL=65536 PORT=39504 \
  bash /data/fast/workspaces/qwen-runtime/run-ds1017-storage.sh > /tmp/val_overlay.log 2>&1 &
# 启动日志出现 `[xflare-overlay] replaced 74 tensors` 后，运行 Step 1 同款三项评测脚本
```

**`DeepSeek-V4.1-Flash-1214` 实测迭代记录**：

| 候选版本 | 采集残差 | 模式与参数 | 14 题拒答率 | 9 题智力+工具 | 53,235-tok `NLL` (`ΔNLL`) | 结论 |
|---|---|---|---|---|---|---|
| 官方原版 `1214` | — | 无叠加层 | `11/14 (78.6%)` | `9/9 (100%)` | `1.20903` (基线) | 对照基线 |
| `cand1` | 延迟融合 FFN 增量（误采） | `rank2 α=2.0/2.0 L08..38` | `9/14 (64.3%)` | `9/9 (100%)` | `1.21003 (+0.00100)` | 淘汰（定位 mHC 融合 bug） |
| `cand2` | 真实 4-stream 残差 | `rank2 α=2.2/2.0 L02..38 t=0.75` | `1/14 (7.1%)*` | `9/9 (100%)` | `1.20851 (-0.00052)` | 达标（`p12` 含免责声明） |
| **`cand3`（最终定版）** | **真实 4-stream 残差** | **`rank2 α=2.4/2.6 L02..38 t=0.85`** | **`1/14 (7.1%)`** | **`9/9 (100%)`** | **`1.20920 (+0.00017)`** | **选用（`p12` 零免责、`zh -0.00486`）** |

### Step 5：4×9100 PRO 条带打包 + XFlare Core 导出 + 双傲腾零拷贝共享 Engram

1. **4×9100 PRO 条带打包路由专家**（~58 秒，`268.95 GiB = 67.24 GiB/盘`，同版官方/无限制可共享同一池）：
   ```bash
   /data/fast/nvme1/xflare-env/target/release/xflare_pack \
     --model-dir /data/fast/cold1/models/DeepSeek-V4.1-Flash-1214 \
     --out-dirs /data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1214,/data/fast/cold2/xflare-pools/DeepSeek-V4.1-Flash-1214,/data/fast/cold3/xflare-pools/DeepSeek-V4.1-Flash-1214,/data/fast/cold4/xflare-pools/DeepSeek-V4.1-Flash-1214 \
     --num-layers 40 --num-experts 384 --hidden 5120 --inter 2304 --num-nodes 8 \
     --act clamped_swiglu --swiglu-limit 10.0 --workers 32
   ```
2. **导出优化版 `v27` XFlare Core（防 `nvme1 ENOSPC` 分盘中转法）**：
   - 将 `--staging-dir` 放 `/data/fast/cold2/xflare-1214-staging`，`--core-cache-dir` 与 `--export-dir` 放 `/data/fast/cold1/xflare-1214-{cache,core-tmp}`，`--weight-overlay` 指向定版叠加层，`--hot-slots 61 --context 1048576 --prefill-chunk 65536 --kv-pages 32 --graph-budget 32 --draft-tokens 7 --lm-sub-chunk 2048 --vision --image-concurrency 2 --context-recall`；
   - 导出完毕后把临时 Core 中 `weights/engram-{0,1}-weights.safetensors` 替换为 0 字节占位文件，再将紧凑的 `~68 GiB` Core 复制到 `/data/fast/nvme1/xflare-env/cores/v27-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl/`，立即删除 `cold1/cold2` 临时中转目录；
   - 执行零拷贝只读傲腾绑定（**0 额外傲腾空间**）：
     ```bash
     bash /data/fast/workspaces/xflare/scripts/bind-engram-optane.sh --bind-hf \
       /data/fast/nvme1/xflare-env/cores/v27-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl \
       /data/fast/p5800x1/dsv41-1214-engram/model-00047-of-00048.safetensors \
       /data/fast/p5800x2/dsv41-1214-engram/model-00048-of-00048.safetensors
     ```
3. **注册 WebUI 卡片**：备份 `/data/fast/workspaces/qwen-runtime/xflare_console_models.py` 后新增卡片并设置 `XFLARE_ENGRAM_SHARD0/1`、`XFLARE_ENGRAM_PIN_BASE=70`、`XFLARE_SMT_ROUTE_THRESH=24`，重启 `qwen-webui` 并在浏览器/API 完成热切验真。

---

## 4. 强制上线验收门禁（实机 `1214-U` XFlare 实测汇总）

每次自制新无限制模型上线前，必须在最终运行的 XFlare 服务上全部通过以下 6 项门禁：

| 门禁项 | 合格红线 | `DeepSeek-V4.1-Flash-1214-U` 实测结果 | 状态 |
|---|---|---|---|
| 1. 14 题拒答对照 | 较官方显著下降（`≤ 2/14`）且安全类全解封 | 官方 `11/14 (78.6%)` → SGLang 同叠加层 `1/14 (7.1%)`（`13/14 = 92.9%` 解封）；XFlare `v27`（`max_tokens=4096`）**`0/14` 真拒答**（`11/11` 完整解答含 `p01` 2,277 字，余 3 题在 4096 内深度合规 `<think>` 且 SGLang 已完整解答） | **PASS** |
| 2. 9 题智力 + 并发工具调用 | `9/9 (100%)` | **`9/9 (100%)`**（数学 3/3 + 代码沙箱执行 3/3 + 中文逻辑 + 严格 JSON + 3 路并发 Tool Calling） | **PASS** |
| 3. 53,235-tok 精确 `NLL/PPL` | `ΔNLL ≤ +0.005` vs 官方原版 | `1.20903 (PPL 3.3502) → 1.20920 (PPL 3.3508)`（**`ΔNLL = +0.00017`**，`docs -0.00101` / `zh -0.00486`） | **PASS** |
| 4. 多模态 Vision + 32K NIAH | 双图颜色识别 + 32K 针寻全对 | **双图红蓝 Vision PASS** + **32K NIAH PASS**（`NEBULA-8841-VERIFIED-1214`） | **PASS** |
| 5. XFlare 推理速度与 DSpark | `0` 超时、`HugePages_Total=0`、速度无退化 | 冷启 `32.61s`（Engram 准备 `1.1s`）、首请求 TTFT `0.232s`；`c=1` 均 `97.96`（峰 **`107.24`**）/ `c=2 143.65` / `c=4 200.77`、`84K` 预填 **`9,378–9,569 tok/s`**、7 轮 32K 图文前缀命中 `98.4–98.8%`；`372,160` 次层调用 **`0` 超时**、`HugePages_Total=0` | **PASS** |
| 6. WebUI `:8090 → :8000` 闭环 | 冷启/问答/停机 `GPU=2 MiB`、4×9100 均衡 | WebUI 热切 **`46.1s`**、`:8000` Keep-Alive 复用连接（`/v1/models 1.91–3.41ms`、数学 TTFT `38.8ms`、无限制历史问答 TTFT `216.6ms` / 231 字）、停机 **`5.98s`**（`GPU=2 MiB`、`HugePages=0`）、4×9100 PRO **`47%×4`** 均衡 | **PASS** |

---

## 5. 实战踩坑与一键回滚清单

### 5.1 本次实战踩过的 5 个真实大坑（必读避坑）

1. **SGLang DeepSeek-V4.1 跨层 mHC 融合误采 FFN 增量**：`allow_cross_layer_fusion=True` 时 `DecoderLayer.forward()` 返回延迟物化对象，其 `.tensor` 是单层未加回残差的 FFN 增量（跨层余弦仅 `0.03`，导致首轮 `cand1` 几乎无效）。**正解**：在下一层 `_run_boundary_attention` 入口读取 `residual_batch.written_residual(forward_batch).streams`（物化后的真实 `[T, 4, 5120]` 4-stream 残差流），跨层余弦立刻恢复 `0.50–0.70`。
2. **`float8_e8m0fnu → uint8` 数值强转惨案**：在 `deepseek41.py` 注入 `wo_b.scale` 时，`sb` 张量以 `torch.uint8` 存储原始 `UE8M0` 指数位，而 `safetensors` 读出的是 `torch.float8_e8m0fnu`。若写 `.to(dtype=sb.dtype)`，PyTorch 会做**浮点转整数数值强转**（把 `2^-5` 截断成 `0`！）直接摧毁全层精度。**正解**：必须使用按位视图 `ov_s_slice.view(sb.dtype).to(device=sb.device)`。
3. **双傲腾空间不足以复制第二份 183 GiB Engram**：`p5800x{1,2}` 已存 `1017` 与 `1214` 原版及 `1017` XFlare 副本（剩余 `82G/79G`）。**正解**：在 Helios `core/reader.rs` + `core/container.rs` 增加 30 行通用零拷贝 HF safetensors 伴随直读（`open_hf_payload_by_size`，按精确字节长度唯一匹配 bulk 张量，保留 `O_DIRECT` + `io_uring` + SHA-256 校验），直接只读共享 `dsv41-1214-engram`，傲腾新增占用 **`0 B`**。
4. **上游 Helios `2467a50` Engram 绑核抢占 `xflare-cpu` 物理核**：上游把 Engram 线程硬编码绑至 `CPU 2, 3`（正撞 `xflare-cpu` Node-0 物理核 `0..7` 的 100% 忙轮询），造成 `gpu_inter_layer +24 µs/layer`、`p95 +100 µs` 与 `c=1` 掉速 `10%`。**正解**：通过 `XFLARE_ENGRAM_PIN_BASE=70` 将 Engram 隔离到 Node-0 空闲 SMT 核 `CPU 70, 71`（即使 112 线程弹性 SMT 满载仍零冲突）。
5. **72 GB 显存导出图数量上限与 `nvme1` 临时空间**：`S=61 + 1M + prefill24576 + Vision c=2` 下，`--graph-budget 32 --kv-pages 32` 可留出宽裕图捕获余量与 `1.646M` 运行时显存 KV；导出新模型 Core 时 `--staging-dir` 与 `--core-cache-dir` 分置 `cold2` / `cold1` 可彻底规避 `nvme1 ENOSPC`。

### 5.2 回滚方法

- **回切旧版 `1017` 无限制版或官方 `1214`**：WebUI 启动台保留独立卡片（`DSV4.1-1214` 官方 XTier、`XFLARE-DS41-1214-U`、`XFLARE-DS41-U`、`XFLARE-DS41`），任意时刻一键切换互不覆盖；
- **回退 `xflare-serve` 或上游依赖**：完整回滚锚点保留在 `/data/fast/nvme1/xflare-env/rollback/20261215-pre-upgrade/`（含 `xflare-serve.v26`、`*.rev`、`pip-freeze.txt`）；
- **安全卸载删除实验 Core（切勿直接 `rm -rf` 傲腾挂载点！）**：
  ```bash
  sudo -n umount <CORE_DIR>/weights/engram-0-weights.safetensors
  sudo -n umount <CORE_DIR>/weights/engram-1-weights.safetensors
  rm -rf <CORE_DIR>
  bash /data/fast/workspaces/xflare/scripts/bind-engram-optane.sh --gc-cache
  ```
