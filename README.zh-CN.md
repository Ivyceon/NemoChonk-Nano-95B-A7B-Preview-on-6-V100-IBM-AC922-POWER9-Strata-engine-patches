# NemoChonk‑Nano‑95B‑A7B‑Preview 在 6×V100（IBM AC922 / POWER9）上的 Strata 引擎补丁

[English](README.md) · **简体中文**

本仓库是一套社区补丁、工具与基准记录，用于在 **6× Tesla V100‑SXM2‑16GB**（SM 7.0、`ppc64le`）节点上，通过 **Strata** 引擎的 `nemochonk` 后端（`RubenTorney/Strata@feat/nemochonk-nano-95b`）运行 **Mistral 5 NemoChonk Nano**（`mistralai/NemoChonk-Nano-95B-A7B-Preview`，95B 总参 / 7B 激活的 MoE 模型）。

上游 fork 在 Volta 上的基线预填充只有约 600 tok/s，因为路由 MXFP4 专家是由 FP32 SIMT 内核执行的。应用本仓库补丁后，同一台 6 卡节点可以达到：

| 负载（MTP 深度 2） | 基线 fork | 本补丁集 |
|---|---:|---:|
| 25K 预填充 | 603 tok/s | **约 1,150 tok/s**（WMMA 专家） |
| 32K 预填充 | 约 600–680 tok/s | **3,475 tok/s**（TC 注意力/索引器 + 6 卡微批流水线，`chunk 8192`） |
| 解码（25K 上下文，MTP 深度 2） | 83 tok/s | **92 tok/s**（16 token 测试下 89–105 波动） |
| 模型驻留 | — | **专家 100% 驻留显存**（14,848/14,848 槽位），单条 512K 上下文可装下 |

> 本仓库只提供**源码补丁、视觉编码脚本、构建与运行脚本以及基准记录**，**不包含任何模型权重**。

---

## 特性概览

- **内置 Web UI（移植自上游 Strata 的 `serve/web`）**：打开 `http://<主机>:<端口>/` 即可使用完整单页界面——Chat、Monitor、About——由 C++ HTTP 服务直接提供。`/`、`/web/*`、`/fonts/*` 从 `tools/web`（或 `--webui-dir DIR` / `$NC_WEBUI_DIR`）读取，同时补齐页面轮询所需的 JSON 接口（`/metrics`、`/settings`、`/mcp` 以及扩展后的 `/health`）。对话走 SSE（`/v1/chat/completions`），附件可用（文本文件，以及 `/health` 中 `images=true` 时的图片 `image_url` data URL）。Monitor 与 About 实时刷新：每个连接由独立线程处理，对话请求在引擎互斥锁上串行，`/metrics` 返回真实的主机/GPU 指标（NVML 经 `dlopen` 调用，CPU/RAM/磁盘读 `/proc`）、引擎信息（版本、KV 精度、显存专家数、MTP）与实时进度（分块 prefill 的 `prompt_read`、解码 `tok_s`、最近 64 条请求）。Images 图像生成标签保持隐藏。随附的 `tools/web/app.js` 把默认采样改为贪心（temperature 0），让引擎的 MTP 投机路径保持开启，始终发送所选的采样字段，并移除了 About 中本服务未实现的 Anthropic base URL 一行。
- **OpenAI 兼容工具/函数调用（Mistral v15 格式）**：请求里的 `tools`（或旧版 `functions`）序列化进 `[SYSTEM_PROMPT]` 内的 `[AVAILABLE_TOOLS]…[/AVAILABLE_TOOLS]` 块；历史中的 assistant `tool_calls` 渲染为 `[TOOL_CALLS]name[ARGS]{json}`，`role: "tool"` 结果渲染为 `[TOOL_RESULTS]…[/TOOL_RESULTS]`。模型生成的 `[TOOL_CALLS]name[ARGS]{json}`（含并行多调用）会被解析回 OpenAI `tool_calls`——流式输出 `delta.tool_calls` 并以 `finish_reason: "tool_calls"` 收尾，非流式输出 `message.tool_calls`；`[THINK]` 思考仍照常以 `reasoning_content` 流式返回。`tool_choice: "none"` 不注入工具定义；`tool_choice: "required"` 按常规处理（不改写提示词）。
- **视觉支持（Pixtral 视觉塔）**：CLI 支持 `--image` + `--mmproj`，OpenAI 兼容 HTTP 接口支持 `image_url` / `input_image` 内容块。30 层 Pixtral 编码器由 `tools/vision_encode.py` 在 PyTorch 中运行（权重直接读取 ggml-org 的 `mmproj-*.gguf`），其输出按 llama.cpp 的 mtmd 排布方式拼入 BF16 嵌入预填充：`[IMG]`（token 10）→ N 行视觉嵌入 → `[IMG_END]`（token 13）。分辨率沿用 Pixtral 预处理（最长边上限 1540 px、边长对齐 28）；注意力按查询行分块用 fp32 计算，因此 1024×1024 图像（1405 行视觉嵌入）峰值显存仅约 3.7 GiB，可在引擎常驻 6 卡的同时正常编码。
- **MTP 支持非贪心采样（temperature > 0）**：`step_mtp_sample` 用 MTP 头按相同温度变换采出草稿分布 q，再用精确投机采样规则对目标分布 p 验证——以 min(1, p(x)/q(x)) 接受草稿 x，拒绝时从归一化残差 max(0, p − q) 采样替代 token；全部接受则从最后一个目标分布采奖励 token。p、q 与 `sample_logits` 使用完全一致的 `temperature / min_p / top_k / top_p` 变换，输出分布与不使用 MTP 时一致。贪心（`temp == 0`）仍走更快的 GPU argmax `step_mtp_greedy` 路径；HTTP 与 CLI 路径中原先“采样就禁用 MTP”的限制已移除。7.3K 提示实测 `temp 0.7 / top_p 0.95`：草稿接受率 44–50%，约 62 tok/s（无 MTP 约 55 tok/s）；同提示贪心约 77 tok/s（接受率 53%）。
- **MTP 与视觉不再互斥**：MTP 头可以直接吃嵌入行（`run_mtp_batch_emb` 等），多模态提示词下任意采样温度都能保留投机解码。
- **多模态会话的标签前缀缓存**：视觉行用 64 位 FNV‑1a 哈希（置位第 63 位）标识，文本 token 用 `id + 1` 标识，因此同一张图的后续轮次可以复用前缀（300 token 前缀实测约 86 ms 对比 646 ms）。
- **INT8 DSA KV 缓存（`--kv int8`）**：K、V、indexer-K 缓存按 token 做对称 int8 量化并配 fp32 scale（默认仍为 `--kv bf16`）。512K 下 KV 显存减半（每个 DSA 层 640 → 约 326 MiB），腾出足够空间让完整 512K 上下文也能开 `--chunk 8192` + `NC_PIPE_MB=1024`，同时保持全部专家驻留显存。模型导出本身声明了 `fp8_kv_cache: true`，此精度仍高于原始设计。512K 配置实测：7.3K 提示预填充 **3,351 tok/s**，18K 大海捞针准确召回，贪心解码约 90 tok/s（MTP d2）。
- **Tensor Core 路由专家预填充**（`k_mxfp4_w1_act_grouped_wmma` / `k_mxfp4_w2_accum_grouped_wmma`）：在 `sm_70` 上用 WMMA `16×16×16`（FP16 输入、FP32 累加）做分组 GEMM，MXFP4 权重在共享内存中即时解码。解码与 MTP 验证阶段仍走原 FP32 SIMT 内核。
- **Tensor Core 化 DSA 索引器与 MQA 注意力**（`k_dsa_indexer_scores_tc`、`k_mqa_attn_tc`）：稀疏注意力打分链路（256 维头、4 头索引器）改用 WMMA 分块。
- **6 卡微批流水线**：每个预填充 chunk 切成多个微批；每张卡一个工作线程在自己的 stream 上跑自己的 block 区间，并通过双槽环形缓冲把宽残差流交给下一张卡（支持 P2P 或固定主机内存中转）。原先逐卡串行的层执行变为跨卡重叠。
- **修复上游 MoE 分发的潜在并发缺陷**：专家分桶的临时表原先放在引擎级全局主机向量里，只在单线程下安全；流水线使其变为多线程调用，已改为 `thread_local`。

所有既有开关保持可用；每个新内核都有回退开关（`NC_PF_NO_WMMA=1`、`NC_PF_NO_TC_ATTN=1`、`NC_NO_PIPELINE=1`）。

---

## 仓库结构

```
README.zh-CN.md                                                本中文说明
patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch   相对 fork 的统一补丁（9 个文件，+3487 / -175）
tools/vision_encode.py                                         基于 PyTorch 的 Pixtral 视觉编码器（GGUF → SVE1）
tools/web/                                                     Strata Web UI 静态资源（index.html、app.js/css、sprite、字体）
scripts/build-v100.sh                                          sm_70 构建脚本（CMake + Ninja + CUDA 12.4）
scripts/download-assets.sh                                     下载模型与 mmproj 视觉权重（Hugging Face CLI）
docs/IMPLEMENTATION.md                                         各项改动说明、开关、格式与环境变量
docs/BENCHMARKS.md                                             全部实测数据（MTP 扫描、25K/32K/64K、512K 容量）
docs/NOTES.md                                                  注意事项、排查与显存预算
docs/PR_DESCRIPTION.md                                         建议的提交说明 / 向上游提 PR 的文案
LICENSE                                                        MIT（继承自 Strata）
```

---

## 环境要求

| 项目 | 本次使用的配置 |
|---|---|
| 硬件 | IBM Power System AC922，POWER9 `ppc64le`，6× Tesla V100‑SXM2‑16GB（`sm_70`） |
| 操作系统 / CUDA | Linux（ppc64le），CUDA 12.4（`nvcc` 12.4），NVIDIA 驱动 550.x |
| 工具链 | CMake ≥ 3.28、Ninja、GCC/G++（C++17）、OpenSSL（同上游 HTTP 服务端所需） |
| 引擎 | `RubenTorney/Strata` 的 `feat/nemochonk-nano-95b` 分支（快照提交 `53c5b5f6`），目录 `engine/src/nemochonk` |
| 模型 | `mistralai/NemoChonk-Nano-95B-A7B-Preview` —— Mistral 原生格式（`params.json` + `tekken.json` + 4 个 `consolidated-*.safetensors`，63.33 GB，BF16 主干 + MXFP4 路由专家），直接加载，无需转换 |
| 视觉投影 | `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`（约 3.4 GB），来自 `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` |
| 视觉编码运行环境 | 带 PyTorch、NumPy、Pillow 的 Python（优先 CUDA 构建；ppc64le 的发行版/IBM 构建或 CPU 版均可） |

补丁只改 `engine/src/nemochonk` 目录，不触碰该目录之外的任何文件。补丁基于上述公开 fork 分支生成（8 文件差异，`git apply` 可直接应用）。若分支后续有更新，可用 `git apply --3way` 或手动 rebase 补丁。

---

## 快速开始

### 1. 获取引擎并应用补丁

```bash
git clone --branch feat/nemochonk-nano-95b https://github.com/RubenTorney/Strata.git strata
cd strata
git apply /path/to/patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch
```

### 2. 为 Volta（`sm_70`）构建

```bash
CUDA_HOME=/usr/local/cuda-12.4 ../scripts/build-v100.sh .
# 或手动执行：
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
cmake --build build-nemochonk -j 48
```

产物：`build-nemochonk/strata-nemochonk` 与 `build-nemochonk/nc_unit_test`。

### 3. 下载资源

```bash
# 若模型仓库需要授权，请先在 Hugging Face 接受模型许可并登录（hf auth login）。
../scripts/download-assets.sh
# -> models/nemochonk-95b/   （4 个 safetensors 分片 + params.json + tekken.json）
# -> models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
```

### 4. 运行

完整 512K 上下文配置——实测吞吐最高（`--kv int8` 将 DSA KV 缓存减半，使 `--chunk 8192` + `NC_PIPE_MB=1024` 能在 6 张 16 GB 卡上装下；若用 BF16 KV 跑 512K 则需 `--chunk 2048` + `NC_PIPE_MB=512`）：

```bash
NC_PIPE_MB=1024 ./build-nemochonk/strata-nemochonk \
  --model models/nemochonk-95b --gpus 6 --ctx 524288 \
  --mtp 1 --mtp-depth 2 --chunk 8192 --kv int8 \
  --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --vision-python /path/to/venv/bin/python \
  --vision-script tools/vision_encode.py
```

BF16 KV 下跑长上下文（`--kv bf16`）：把 `--chunk` 降到 `2048`（或 `4096`），并让 `NC_PIPE_MB` 保持 `512`；显存预算见 `docs/NOTES.md`。

OpenAI 兼容 HTTP 服务（支持视觉与流式输出）：

```bash
NC_PIPE_MB=1024 ./build-nemochonk/strata-nemochonk \
  --model models/nemochonk-95b --gpus 6 --ctx 524288 \
  --mtp 1 --mtp-depth 2 --chunk 8192 --kv int8 \
  --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --vision-python /path/to/venv/bin/python \
  --webui-dir tools/web --port 47832 --host 0.0.0.0
```

打开 Web UI：`http://<主机>:47832/`（由引擎直接提供；`--webui-dir` 默认取 `$NC_WEBUI_DIR` 或工作目录下的 `tools/web`）。页面 Monitor 标签使用 `/metrics`、`/mcp`，设置与 About 使用 `/settings`，Chat 使用下方的流式接口，并支持文本文件与图片附件（`image_url` data URL）。

```bash
curl http://127.0.0.1:47832/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemochonk",
  "messages": [{"role":"user","content":[
      {"type":"text","text":"Describe this image."},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,...."}}]}],
  "max_tokens": 256, "temperature": 0
}'
```

带图单次 CLI：

```bash
./build-nemochonk/strata-nemochonk --model models/nemochonk-95b --gpus 6 --ctx 40960 \
  --mtp 1 --mtp-depth 2 --chunk 8192 \
  --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --vision-python /path/to/venv/bin/python \
  --gen 256 --temp 0 --chat "[IMG] Describe this image." --image /path/to/photo.jpg
```

### 5. 基准测试 / 自检

```bash
# 单元测试（内核一致性 + 引擎测试，含新增的 TC 注意力/索引器一致性测试）
./build-nemochonk/nc_unit_test

# 32K 预填充基准，MTP 深度 2，流水线
NC_PIPE_MB=1024 ./build-nemochonk/strata-nemochonk \
  --model models/nemochonk-95b --gpus 6 --ctx 40000 \
  --mtp 1 --mtp-depth 2 --chunk 8192 \
  --bench --pp 32768 --tg 16 --repeats 1
```

---

## 环境变量

| 变量 | 默认值 | 作用 |
|---|---|---|
| `NC_PIPE_MB` | `512` | 6 卡流水线的微批大小（`128`–`4096`），配 `--chunk 8192` 时 `1024` 最优。 |
| `NC_NO_PIPELINE` | 未设置 | `=1` 强制回退到原来的逐卡串行循环。 |
| `NC_PF_NO_WMMA` | 未设置 | `=1` 强制使用 FP32 SIMT 分组专家内核。 |
| `NC_PF_WMMA_ALL` | 未设置 | `=1` 对小分组也强制使用 WMMA 专家内核（测试用）。 |
| `NC_PF_NO_TC_ATTN` | 未设置 | `=1` 回退到 SIMT 版 DSA 索引器 / MQA 注意力。 |

以下情况会自动禁用流水线：单卡运行、`--dump-taps`、peer 缓冲激活、chunk 小于 `2 × NC_PIPE_MB`。

---

## 实测结果摘要（详见 `docs/BENCHMARKS.md`）

测试平台：6× V100‑SXM2‑16GB、`sm_70`，全部专家驻留显存（VRAM 命中 100%、零换入），除注明外 MTP 深度 2、`--repeats 1`、单条提示词流式基准。

**预填充（pp）与解码（tg），tok/s**

| 配置 | pp（tok/s） | tg（tok/s） |
|---|---:|---:|
| 25K，基线 fork（SIMT 专家，chunk 256） | 603 | 83 |
| 25K，`--chunk 2048`，WMMA 专家 v2 | 1,153 | 92 |
| 8K，`--chunk 2048`，WMMA 专家 v2 | 1,234 | — |
| 64K，`--chunk 2048`，WMMA 专家 v2（TC 注意力之前） | 1,050 | 88 |
| 32K，串行 `--chunk 8192`（TC 注意力 + WMMA） | 1,247 | 93 |
| **32K，流水线 `--chunk 8192`，`NC_PIPE_MB=1024`** | **3,475** | 85–93 |
| 7.3K，512K 完整配置（`--chunk 8192 --kv int8`，`NC_PIPE_MB=1024`） | **3,351** | 67（temp 0.7） |
| 18K，同一 512K 完整配置 | 2,882 | 90（贪心） |

MTP 深度扫描（pp 2048 / tg 256，chunk 256）：基线 64.45 → d1 85.44 → **d2 89.15** → d3 87.42 → d4 76.39 → d5 74.38 tok/s。推荐使用深度 2。

---

## 验证情况

- `nc_unit_test`：全部通过，含新增的 `test_tc_mqa_and_indexer_parity`：
  - TC MQA 注意力（稀疏 top‑100，T=16）：相对 FP32 CPU 参考 `cos = 0.9999986`、`max_abs = 0.00025`。
  - TC DSA 索引器打分 + top‑k（T=32）：`max_score_diff = 0.0`、`bad = 0`。
- 流水线与串行对照：1502 token 提示词，`--chunk 2048 --gen 32 --temp 0`，`NC_NO_PIPELINE=1` 与 `NC_PIPE_MB=512` 的 greedy 输出**逐字节一致**。
- WMMA 专家相对 CPU 参考（分组，5 token）：`cos = 1.0000000`、`max_abs = 0.00293`；`NC_PF_WMMA_ALL=1` 下单元测试通过。
- 稳定性：开发流水线过程中出现的崩溃（主机堆损坏、GPU 非法访存）已定位为共享的 MoE 分桶向量并发访问所致并修复；32K 下 `chunk 8192` 测试与多次重复 32K 运行均正常结束（`RC=0`）。
- 512K 配置下的 INT8 KV：服务加载显示 14,848/14,848 专家槽驻留显存（100%），`/health` 正常；18,060 token 大海捞针逐字召回密钥（`PLUM-7429-BLUE`）；工具调用、SSE 流式、`temp 0.7` 采样 MTP 与贪心路径均通过。

---

## 已知限制

- **单序列、单槽位**：引擎及其 HTTP 服务一次只处理一个请求（无连续批处理）；虽然单条 512K 上下文的权重可装下，但不支持 4 条 512K 并发会话。详见 `docs/NOTES.md`。
- **Volta 没有原生 FP8/BF16 Tensor Core**：所有 Tensor Core 计算都走 FP16 WMMA。KV 缓存默认 BF16；`--kv int8`（按 token 对称 int8 + fp32 scale，额外开销约 0.5%）可将其减半，是让 512K 上下文中 `chunk 8192` 装得下的关键；同时 indexer/attention 的 KV 读取量减半，prefill 的大头收益来自它解锁的更大 chunk。
- **`--temp > 0` 下的 MTP 是精确投机采样，但收益取决于草稿接受率**：接受率约 45–55% 时相比纯采样提升约 10–15%；同上下文贪心路径（接受率更高、GPU argmax 无宿主分布开销）仍快约 20–25%。只要开启 `--mtp 1`，引擎都会使用 MTP。
- `--chunk 8192` 相比 `chunk 2048` 每卡多占约 2.2 GiB 的 `Tmax` 相关 scratch：512K 上下文请用 `--kv int8`（最紧的卡仍余约 0.7–1.1 GiB）；若用 `--kv bf16` 则保持 `chunk 2048` + `NC_PIPE_MB=512`。
- ppc64le 的 PyTorch 轮子较少；视觉编码器只需要可用的 `torch` + `numpy` + `pillow` 环境（CPU 版可用，只是更慢）。

---

## 贡献者

- **deepseek v4.1 flash 1214** —— 负责全部移植过程：AC922（`sm_70`）上的引擎部署与编译、Pixtral 视觉塔接入与视觉编码脚本、MTP × 视觉解耦、WMMA Tensor Core 专家预填充、TC DSA 索引器 / MQA 注意力、6 卡微批流水线，以及全部基准测试与文档整理。

---

## 致谢与许可

- 引擎：**Strata** © 2026 Niko1221 及 Strata 贡献者，MIT 许可（见 `LICENSE`）；`nemochonk` 后端来自社区 fork `RubenTorney/Strata@feat/nemochonk-nano-95b`。
- 模型：**Mistral 5 NemoChonk Nano 95B A7B Preview** 由 Mistral AI 发布，权重遵循 Mistral 自身许可条款，**不包含**在本仓库中。
- 视觉投影 GGUF：由 `ggml-org` 基于同一模型转换。
- 补丁按原样以 MIT 许可提供，不附带任何担保。

*与 Mistral AI 无关联，也未获其背书。*
