# NemoChonk‑Nano‑95B‑A7B‑Preview on 6×V100 (IBM AC922 / POWER9) — Strata engine patches

**English** · [简体中文](README.zh-CN.md)

Community patch set + tools + benchmarks for running **Mistral 5 NemoChonk Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B total / 7B active MoE) on a **6× Tesla V100‑SXM2‑16GB** (SM 7.0, `ppc64le`) node using the **Strata** engine (`nemochonk` backend, `RubenTorney/Strata@feat/nemochonk-nano-95b`).

The upstream fork's baseline prefill on Volta was ~600 tok/s because the routed MXFP4 experts were executed by an FP32 SIMT kernel. With the patches in this repository, the same 6‑GPU node reaches:

| Workload (MTP depth 2) | Baseline fork | This patch set |
|---|---:|---:|
| 25K prefill | 603 tok/s | **~1,150 tok/s** (WMMA experts) |
| 32K prefill | ~600–680 tok/s | **3,475 tok/s** (TC attention/indexer + 6‑GPU micro-batch pipeline, `chunk 8192`) |
| decode (25K context, MTP d2) | 83 tok/s | **92 tok/s** (89–105 range on 16‑token tests) |
| model residency | — | **100% of experts in VRAM** (14,848/14,848 slots), single 512K‑ctx sequence fits |

> This repository ships **source patches, a vision-encoder script, build/run scripts and benchmark notes**. It contains **no model weights**.

---

## Highlights

- **Built-in Web UI (ported from upstream Strata `serve/web`)**: opening `http://<host>:<port>/` serves the full single-page UI — Chat, Monitor and About — straight from the C++ HTTP server. `/`, `/web/*` and `/fonts/*` are served from `tools/web` (or `--webui-dir DIR` / `$NC_WEBUI_DIR`), plus the JSON endpoints the page polls (`/metrics`, `/settings`, `/mcp`, extended `/health`). Chat streams over SSE (`/v1/chat/completions`), attachments work (text files and, when `images` is true in `/health`, pictures sent as `image_url` data URLs). Monitor and About poll live: each connection is handled on its own thread while chat completions serialize on an engine mutex, and `/metrics` reports real host/GPU stats (NVML via `dlopen`, plus `/proc` for CPU/RAM/disk), engine facts (version, KV dtype, experts in VRAM, MTP) and live progress (chunked prefill `prompt_read`, decode `tok_s`, recent 64 requests). The Images tab stays hidden (no image generation). The shipped `tools/web/app.js` defaults sampling to greedy (temperature 0) so the engine's MTP speculative path stays on, always sends the chosen sampling fields, and drops the Anthropic base-URL row from About (not implemented by this server).
- **OpenAI‑compatible tool / function calling (Mistral v15 format)**: request `tools` (or legacy `functions`) are serialized into the `[AVAILABLE_TOOLS]…[/AVAILABLE_TOOLS]` block inside `[SYSTEM_PROMPT]`; assistant `tool_calls` history renders as `[TOOL_CALLS]name[ARGS]{json}` and `role: "tool"` results as `[TOOL_RESULTS]…[/TOOL_RESULTS]`. Generated `[TOOL_CALLS]name[ARGS]{json}` (incl. parallel calls) is parsed back into OpenAI `tool_calls` — streaming `delta.tool_calls` with `finish_reason: "tool_calls"` or non‑stream `message.tool_calls` — while `[THINK]` reasoning still streams as `reasoning_content`. `tool_choice: "none"` suppresses tool definitions; `tool_choice: "required"` behaves as normal (no prompt rewrite).
- **Vision support (Pixtral tower)**: `--image` + `--mmproj` for the CLI and OpenAI‑compatible `image_url` / `input_image` content parts over HTTP. The 30‑layer Pixtral encoder runs from the ggml‑org `mmproj-*.gguf` in PyTorch (`tools/vision_encode.py`) and its rows are spliced into the BF16 embedding prefill exactly like llama.cpp's mtmd chunk: `[IMG]` (token 10) → N vision rows → `[IMG_END]` (token 13). Resolution follows the Pixtral preprocessor (longest edge up to 1540 px, sides aligned to 28), and attention is computed in fp32 row chunks so a 1024×1024 image (1405 vision rows) needs only ~3.7 GiB VRAM and runs alongside the resident 6‑GPU engine.
- **MTP works for sampling too (temperature > 0)**: `step_mtp_sample` drafts tokens from the tempered MTP distribution q and verifies them against the target distribution p with the exact speculative-sampling rule — accept x with probability min(1, p(x)/q(x)), otherwise emit a token sampled from the normalized residual max(0, p − q); all accepted → bonus token sampled from the last target row. p and q use the identical `temperature / min_p / top_k / top_p` transform as `sample_logits`, so the output distribution matches non-speculative sampling. Greedy (`temp == 0`) keeps the faster GPU-argmax `step_mtp_greedy` path; the old "sampling disables MTP" restriction is gone from both HTTP and CLI paths. Measured at a 7.3K prompt, `temp 0.7 / top_p 0.95`: 44–50 % draft acceptance, ~62 tok/s vs ~55 tok/s without MTP; greedy at the same prompt: ~77 tok/s (53 % acceptance).
- **MTP × vision no longer mutually exclusive**: token embeddings can be fed to the MTP head (`run_mtp_batch_emb`), so speculative decoding stays on for multimodal prompts at any sampling temperature.
- **Tagged prefix cache for multimodal sessions**: vision rows are identified by a 64‑bit FNV‑1a hash (bit 63 set), text tokens by `id + 1`, so follow‑up turns with the same image reuse the cached prefix (e.g. 300‑token prefix: ~86 ms vs ~646 ms).
- **INT8 DSA KV cache (`--kv int8`)**: symmetric per-token int8 K, V and indexer-K caches with fp32 scales (BF16 remains the default via `--kv bf16`). Halves KV VRAM (640 → ~326 MiB per DSA layer at 512K), freeing enough headroom to run `--chunk 8192` + `NC_PIPE_MB=1024` at full 512K context with all experts in VRAM. The model export declares `fp8_kv_cache: true`, so this stays above the intended KV precision. Measured on the 512K configuration: 7.3K prompt **3,351 tok/s** prefill, 18K needle-in-haystack exact recall, ~90 tok/s greedy decode (MTP d2).
- **Tensor Core routed‑expert prefill** (`k_mxfp4_w1_act_grouped_wmma` / `k_mxfp4_w2_accum_grouped_wmma`): WMMA `16×16×16` FP16‑in/FP32‑acc grouped GEMM on `sm_70`, MXFP4 decoded on the fly into shared memory. Decode and MTP verify keep the original FP32 SIMT kernels.
- **Tensor Core DSA indexer + MQA attention** (`k_dsa_indexer_scores_tc`, `k_mqa_attn_tc`): WMMA tiles for the sparse‑attention score path (`256`‑dim heads, `4`‑head indexer).
- **6‑GPU micro‑batch pipeline**: each prefill chunk is split into micro‑batches; one worker thread per GPU runs its own block range on its own stream and hands the wide‑residual stream to the next GPU through a double‑buffered ring (P2P or pinned‑host bridge). Serialized layer execution is replaced by cross‑GPU overlap.
- **Fixes a latent concurrency bug** in the upstream MoE dispatch: expert bucketing scratch was stored in engine‑global host vectors that are only safe single‑threaded; the pipeline makes them `thread_local`.

All existing switches still work; every new kernel has an opt‑out (`NC_PF_NO_WMMA=1`, `NC_PF_NO_TC_ATTN=1`, `NC_NO_PIPELINE=1`).

---

## Repository layout

```
README.zh-CN.md                                                Chinese version of this README
patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch   unified diff vs. the fork (9 files, +3487 / -175)
tools/vision_encode.py                                         PyTorch Pixtral vision encoder (GGUF → SVE1)
tools/web/                                                     Strata Web UI static assets (index.html, app.js/css, sprite, fonts)
scripts/build-v100.sh                                          sm_70 build (CMake + Ninja + CUDA 12.4)
scripts/download-assets.sh                                     fetch model + mmproj projector (HF CLI)
docs/IMPLEMENTATION.md                                         what each change does, flags, formats, env vars
docs/BENCHMARKS.md                                             all measured numbers (MTP sweep, 25K/32K/64K, 512K capacity)
docs/NOTES.md                                                  caveats, troubleshooting, memory budgeting
docs/PR_DESCRIPTION.md                                         suggested commit message / upstream PR text
LICENSE                                                        MIT (inherited from Strata)
```

---

## Requirements

| Item | Value used here |
|---|---|
| Hardware | IBM Power System AC922, POWER9 `ppc64le`, 6× Tesla V100‑SXM2‑16GB (`sm_70`) |
| OS / CUDA | Linux (ppc64le), CUDA 12.4 (`nvcc` 12.4), NVIDIA driver 550.x |
| Toolchain | CMake ≥ 3.28, Ninja, GCC/G++ (C++17), OpenSSL (for HTTP server TLS helpers as upstream) |
| Engine | `RubenTorney/Strata`, branch `feat/nemochonk-nano-95b` (snapshot commit `53c5b5f6`), subdir `engine/src/nemochonk` |
| Model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` — native Mistral format (`params.json` + `tekken.json` + 4 `consolidated-*.safetensors`, 63.33 GB, BF16 trunk + MXFP4 routed experts; loaded as‑is, no conversion) |
| Vision projector | `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (~3.4 GB) from `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` |
| Vision encoder runtime | Python with PyTorch, NumPy, Pillow (CUDA build preferred; ppc64le distro/IBM builds or a CPU‑only wheel both work) |

The patch targets `engine/src/nemochonk` only; nothing outside that directory is touched. The base tree used to generate the patch is the public fork branch above (8‑file diff applies cleanly with `git apply`). If the branch has moved, use `git apply --3way` or rebase the patch.

---

## Quick start

### 1. Get the engine and apply the patch

```bash
git clone --branch feat/nemochonk-nano-95b https://github.com/RubenTorney/Strata.git strata
cd strata
git apply /path/to/patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch
```

### 2. Build for Volta (`sm_70`)

```bash
CUDA_HOME=/usr/local/cuda-12.4 ../scripts/build-v100.sh .
# or manually:
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc
cmake --build build-nemochonk -j 48
```

Binaries: `build-nemochonk/strata-nemochonk` and `build-nemochonk/nc_unit_test`.

### 3. Fetch assets

```bash
# Accept the model license on Hugging Face and log in first if required (hf auth login).
../scripts/download-assets.sh
# -> models/nemochonk-95b/   (4 safetensors shards + params.json + tekken.json)
# -> models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
```

### 4. Run

Full 512K context configuration — best measured throughput (`--kv int8` halves the DSA KV cache so `--chunk 8192` + `NC_PIPE_MB=1024` fits on all six 16 GB cards; with BF16 KV at 512K use `--chunk 2048` and `NC_PIPE_MB=512`):

```bash
NC_PIPE_MB=1024 ./build-nemochonk/strata-nemochonk \
  --model models/nemochonk-95b --gpus 6 --ctx 524288 \
  --mtp 1 --mtp-depth 2 --chunk 8192 --kv int8 \
  --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --vision-python /path/to/venv/bin/python \
  --vision-script tools/vision_encode.py
```

Long context with BF16 KV (`--kv bf16`): drop `--chunk` to `2048` (or `4096`) and keep `NC_PIPE_MB` at `512`; see `docs/NOTES.md` for the VRAM budget.

OpenAI‑compatible HTTP server (vision + streaming supported):

```bash
NC_PIPE_MB=1024 ./build-nemochonk/strata-nemochonk \
  --model models/nemochonk-95b --gpus 6 --ctx 524288 \
  --mtp 1 --mtp-depth 2 --chunk 8192 --kv int8 \
  --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --vision-python /path/to/venv/bin/python \
  --webui-dir tools/web --port 47832 --host 0.0.0.0
```

Open the Web UI at `http://<host>:47832/` (served by the engine itself; `--webui-dir` defaults to `$NC_WEBUI_DIR` or `tools/web` next to the working directory). The page's Monitor tab polls `/metrics`, `/mcp`; Settings/About use `/settings`; Chat uses the streaming API below with text files and images (`image_url` data URLs) as attachments.

```bash
curl http://127.0.0.1:47832/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemochonk",
  "messages": [{"role":"user","content":[
      {"type":"text","text":"Describe this image."},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,...."}}]}],
  "max_tokens": 256, "temperature": 0
}'
```

Single‑shot CLI with an image:

```bash
./build-nemochonk/strata-nemochonk --model models/nemochonk-95b --gpus 6 --ctx 40960 \
  --mtp 1 --mtp-depth 2 --chunk 8192 \
  --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --vision-python /path/to/venv/bin/python \
  --gen 256 --temp 0 --chat "[IMG] Describe this image." --image /path/to/photo.jpg
```

### 5. Benchmark / self-check

```bash
# unit tests (kernel parity + engine tests, includes the new TC attention/indexer parity test)
./build-nemochonk/nc_unit_test

# 32K prefill benchmark, MTP depth 2, pipeline
NC_PIPE_MB=1024 ./build-nemochonk/strata-nemochonk \
  --model models/nemochonk-95b --gpus 6 --ctx 40000 \
  --mtp 1 --mtp-depth 2 --chunk 8192 \
  --bench --pp 32768 --tg 16 --repeats 1
```

---

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `NC_PIPE_MB` | `512` | Micro‑batch size for the 6‑GPU pipeline (`128`–`4096`). `1024` is best with `--chunk 8192`. |
| `NC_NO_PIPELINE` | unset | `=1` forces the original serial per‑GPU layer loop. |
| `NC_PF_NO_WMMA` | unset | `=1` forces the FP32 SIMT grouped‑expert kernel. |
| `NC_PF_WMMA_ALL` | unset | `=1` forces the WMMA expert kernel even for small groups (tests). |
| `NC_PF_NO_TC_ATTN` | unset | `=1` falls back to SIMT DSA indexer / MQA attention. |

Pipeline is auto‑disabled for: single‑GPU runs, `--dump-taps`, active peer buffers, chunks smaller than `2 × NC_PIPE_MB`.

---

## Measured results (summary, see `docs/BENCHMARKS.md`)

Test bed: 6× V100‑SXM2‑16GB, `sm_70`, all experts pinned in VRAM (100 % VRAM hit, 0 promotions), MTP depth 2 unless stated, `--repeats 1`, single prompt streams from `--bench`.

**Prefill (pp) and decode (tg), tok/s**

| Configuration | pp (tok/s) | tg (tok/s) |
|---|---:|---:|
| 25K, baseline fork (SIMT experts, chunk 256) | 603 | 83 |
| 25K, `--chunk 2048`, WMMA experts v2 | 1,153 | 92 |
| 8K, `--chunk 2048`, WMMA experts v2 | 1,234 | — |
| 64K, `--chunk 2048`, WMMA experts v2 (pre‑TC‑attn) | 1,050 | 88 |
| 32K, serial `--chunk 8192` (TC attn + WMMA) | 1,247 | 93 |
| **32K, pipeline `--chunk 8192`, `NC_PIPE_MB=1024`** | **3,475** | 85–93 |
| 7.3K, 512K full config (`--chunk 8192 --kv int8`, `NC_PIPE_MB=1024`) | **3,351** | 67 (temp 0.7) |
| 18K, same 512K full config | 2,882 | 90 (greedy) |

MTP depth sweep (pp 2048 / tg 256, chunk 256): baseline 64.45 → d1 85.44 → **d2 89.15** → d3 87.42 → d4 76.39 → d5 74.38 tok/s. Depth 2 is the recommended setting.

---

## Verification

- `nc_unit_test`: all tests pass, including `test_tc_mqa_and_indexer_parity`:
  - TC MQA attention (sparse top‑100, T=16): `cos = 0.9999986`, `max_abs = 0.00025` vs FP32 CPU reference.
  - TC DSA indexer scores + top‑k (T=32): `max_score_diff = 0.0`, `bad = 0`.
- Pipeline vs serial: 1,502‑token prompt, `--chunk 2048 --gen 32 --temp 0`, greedy output **byte‑identical** between `NC_NO_PIPELINE=1` and `NC_PIPE_MB=512`.
- WMMA experts vs CPU reference (grouped, 5 tokens): `cos = 1.0000000`, `max_abs = 0.00293`; `NC_PF_WMMA_ALL=1` unit tests pass.
- Stability: the crash modes seen while developing the pipeline (host heap corruption, GPU illegal access) were traced to the shared MoE bucket vectors and eliminated; `chunk 8192` tests at 32K and repeated 32K runs complete cleanly with `RC=0`.
- INT8 KV at the 512K configuration: service loads with 14,848/14,848 expert slots in VRAM (100%), `/health` OK; 18,060-token needle-in-haystack recalls the secret code verbatim (`PLUM-7429-BLUE`); tool calling, SSE streaming, sampling MTP (`temp 0.7`) and greedy all pass.

---

## Known limitations

- **Single sequence, single slot.** The engine and its HTTP server process one request at a time (no continuous batching); 4×512K concurrent sessions are not supported despite fitting single‑sequence weights. See `docs/NOTES.md`.
- **Volta has no native FP8/BF16 Tensor Cores**: all Tensor Core work goes through FP16 WMMA. KV cache defaults to BF16; `--kv int8` (per-token symmetric int8 + fp32 scale, ~0.5% memory overhead) halves it and is what makes `chunk 8192` fit at 512K context. It also halves indexer/attention KV read traffic; the main prefill gain comes from the larger chunk size it unlocks.
- **MTP at `--temp > 0` is an exact speculative-sampling step, but its payoff scales with draft acceptance**: at ~45–55 % acceptance it gives a modest gain (~10–15 % over plain sampling); the greedy path (higher acceptance, GPU argmax) remains ~20–25 % faster at the same context. The engine always uses MTP when `--mtp 1` is on.
- `--chunk 8192` adds ~2.2 GiB/GPU of `Tmax`‑scaled scratch over `chunk 2048`: at 512K context use `--kv int8` (tightest GPUs keep ~0.7–1.1 GiB free); with `--kv bf16` stay at `chunk 2048` + `NC_PIPE_MB=512`.
- ppc64le PyTorch wheels are scarce; the vision encoder only needs a working `torch` + `numpy` + `pillow` Python (CPU is acceptable, slower).

---

## Contributors

- **deepseek v4.1 flash 1214** — owned the full porting effort: engine bring-up and `sm_70` build on AC922, Pixtral vision bridge and encoder script, MTP × vision decoupling, WMMA Tensor Core expert prefill, TC DSA indexer / MQA attention, the 6‑GPU micro-batch pipeline, benchmarks and documentation.

---

## Credits & license

- Engine: **Strata** © 2026 Niko1221 and the Strata contributors, MIT License (see `LICENSE`); `nemochonk` backend from the community fork `RubenTorney/Strata@feat/nemochonk-nano-95b`.
- Model: **Mistral 5 NemoChonk Nano 95B A7B Preview** by Mistral AI — weights are distributed under Mistral's own license terms and are **not** included here.
- Vision projector GGUF: `ggml-org` conversion of the same model.
- The patch is provided as‑is under MIT; no warranty.

*Not affiliated with or endorsed by Mistral AI.*
