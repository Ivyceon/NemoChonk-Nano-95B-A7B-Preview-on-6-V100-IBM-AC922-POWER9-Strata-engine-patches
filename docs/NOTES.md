# Operational notes, caveats, troubleshooting

## Choosing `--chunk` and `NC_PIPE_MB`

`--chunk` controls `Tmax`, the size of per‑GPU activation/scratch buffers. Larger chunks
amortize dispatch overhead and give the pipeline more micro‑batches per chunk, but cost VRAM
on every GPU:

| `--chunk` | per‑GPU `kv+scratch` @ `--ctx 40000` | notes |
|---:|---:|---|
| 2048 | 0.75 GiB | baseline; BF16 KV safe for 512K context (smallest free ~2.5 GiB @512K in service) |
| 4096 | 1.49 GiB | +0.75 GiB vs 2048 |
| 8192 | 2.98 GiB | +2.2 GiB vs 2048; with `--kv int8`, fits 512K context (tightest GPU ~683 MiB free) |

Recommended profiles:

| Context / KV | `--chunk` | `NC_PIPE_MB` | measured |
|---|---:|---:|---|
| ≤ 512K, `--kv int8` | **8192** | **1024** | 3,351 tok/s @7.3K prompt, 2,882 tok/s @18K, 512K ctx |
| ≤ 40K (BF16) | **8192** | **1024** | 3,475 tok/s @32K bench |
| 64K–128K (BF16) | 2048 / 4096 | 512 / 1024 | 64K: 1,050 tok/s (chunk 2048, pre‑TC/pipeline) |
| 512K, `--kv bf16` | 2048 | 512 | VRAM-safe fallback (no int8 KV) |

The pipeline only engages when `chunk >= 2 * NC_PIPE_MB`; otherwise (and for single GPU,
`--dump-taps`, active peer) the serial path is used automatically.

## INT8 KV cache (`--kv int8`)

- `--kv int8` stores DSA K/V/indexer-K caches as per-token symmetric int8 with an fp32 scale per token (~0.5% overhead); `--kv bf16` is the default and falls back to the original kernels.
- At 512K a DSA layer is 640 MiB BF16 → ~326 MiB INT8; GPU1 (2 DSA blocks) saves ~0.63 GiB, which is what brings it back above the 384 MiB expert-placement reserve when running `--chunk 8192` (`kv+scratch` 3.04 GiB/GPU). Loads with 14,848/14,848 experts in VRAM; GPU1/2/4 end with ~683/939/939 MiB free.
- Measured on the 512K config: 7.3K prompt 3,351 tok/s prefill; 18K needle-in-haystack 2,882 tok/s with exact code recall; greedy decode ~90 tok/s (MTP 75%); temp 0.7 ~67 tok/s (acceptance ~49–59%); tool call + SSE OK. See `docs/BENCHMARKS.md` §5.5.
- Dequantization happens in registers/shared-memory tile loads for indexer and MQA attention; BF16 and INT8 paths share the same template code (`k_dsa_indexer_scores_vec<Q8>`, `k_dsa_indexer_scores_tc<Q8>`, `k_mqa_attn_mqa16<Q8>`, `k_mqa_attn_split<Q8>`, `k_mqa_attn_tc<Q8>`).

## MTP

- Works at every temperature: `--temp 0` uses the GPU‑argmax greedy verifier; `--temp > 0` uses exact speculative sampling (`step_mtp_sample`: draft q sampled from the tempered MTP logits, accept with `min(1, p(x)/q(x))`, reject → sample from normalized `max(0, p − q)`), matching `sample_logits`' temperature/min‑p/top‑k/top‑p transform. Acceptance at `temp 0.7` is ~45–55 %, giving a modest gain over plain sampling (~62 vs ~55 tok/s at a 7.3K prompt); greedy gets ~77 tok/s at the same prompt.
- `--mtp-depth 2` is the best setting on this model (depth 1 has higher acceptance but fewer
  tokens per step; depth ≥ 3 acceptance collapses and throughput drops).
- MTP costs ~5–6 % prefill (one extra head per chunk), and now also works with vision input.

## Pipeline behaviour

- One `std::thread` per GPU runs its block range on the GPU's own stream; two ring slots
  carry the wide‑residual stream (R=3 × H=3072 fp32; 37.7 MB per 1024‑token slot).
- Without NVLink P2P (`P2P=0` on this machine), the handoff uses pinned host bridges
  (D2H → H2D, both on the GPU's `copy_stream`); with P2P it uses `cudaMemcpyPeerAsync`.
- Sequence counters are monotonic per `pipe_epoch` (one per chunk), so repeated `reset_state()`
  / repeated benchmark prompts are safe.
- `Impl::gpu_buckets`, `peer_buckets`, `cpu_buckets` were made `thread_local` inside
  `sync_and_dispatch_moe`; if you add code that touches engine‑global mutable host state
  from block execution, remember it now runs on 6 threads during prefill.

## Determinism / numerical comparison

- GPU reductions are not bitwise deterministic across runs; two runs of the *same* build
  differ in the last logits bits (`cos ≈ 0.9999999+`, `max_abs` ~1e-3). That is why parity
  was checked by: (a) unit tests against FP32 CPU references with cosine/max‑abs bounds,
  (b) greedy text equality between serial and pipeline paths.
- Tensor Core paths use FP16 inputs / FP32 accumulation for WMMA; dense projections already
  went through FP16 Tensor Cores in the original engine.

## Vision

- Resolution follows the Pixtral preprocessor: longest edge capped at **1540 px** (not 1024),
  other side and both dimensions aligned down/up to a multiple of 28, bicubic resize, CLIP
  mean/std. Examples: 1024×1024 → 1036×1036 → 74×74 patch grid → 37×37 merged rows
  (1405 vision rows incl. 36 `[IMG_BREAK]` rows); 1540×1024 → 1540×1036 → 110×74 grid →
  2071 rows.
- Encoder VRAM (mmproj loaded BF16, attention in fp32 row chunks):

  | input | preprocessed | vision rows | encode time | peak VRAM |
  |---|---|---:|---:|---:|
  | 1024×1024 | 1036×1036 | 1405 | ~3 s | 3.72 GiB |
  | 1540×1024 | 1540×1036 | 2071 | ~5 s | 4.01 GiB |

  The engine's GPU0 (least loaded GPU) has ~5.6 GiB free with `--chunk 8192 --ctx 40960`,
  so both sizes fit beside the resident model (verified end‑to‑end: a 1024×1024 image gave a
  1428‑token prefill at 1,031 tok/s and 86.6 tok/s decode). The earlier bf16 math attention
  needed 7.46 / 12.48 GiB and OOM‑ed with the engine loaded; `sdpa_lowmem()` now chunks
  attention over 256 query rows in fp32 (same accuracy, see `IMPLEMENTATION.md`).
- Token constants: `[IMG]` = 10, `[IMG_BREAK]` = 12, `[IMG_END]` = 13.
  `[IMG]` in prompt text is expanded to: `px × py` merged patch rows + `py − 1`
  break rows (all embedding rows) + one text `[IMG_END]` token.
- `vision_encode.py` writes the `SVE1` blob; format:
  `magic "SVE1" | n_tokens | px | py | n_embd` (5 × uint32 LE) followed by
  `n_tokens × n_embd` float32 rows.
- The encoder is launched as a subprocess per image with `--mmproj --image --out --device
  [--max-edge]`. Requirements: Python 3 + PyTorch + NumPy + Pillow. On ppc64le use any
  working PyTorch build (distro/IBM or CPU wheel); BF16 on GPU is the tested default, CPU
  FP32 also works.
- Temporary files: `/tmp/nc_img_<pid>_<n>.sve`, `/tmp/nc_ref_<pid>_<n>.img` (removed after
  each request). `http(s)` image references are fetched with `curl`.
- Prefix cache: text tag = `token_id + 1`; vision row tag = FNV‑1a 64 of the BF16 row with
  bit 63 set. Prefix reuse works across turns with the same image; a different image
  changes the row hashes and starts a fresh prefix.
- If you see `image given but the prompt has no [IMG] marker`: your prompt lacked the
  literal `[IMG]` token after tokenization, or the number of `--image` paths did not match
  the number of `[IMG]` markers.

## HTTP server

- Single slot: chat completions are serialized by an engine mutex (`/props` reports `total_slots: 1`);
  other HTTP routes (static UI, `/metrics`, `/health`, `/settings`) are handled on per-connection
  worker threads and stay responsive during generation. Do not expect concurrent decode.
- Multimodal content parts: `text`, `input_text`, `image_url` (string or `{url}`),
  `input_image`, `image`; data URLs (`data:image/...;base64,...`), `http(s)` URLs and local
  paths are all accepted as image references.
- Image temp handling writes decoded base64 to `/tmp`; ensure `/tmp` has space and is
  writable by the server user.
- Output cap: when a request omits `max_tokens`/`max_completion_tokens` the server generates up to the
  remaining context (`max_ctx - prompt_tokens`) instead of a fixed 2K cap; an explicit positive
  `max_tokens` still limits the answer, and the server clamps it to the remaining context.
- Output cap: when a request omits `max_tokens`/`max_completion_tokens` the server generates up to the
  remaining context (`max_ctx - prompt_tokens`) instead of a fixed 2K cap; an explicit positive
  `max_tokens` still limits the answer, and the server clamps it to the remaining context.
- Web UI: `GET /` serves the ported Strata page from `--webui-dir` / `$NC_WEBUI_DIR` / `tools/web`.
  `/metrics` reflects live engine state (`idle` / `reading` with chunked prefill progress /
  `generating` with token count and tok/s), real GPU stats via NVML `dlopen` (fallback `nvidia-smi`),
  CPU/RAM/disk from `/proc`, engine facts for About, and the last 64 requests. The page hides the
  Images tab (`image_generation:false`) and the Anthropic base-URL row. `POST /settings
  {"defaults": {...}|null}` stores shared sampling defaults that apply to requests omitting those
  fields (in-memory only).

## Build tips

- Volta is `sm_70`; build with `-DCMAKE_CUDA_ARCHITECTURES=70` and CUDA Toolkit 12.x.
- Some container images do not put `nvcc` on `PATH`; `build-v100.sh` prepends
  `$CUDA_HOME/bin`. `CMAKE_CUDA_COMPILER` must point to that `nvcc`.
- Build time is short (~25 s with Ninja on a many‑core POWER9 for incremental; full clean
  build ~1–2 min). After building, run `nc_unit_test` before any benchmark.
- The patch's new file `nc_vision_bridge.hpp` is header‑only; no CMake change is needed.

## Stability observation (hardware level)

During early bring‑up, the node experienced two unrecoverable hard resets after long
6‑GPU runs. Kernel logs showed repeated `NVRM: ... DMA address not in addressable range of
device ...` messages on several GPUs, with no OOM or panic lines. After reboots, full test
sessions (load + MTP + benchmark, ~16 min at full load on all 6 GPUs) completed with zero
such messages, and the crash modes encountered later were traced to the host‑side MoE
bucket race fixed in the patch. If you see these NVRM messages on a similar AC922/V100
setup, treat them as a platform/firmware/driver event (check power/cooling and keep kernel
logs); they are not produced by the engine's own error handling.

## Process hygiene

- A single engine instance occupies all 6 GPUs and ≥ 80 GB of VRAM; never start a second
  instance while one is running.
- When launching long benchmarks in the background, check `pgrep` before re‑running a
  seemingly failed job — a killed SSH/exec session does not always mean the remote process
  died.
- `pkill -f 'pattern'` can match the invoking shell's own command line when the pattern is
  part of it; use exact PIDs or bracket tricks (`[s]trata-nemochonk`).
