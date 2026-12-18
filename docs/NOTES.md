# Operational notes, caveats, troubleshooting

## Choosing `--chunk` and `NC_PIPE_MB`

`--chunk` controls `Tmax`, the size of per‑GPU activation/scratch buffers. Larger chunks
amortize dispatch overhead and give the pipeline more micro‑batches per chunk, but cost VRAM
on every GPU:

| `--chunk` | per‑GPU `kv+scratch` @ `--ctx 40000` | notes |
|---:|---:|---|
| 2048 | 0.75 GiB | baseline; safe for 512K context (smallest free ~2.8 GiB @512K) |
| 4096 | 1.49 GiB | +0.75 GiB vs 2048 |
| 8192 | 2.98 GiB | +2.2 GiB vs 2048; tightest GPU ~13.75 GiB @ctx 40000 (16 GiB card) |

Recommended profiles:

| Context | `--chunk` | `NC_PIPE_MB` | 32K prefill measured |
|---|---:|---:|---:|
| ≤ 40K | **8192** | **1024** | 3,475 tok/s |
| 64K–128K | 2048 / 4096 | 512 / 1024 | 64K: 1,050 tok/s (chunk 2048, pre‑TC/pipeline) |
| 512K | 2048 | 512 | not re‑benchmarked after pipeline |

The pipeline only engages when `chunk >= 2 * NC_PIPE_MB`; otherwise (and for single GPU,
`--dump-taps`, active peer) the serial path is used automatically.

## MTP

- Greedy only (`--temp 0`). With `--temp > 0` MTP is not used (same as upstream).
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

- Single slot: requests are handled sequentially inside the accept loop
  (`/props` reports `total_slots: 1`). Do not expect concurrent decode.
- Multimodal content parts: `text`, `input_text`, `image_url` (string or `{url}`),
  `input_image`, `image`; data URLs (`data:image/...;base64,...`), `http(s)` URLs and local
  paths are all accepted as image references.
- Image temp handling writes decoded base64 to `/tmp`; ensure `/tmp` has space and is
  writable by the server user.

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
