# Implementation notes

Everything in `patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch` touches only
`engine/src/nemochonk/` (9 files, +3487 / −175 lines):

| File | Diff |
|---|---|
| `nc_engine.cu` | +810 / −44 — vision embedding API, MTP emb paths, tagged prefix cache, WMMA v2 grouping, TC attention dispatch helpers, micro-batch pipeline, `thread_local` MoE buckets, INT8 KV allocation/dispatch (`DsaCache`, `alloc_dsa_cache`, `run_dsa_mixer`) |
| `nc_engine.hpp` | +33 / −1 — new public methods + tagged forward signature, `kv_int8` option |
| `nc_kernels.cu` | +836 / −40 — WMMA MXFP4 expert grouped GEMMs, TC DSA indexer, TC MQA attention, INT8 KV append/quantize kernels and Q8 templates of the indexer/attention kernels |
| `nc_kernels.cuh` | +26 *— `nc_kv_cache_append_q8`, `nc_idx_k_cache_append_q8`, `nc_dsa_indexer_topk_q8`, `nc_mqa_attention_q8` declarations* |
| `nc_http_server.hpp` | +1230 / −79 — OpenAI multimodal `content` arrays, tagged prefix reuse, image temp handling; Mistral v15 tool/function calling (request `tools` → `[AVAILABLE_TOOLS]`, `tool_calls` history, `[TOOL_RESULTS]`, `[TOOL_CALLS]name[ARGS]{json}` stream parser → OpenAI `tool_calls`); static Web UI routes (`/`, `/web/*`, `/fonts/*`), `/metrics`, `/settings`, `/mcp`, extended `/health` |
| `nc_main.cpp` | +73 / −9 — `--image/--mmproj/--vision-python/--vision-script/--vision-device/--max-edge`, `--webui-dir`, `--kv int8\|bf16`, vision prefill wiring |
| `nc_tekken.hpp` | +59 / −2 — special-token longest match in `encode_plain`; tool token ids; `ChatMessage` tool fields; `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]…[ARGS]` / `[TOOL_RESULTS]` chat template |
| `nc_unit_test.cpp` | +142 — `test_tc_mqa_and_indexer_parity` (and earlier engine tests retained) |
| `nc_vision_bridge.hpp` | **new** (+278) — shared vision bridge (Pixtral prefill assembly, SVE1 reader, image-ref resolution) |

The sections below explain each change and how it can be disabled.

---

## 1. Vision tower bridge (Pixtral)

The Mistral 5 checkpoints ship a 30‑layer Pixtral vision tower
(hidden 2048, FFN 6144, 16 heads, 2D RoPE, image size 1540, patch 14, spatial merge 2,
patch_merger 8192→2048, adapter 2048→3072→3072 GELU). On this fork the text model runs in
`strata-nemochonk` but the vision tower is not part of the engine.

**Design**

- `tools/vision_encode.py` implements the Pixtral tower in PyTorch, reading the weights
  directly from the ggml‑org `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (BF16/F32/F16
  tensors only, no llama.cpp dependency). Pre‑processing follows llama.cpp's
  `mtmd_image_preprocessor_longest_edge` (longest edge 1540, side multiple of 28, bicubic,
  CLIP mean/std). Attention uses `sdpa_lowmem`: for CUDA inputs larger than 1024 tokens it
  computes scaled dot‑product attention in chunks of 256 query rows in fp32 (plain bf16 math
  SDPA materializes the full n×n matrix, ~4.3 GiB at a 74×74 grid on Volta, and the
  memory‑efficient kernel does not accept bf16; measured quality is equivalent — both old and
  chunked paths sit at cos ≈ 0.9983 vs an fp32 tower reference). Output is a small binary
  blob (`SVE1`): `magic "SVE1" | n_tokens | px | py | n_embd | n_tokens × n_embd float32`
  rows. Peak VRAM: 3.72 GiB for 1024×1024, 4.01 GiB for 1540×1024 (down from 7.46 / 12.48).
- `engine/src/nemochonk/nc_vision_bridge.hpp` (header‑only):
  - `VisionCfg { mmproj, python, script, device, max_edge }`
  - `resolve_image_ref`: `data:image/...;base64,...` → decoded temp file, `http(s)://` →
    downloaded temp file (`curl`), otherwise treated as a local path.
  - `encode_image`: runs `python vision_encode.py --mmproj ... --image ... --out ...`,
    loads the `SVE1` rows, checks `n_embd == model dim`.
  - `build_prefill`: walks the prompt token IDs, replaces every `[IMG]` (token **10**) with
    N vision rows (rounded to BF16) followed by a text `[IMG_END]` (token **13**), matching
    llama.cpp's mtmd chunk layout; text runs are embedded via
    `NcEngine::embed_tokens_bf16()`. Output: BF16 embedding matrix + per‑position tags.
- Engine API additions (`nc_engine.hpp`):
  - `embed_tokens_bf16(ids, T, out, err)` — read the token embedding table (BF16 rows).
  - `forward_embeddings_bf16_tagged(emb, T, tags, need_logits, out_logits, out_greedy, err)`
    — prefill from arbitrary BF16 rows with optional per‑position tags.
  - `reuse_prefix_tags(tags, T, err)` — prefix cache lookup by tag vector.
  - `active_tags_` in the engine; `PrefixCheckpoint` now keeps `tags`.
- CLI flags (`nc_main.cpp`): `--image PATH` (repeatable, one per `[IMG]` marker in order),
  `--mmproj PATH`, `--vision-python PATH` (default `python3`), `--vision-script PATH`
  (default `tools/vision_encode.py`), `--vision-device DEV` (default `cuda`),
  `--max-edge N` (debug cap of the longest edge).
- Tokenizer fix (`nc_tekken.hpp`): `TekkenTokenizer::encode_plain()` now scans `special_to_id`
  with longest-match at each byte offset, so `[IMG]` / `[IMG_END]` in prompt text map to
  control tokens 10 / 13 instead of being split into ordinary sub‑words.
- OpenAI HTTP (`nc_http_server.hpp`): message `content` may be an array of parts;
  `text` / `input_text` parts are concatenated, `image_url` / `input_image` / `image` parts
  become a literal `[IMG]` marker plus an entry in the request's `image_refs`. Requests with
  images run `build_prefill` → `forward_embeddings_bf16_tagged`; plain text keeps the
  original token path.

---

## 2. MTP with vision (no longer mutually exclusive)

The upstream fork disabled MTP when an image was present because the MTP head could only be
fed token IDs. Here the MTP head can consume embedding rows directly:

- `Impl::run_mtp_batch_emb` / `run_mtp_batch_after_emb` / `run_mtp_step_emb`
  (and `stage_token_embeddings` reuse) feed the same BF16 rows the trunk consumed, shifted
  by one position, so MTP KV stays aligned with a mixed text + vision prefill.
- `forward_input_impl` takes `emb_tags`; when `emb_bf16` is used, the MTP block calls the
  `*_emb` variants instead of the token‑id variants.
- MTP works at any temperature: greedy (`temp == 0`) uses `step_mtp_greedy` (GPU argmax, no host softmax); `temp > 0` uses `step_mtp_sample` (exact speculative sampling — see section 10 below).

---

## 3. Tagged prefix cache for multimodal sessions

Text‑only prefix reuse keys on token IDs. With vision rows there is no token ID, so:

- Per‑position tag (`uint64_t`):
  - text token → `(uint64_t)(uint32_t)token_id + 1` (bit 63 clear);
  - vision row → FNV‑1a 64‑bit hash of the BF16 row, **bit 63 set** (`tag_vision_row`).
- `reuse_prefix_tags` compares tags against the stored `PrefixCheckpoint::tags`; a hit
  restores the GDP conv/ssm snapshots and `saved_last_h` (same mechanism as the text path).
- Checkpoints are saved at request/turn boundaries (and after any prefill ≥ 16 tokens);
  follow‑up turns with the same image reuse the cached prefix (~86 ms vs ~646 ms for a
  300‑token prefix in testing).

---

## 4. Tensor Core routed‑expert prefill (WMMA, sm_70)

Baseline: `k_mxfp4_w1_act_grouped` / `k_mxfp4_w2_accum_grouped` decode MXFP4 weights to
FP32 in registers and accumulate with `fmaf` (FP32 SIMT). On Volta (no BF16 TC, FP16 TC
available) this leaves ~68 % of active parameters far below Tensor Core throughput.

Added in `nc_kernels.cu`:

- `k_mxfp4_w1_act_grouped_wmma` and `k_mxfp4_w2_accum_grouped_wmma`:
  - WMMA `16×16×16`, FP16 inputs, FP32 accumulators (one warp computes a 16‑row tile).
  - Block = 128 output rows (`BN = 128`), 256 threads (8 warps); per K‑step a 32‑weight
    MXFP4 block is decoded (`d_e2m1_2x_reg` + E8M0 scale) into shared FP16 `sW[128][32]`;
    the activations (`≤ 16` tokens) go to `sX[16][32]`; rows beyond `cnt` are zero‑padded.
  - `w2` accumulates into `latent_accum` with per‑task weights via `atomicAdd`.
  - `#if __CUDA_ARCH__ < 700` traps (WMMA requires sm_70+).
- Dispatch in `nc_mxfp4_experts_gpu_grouped()`:
  - `sm >= 70 && n_groups >= 64` → WMMA path; smaller batches (decode `T = 1`, MTP verify
    `T ≤ 6`) stay on the SIMT kernel (avoids padding waste and keeps decode latency).
  - `NC_PF_NO_WMMA=1` → force SIMT. `NC_PF_WMMA_ALL=1` → use WMMA for any group count
    (unit tests / benchmarking).
- Group size in `nc_engine.cu`:
  `max_gpu_g = (expert_latent_dim > 1024) ? 4 : ((!m.is_kquant && T >= 1024) ? 16 : 8)`
  — 16 tokens per group fills one WMMA row tile during prefill; original SIMT grouped
  kernels' per‑task arrays were widened from 8 to 16 tokens (`acc[16]`, `s_toks[16]`).

Result: 1.7–2.1× prefill speedup at 8K–25K (e.g. 25K chunk 2048: 681 → 1,153 tok/s).

---

## 5. Tensor Core DSA indexer + MQA attention

Added in `nc_kernels.cu`:

- `k_dsa_indexer_scores_tc` — DeepSeek sparse‑attention lightning indexer scores with WMMA
  `16×16×16`: query tile of 16 rows (4 indexer heads × 4 queries), keys tiled 64 at a time
  (`NC_IDX_KT = 64`), `idx_k` reused from shared memory, FP32 scores written to
  `score_scratch`, then the existing top‑k logic runs unchanged. Used when
  `T >= 8 && idx_heads == 4 && idx_dim == 128` on `sm >= 70`.
- `k_mqa_attn_tc` — MQA attention (QKᵀ and P·V) with WMMA `16×16×16`: Q tile is 16 rows
  (one head × 16 tokens) × 256 dims in 4×64 chunks, 64‑key tiles, `ATTN_SCALE = 1/16`
  (= 1/√256) applied before softmax; warp‑level two 16‑column accumulators write
  `sOut`. Causal and sparse‑index (`top-k`) masks are preserved. Used when
  `head_dim == 256 && n_heads % 16 == 0` on `sm >= 70`.
- `NC_PF_NO_TC_ATTN=1` disables both and falls back to the SIMT kernels.
- Parity is checked by `test_tc_mqa_and_indexer_parity()` in `nc_unit_test.cpp`
  (TC MQA `cos = 0.9999986`, indexer top‑k exact).

---

## 6. Cross‑GPU micro‑batch pipeline (6 GPUs)

**Problem**: the 40 transformer blocks are split evenly over 6 GPUs (blocks 0..6, 7..13, …,
35..39). Upstream runs GPU 0's blocks, copies the wide‑residual stream to GPU 1, runs GPU 1's
blocks, …; with `P2P=0` each hop is a blocking pinned‑host copy. The sum of kernel times
equals wall time ≈ 100 % GPU time on one GPU while the other five wait.

**Design** (`nc_engine.cu`):

- Each prefill **chunk** is split into `M = ceil(chunk / NC_PIPE_MB)` micro‑batches of at
  most `NC_PIPE_MB` tokens (default 512, env range 128–4096).
- `pipe_init(H, R, max_chunk, err)` lazily allocates per GPU:
  - two ring buffers `d_pipe_ring[0..1]` of `MB × R × H` floats (R = number of
    wide‑residual streams, 3 for this model; one 1024‑token slot ≈ 37.7 MB);
  - for `gi > 0`, two pinned host bridge buffers `pipe_bridge[gi*2 + slot]` (used when
    P2P is unavailable, as on this 6×V100 box with `P2P=0`);
  - CUDA events per GPU per slot: `pipe_ev_done` (stage finished on `g.stream`),
    `pipe_ev_bridge` (producer's D2H/cross‑GPU copy finished), `pipe_ev_in`
    (consumer's H2D finished);
  - per GPU per slot atomic sequence counters `pipe_seq_done` / `pipe_seq_bridge`.
- `pipe_try()` decides whether the chunk uses the pipeline: needs ≥ 2 GPUs, `peer` inactive,
  no `--dump-taps`, `chunk >= 2 * pipe_mb`, and `NC_NO_PIPELINE != 1`.
- `pipe_run_chunk()` spawns one worker thread per GPU. Worker `gi` loops over micro‑batches
  `m = 0..M−1` using slot `slot = m & 1`:
  - **GPU 0**: waits for its own handoff copy of `m−2` to finish
    (`cudaStreamWaitEvent(g.stream, pipe_ev_bridge[1*2+slot])`), copies embeddings
    `h_emb_stage + m_off*H` into `g.d_emb_in`, expands them to the ring via
    `nc_embed_to_wide_streams(..., mb_cur, H, R, ...)`.
  - **GPU gi > 0**: spins on `pipe_seq_bridge[gi*2+slot] >= tok(epoch, m)`, synchronizes
    `pipe_ev_bridge[idx]`, then (P2P path) lets the producer copy directly into its ring,
    or (host bridge, this machine) waits its own `pipe_ev_done[idx]` from `m−2` on
    `g.copy_stream`, H2D‑copies `bytes` from `pipe_bridge[idx]` into its ring, records
    `pipe_ev_in[idx]`, and makes `g.stream` wait for that event.
  - Sets `g.d_streams = ring`, runs the same per‑block sequence as the serial loop
    (shortcut read/rmsnorm, router, GDP or DSA mixer with `pos_start = pos_base + m_off`,
    wide write, dense/MoE FFN, wide write). Micro‑batch token count is passed as `T`
    everywhere, so every op is identical to the serial path for `T = mb_cur`.
  - **Last GPU**: after its blocks, runs the final rmsnorm and D2D‑copies
    `d_mixer_out` into `d_final_h + m_off*H` for the micro‑batch.
  - Records `pipe_ev_done[gi*2+slot]` on `g.stream`, publishes `pipe_seq_done`.
  - **Handoff (gi < S−1)**: if `m >= 2`, waits for the consumer's `pipe_seq_done` of
    `m−2` and its done event (bridge buffer reuse); then `g.copy_stream` waits the producer's
    own done event and performs either `cudaMemcpyPeerAsync` into the next GPU's ring
    (P2P) or `cudaMemcpyAsync(D2H)` into `pipe_bridge[nidx]`; records `pipe_ev_bridge[nidx]`
    and publishes `pipe_seq_bridge[nidx]`.
  - `pipe_epoch` (per chunk) keeps sequence tokens monotonic across chunks; `pipe_free()`
    releases rings/events/bridges at unload.
- Serial path remains byte‑identical in results; the pipeline changes only scheduling.
- **Concurrency fix**: `Impl::gpu_buckets / peer_buckets / cpu_buckets` are host scratch
  arrays used by the grouped MoE dispatch (`sync_and_dispatch_moe`) — they were engine‑level
  members, fine when only one thread drives all GPUs. Six pipeline threads clearing and
  pushing into the same vectors corrupted the host heap and produced garbage task tables
  (symptoms: `double free or corruption`, `free(): unaligned chunk detected in tcache`,
  SIGSEGV, or GPU `illegal memory access`). They are now `thread_local` inside the grouped
  branch; the engine remains single‑threaded outside the pipeline.

Measured at 32K prefill (chunk 8192, `NC_PIPE_MB=1024`): 1,247 → **3,475 tok/s**.

---

## 7. Tests

`nc_unit_test` covers the existing engine tests plus the new
`test_tc_mqa_and_indexer_parity()` (wired into `main()`):

```
[PASS/CHECK] TC MQA attn (sparse100, T=16): cos=0.9999986 max_abs=0.00025
[PASS/CHECK] TC DSA indexer scores+topk (T=32): max_score_diff=0.000000 bad=0
ALL UNIT TESTS: PASS
```

`NC_PF_WMMA_ALL=1 ./build-nemochonk/nc_unit_test` additionally exercises the WMMA expert
path on small groups (also passes).

---

## 8. Environment variables / switches (all optional)

| Variable | Default | Meaning |
|---|---|---|
| `NC_PIPE_MB` | `512` | Micro‑batch size (128–4096) for the GPU pipeline. `1024` pairs best with `--chunk 8192`. |
| `NC_NO_PIPELINE` | unset | `=1` forces the serial per‑GPU loop. |
| `NC_PF_NO_WMMA` | unset | `=1` forces FP32 SIMT grouped experts. |
| `NC_PF_WMMA_ALL` | unset | `=1` uses WMMA experts for any group count. |
| `NC_PF_NO_TC_ATTN` | unset | `=1` forces SIMT DSA indexer / MQA attention. |

---

## 9. Known caveats baked into the code

- `nc_vision_bridge.hpp` writes temporary files under `/tmp` (`nc_img_*.sve`,
  `nc_ref_*.img`) — POSIX only, like the rest of the `nemochonk` server.
- The vision encoder is invoked as a subprocess on every image reference (no cache of
  embeddings across requests beyond the prefix checkpoint mechanism).
- `thread_local` MoE buckets are resized lazily to the expert count (512) per thread.
- `pipe_*` state is lazily initialized on the first eligible chunk; if initialization fails
  (`pipe_init` returns false) the chunk silently falls back to the serial path.


## Built-in Web UI (`tools/web`)

The upstream fork's Python server ships a small static SPA in `serve/web/` (Chat, Monitor, About). The C++ `--port` server now serves the same assets:

- Static routes: `GET /` and `/index.html` → `index.html`; `GET /web/<name>` (`.css`, `.js`, `.svg`, `.html`, `.woff2` only, no path separators); `GET /fonts/<name>.woff2`. Root directory comes from `--webui-dir DIR`, otherwise `$NC_WEBUI_DIR`, otherwise the first of `tools/web`, `web`, `serve/web` that contains `index.html`.
- JSON endpoints expected by `app.js`: `GET /metrics` (JSON with `live`, `engine` (`model`, `max_context`, `images`, `spec`, `mtp_max`), `history` spark arrays, recent `requests` ring of 64 with `prompt_tokens`, `reused`, `output_tokens`, `prompt_ms`, `decode_tok_s`, `hit_rate`, `finish`, `duration_s`, and `totals`); `GET/POST /settings` (optional shared sampling defaults applied to requests that omit the field); `GET /mcp` (returns empty server list); `GET /health` extended with `max_context`, `images`, `image_generation`, `api_key`, `loaded`, `service`, `webui`.
- Concurrency: the accept loop spawns one worker thread per connection; chat completions are serialized on an engine mutex (`engine_mu`), while static files, `/health`, `/metrics`, `/settings` and `/mcp` answer immediately during a generation. Shared UI state is guarded by `ui_mu`. `/metrics` also serves real hardware data: GPUs via NVML loaded with `dlopen("libnvidia-ml.so.1")` (fallback `nvidia-smi`), CPU/RAM/disk from `/proc`; a background thread refreshes every ~0.9 s so requests never block on sampling.
- Live progress: text prefill is sliced at `opts.max_chunk` so `live.prompt_read`/`prompt_total` advance chunk by chunk; decode updates `live.generated` and `live.tok_s` per token; `live.state` goes `idle -> reading -> generating -> idle` (RAII reset on all exits). The JSON also includes `hardware`, `hardware_static` (GPU/CPU names, threads), and `engine` (`version`, `kv` = active mode `"int8"`/`"bf16"`, `expert_slots`, `expert_cache_mib` from `placement.expert_vram_gib`, `spec`/`mtp_max`, `images`).
- Attachment of pictures relies on `health.images` being true (mmproj file exists) and the existing `image_url` data-URL path through `nc_vision_bridge.hpp`.
- Ship-original `app.js` defaults were adapted: default `temperature` is `0` (greedy) and `samplingUntouched()` returns false, so the engine's MTP path stays active and the UI always sends the chosen sampling fields. The Images generation tab remains hidden (`image_generation: false`).

## OpenAI‑compatible tool / function calling (Mistral v15)

The HTTP server implements the Mistral v15 tool format natively in C++ (mirroring upstream `terminal/serve/nemochonk_dialect.py`):

- **Request → prompt**: `tools` (OpenAI `[{type:"function", function:{name, description, parameters}}]`, or legacy `functions`) is serialized verbatim and placed at the start of the `[SYSTEM_PROMPT]` block as `[AVAILABLE_TOOLS]…[/AVAILABLE_TOOLS]`. `tool_choice: "none"` suppresses the block. Assistant messages with `tool_calls` render as `[TOOL_CALLS]name[ARGS]{json}` before `</s>`; `role: "tool"` messages render as `[TOOL_RESULTS]{content}[/TOOL_RESULTS]` (tool token IDs in Tekken‑v15: `[AVAILABLE_TOOLS]`=5, `[/AVAILABLE_TOOLS]`=6, `[TOOL_RESULTS]`=7, `[/TOOL_RESULTS]`=8, `[TOOL_CALLS]`=9, `[ARGS]`=32, `[CALL_ID]`=33).
- **Output → `tool_calls`**: a small streaming state machine in the decode loop holds back only potential tag prefixes, passes normal text through as `content` deltas, parses one or more `[TOOL_CALLS]name[ARGS]{json}` blocks (balanced‑brace JSON scanner, `[CALL_ID]` accepted inside the name, parallel calls supported), and emits OpenAI `delta.tool_calls` chunks (first `id`/`type`/`name` + empty `arguments`, then the argument JSON) with final `finish_reason: "tool_calls"`. Non‑stream responses include `message.tool_calls`. Reasoning (`[THINK]…[/THINK]`) still streams as `reasoning_content`; partial calls cut off by `max_tokens` are dropped (`finish_reason: "length"`), complete calls at EOS are kept.
- **Verified on AC922** (6×V100, MTP d2): single tool call (non‑stream and SSE), tool‑result follow‑up turn (`[TOOL_RESULTS]` → final answer with `finish_reason: "stop"`), two parallel tool calls, and plain no‑tool chat all pass.


## 10. Sampling MTP (`temperature > 0`), Monitor tiles & history reset

- `NcEngine::step_mtp_sample` (used whenever `mtp_loaded && temp > 0`; CLI and HTTP): drafts up to `mtp_depth` tokens sampled from the tempered MTP logits `q_i` (compact support with the same `temperature / min_p / top_k / top_p` transform as `sample_logits`), then one batched trunk verify pass on `[last_token, drafts…]`; draft `x` is accepted with `min(1, p(x)/q(x))`, otherwise the replacement token is sampled from normalized `max(0, p − q)` over the target support; if all drafts pass, the bonus token is sampled from the final target row. GDP rollback / MTP KV repair is identical to the greedy path. Greedy (`temp == 0`) still calls `step_mtp_greedy`.
- Web UI Monitor: the two 1‑second tiles (`Decode` / `Prefill`) and the `tok_s` / `prefill_tok_s_mean` sparkline histories now show live values only while a request is active and return to `0.0` when idle (`/metrics` pushes both series on its ~0.85 s sampling tick; the one‑off per‑request prefill push was removed).

## 11. INT8 DSA KV cache (`--kv int8`)

- **Quantization**: symmetric per-token int8 for the DSA K/V/indexer-K caches; scale = `absmax / 127` stored as fp32 per token (K and V share separate scales; indexer-K has its own). Append kernels `k_kv_cache_append_q8` and `k_idx_k_cache_append_q8` use one 256-thread block per token (warp + block absmax reduction, then quantize + clamp to `[-127, 127]`).
- **Storage**: `int8_t[max_ctx * dim] + float[max_ctx]` per cache → ~326 MiB versus 640 MiB per DSA layer at 512K (about 0.5% scale overhead). The model's `params.json` declares `dsa.fp8_kv_cache: true` and `fp8_indexer: true`, so int8 KV is still above the precision the checkpoint was exported for.
- **Read paths**: indexer vector/TC kernels and MQA attention (`mqa16`, `split`, `tc`) are templated on `bool Q8`. Q8 instantiations load `uint2` (8 int8 values) + per-token scale and dequantize into `__half` / BF16 shared tiles on the fly; BF16 instantiations are unchanged, and the old public functions remain wrappers around `impl<false>`.
- **Engine / CLI**: `NcEngineOpts::kv_int8` (default `false` = BF16), CLI `--kv int8|bf16`, `DsaCache` gains q8 pointers + scale arrays, and `Impl::alloc_dsa_cache` handles both DSA blocks and the MTP cache. Startup log prints `KV cache mode: …`; `/metrics` `engine.kv` reports the active mode.
- **AC922 deployment**: `--ctx 524288 --chunk 8192 --kv int8` with `NC_PIPE_MB=1024`. Loads in ~63 s with 14,848/14,848 expert slots in VRAM (100%); tightest GPUs after load: GPU1 683 MiB free, GPU2/GPU4 939 MiB free, GPU5 ~3.8 GiB (plus 384 MiB engine reserve enforced during expert placement).
- **Measured** (MTP depth 2): 7,325-token prompt prefill **3,351 tok/s** (was 1,762–1,783 tok/s at BF16 chunk 2048), 18,060-token needle-in-haystack **2,882 tok/s** with exact secret recall; greedy decode ~90 tok/s (MTP 75%), temp 0.7 ~67 tok/s; tool calling and SSE streaming pass.
- **Disable**: `--kv bf16` (or omit `--kv`). With BF16 KV at 512K, keep `--chunk 2048` and `NC_PIPE_MB=512`.
