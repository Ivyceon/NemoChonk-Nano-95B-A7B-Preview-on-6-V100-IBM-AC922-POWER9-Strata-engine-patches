# Suggested PR / commit description

**Title:** `nemochonk: Volta Tensor Core prefill (WMMA experts + TC DSA/MQA), Pixtral vision, 6-GPU micro-batch pipeline`

**Branch base:** `RubenTorney/Strata` `feat/nemochonk-nano-95b` (`53c5b5f6`)

---

### Summary

Adds the pieces needed to run `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95B A7B,
MXFP4 routed experts, Pixtral vision, 3‑token MTP) on Volta‑class GPUs (6× V100‑SXM2‑16GB at
`sm_70`) and brings prefill throughput from ~600 tok/s to ~3.5K tok/s at 32K context.

**1. Vision tower support**
- `nc_vision_bridge.hpp`: shared bridge that runs `tools/vision_encode.py` (PyTorch Pixtral
  tower reading the ggml‑org `mmproj` GGUF) and splices `[IMG]` (10) → N vision rows →
  `[IMG_END]` (13), matching llama.cpp's mtmd chunk layout.
- New engine API: `embed_tokens_bf16`, `forward_embeddings_bf16_tagged`,
  `reuse_prefix_tags`; tagged `PrefixCheckpoint`; tokenizer special‑token longest match
  (`nc_tekken.hpp`).
- CLI: `--image`, `--mmproj`, `--vision-python`, `--vision-script`, `--vision-device`,
  `--max-edge`.
- HTTP OpenAI API: multimodal `content` arrays (`text` / `input_text` / `image_url` /
  `input_image` / `image`) with data URLs, URLs or local paths.

**2. MTP no longer disabled with vision**
- MTP head can consume BF16 embedding rows (`run_mtp_batch_emb`, `run_mtp_step_emb`,
  `run_mtp_batch_after_emb`), keeping MTP KV aligned on mixed text + vision prefills.

**3. Tensor Core routed‑expert prefill (`sm_70`)**
- `k_mxfp4_w1_act_grouped_wmma` / `k_mxfp4_w2_accum_grouped_wmma`: WMMA 16×16×16 FP16‑in /
  FP32‑acc grouped GEMM, MXFP4 decoded on the fly in shared memory. Decode and MTP verify
  keep the existing SIMT kernels (`n_groups >= 64` threshold).
- `nc_engine.cu`: 16 tokens per group when `T >= 1024 && !is_kquant`.
- 25K prefill: 681 → 1,153 tok/s; 8K: ~600 → 1,234 tok/s (`chunk 2048`).

**4. Tensor Core DSA indexer + MQA attention**
- `k_dsa_indexer_scores_tc` (4 heads × 4 queries per 16‑row tile, 64‑key tiles) and
  `k_mqa_attn_tc` (QKᵀ + P·V, 256‑dim heads, 64‑key tiles, `1/16` scale), both WMMA
  16×16×16. Causal + sparse top‑k masks preserved. `NC_PF_NO_TC_ATTN=1` falls back to SIMT.

**5. 6‑GPU micro‑batch pipeline**
- `pipe_init/pipe_try/pipe_run_chunk` in `nc_engine.cu`: split each chunk into
  `NC_PIPE_MB`‑token micro‑batches (default 512), one worker thread + stream per GPU,
  2‑slot wide‑residual ring, event + atomic sequence handshake, P2P `cudaMemcpyPeerAsync`
  or pinned‑host bridge fallback, final norm + D2D into `d_final_h` per micro‑batch on the
  last GPU. `NC_NO_PIPELINE=1` restores the serial loop.
- Concurrency fix: MoE dispatch bucketing vectors (`gpu_buckets/peer_buckets/cpu_buckets`)
  are now `thread_local`; previously they were engine‑global and corrupted the heap when
  called concurrently by multiple GPU workers.

### Performance (6× V100‑16GB, `sm_70`, MTP depth 2, 100 % experts in VRAM)

| workload | before | after |
|---|---:|---:|
| 25K prefill (chunk 2048) | 681 tok/s | 1,153 tok/s |
| 32K prefill (serial chunk 8192, TC attn) | — | 1,247 tok/s |
| **32K prefill (pipeline, chunk 8192, `NC_PIPE_MB=1024`)** | — | **3,475 tok/s** |
| 25K decode (MTP d2) | 83 tok/s | 92 tok/s |
| 64K prefill (chunk 2048, before TC attn/pipeline) | — | 1,050 tok/s |

### Test plan

- `nc_unit_test` — all pass; new `test_tc_mqa_and_indexer_parity`:
  TC MQA (sparse top‑100, T=16) cos 0.9999986 / max_abs 0.00025;
  TC DSA indexer + top‑k (T=32) max_score_diff 0.0, bad 0.
- `NC_PF_WMMA_ALL=1 nc_unit_test` — pass (WMMA expert path on small groups).
- Pipeline vs serial greedy output byte‑identical (1502‑token prompt, `--chunk 2048`,
  `--gen 32 --temp 0`, `NC_NO_PIPELINE=1` vs `NC_PIPE_MB=512`).
- Stress: 32K bench repeated; `chunk 8192` with `NC_PIPE_MB` 256/512/1024/2048; serial
  `chunk 8192`. All exit 0, no CUDA errors.

### Backward compatibility / fallbacks

- All new features are opt‑in at runtime (CLI flags / env vars); default behavior without
  `--image` and with `NC_NO_PIPELINE`/`NC_PF_NO_*` unset only adds faster kernels that are
  numerically parity‑tested.
- No changes outside `engine/src/nemochonk/`.
- Build: `cmake -S engine/src/nemochonk -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70`.
