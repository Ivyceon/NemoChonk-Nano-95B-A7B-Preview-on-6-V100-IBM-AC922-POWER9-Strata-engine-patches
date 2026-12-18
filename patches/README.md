# Patch

## `0001-nemochonk-v100-tensorcore-vision-pipeline.patch`

Unified diff against `RubenTorney/Strata`, branch `feat/nemochonk-nano-95b`
(snapshot commit `53c5b5f6`). Touches only `engine/src/nemochonk/`.

```bash
cd /path/to/strata
git apply --stat patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch
git apply --check patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch
git apply patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch
```

### Changed files
```
  engine/src/nemochonk/nc_engine.cu         |  854 ++++++++++++++++++-
  engine/src/nemochonk/nc_engine.hpp        |   34 +-
  engine/src/nemochonk/nc_http_server.hpp   | 1309 +++++++++++++++++++++++++++--
  engine/src/nemochonk/nc_kernels.cu        |  876 ++++++++++++++++++-
  engine/src/nemochonk/nc_kernels.cuh       |   26 +
  engine/src/nemochonk/nc_main.cpp          |   82 +-
  engine/src/nemochonk/nc_tekken.hpp        |   61 +-
  engine/src/nemochonk/nc_unit_test.cpp     |  142 ++++
  engine/src/nemochonk/nc_vision_bridge.hpp |  278 ++++++
 9 files changed, 3487 insertions(+), 175 deletions(-)
```

### What's in it

1. **Pixtral vision support** — `nc_vision_bridge.hpp` (new), CLI flags
   (`--image/--mmproj/--vision-python/--vision-script/--vision-device/--max-edge`),
   `embed_tokens_bf16`, `forward_embeddings_bf16_tagged`, `reuse_prefix_tags`,
   tokenizer special‑token longest match, OpenAI `content` array support in the HTTP server.
2. **MTP with vision** — embedding‑fed MTP paths (`run_mtp_batch_emb`,
   `run_mtp_step_emb`, `run_mtp_batch_after_emb`).
3. **Tagged prefix cache** — `PrefixCheckpoint.tags`, vision row hash tags.
4. **WMMA MXFP4 expert prefill** — `k_mxfp4_w1_act_grouped_wmma`,
   `k_mxfp4_w2_accum_grouped_wmma`, 16‑token groups during prefill, `NC_PF_NO_WMMA`,
   `NC_PF_WMMA_ALL`.
5. **TC DSA indexer & MQA attention** — `k_dsa_indexer_scores_tc`, `k_mqa_attn_tc`,
   `NC_PF_NO_TC_ATTN`.
6. **6‑GPU micro‑batch pipeline** — `pipe_init/pipe_try/pipe_run_chunk`, `NC_PIPE_MB`,
   `NC_NO_PIPELINE`; includes the `thread_local` fix for MoE bucketing vectors.
7. **Unit test** — `test_tc_mqa_and_indexer_parity()`.
8. **Sampling MTP** — `step_mtp_sample` (exact speculative sampling for `temp > 0`),
   greedy `step_mtp_greedy` kept for `temp == 0`; Monitor sparkline history resets to 0 at idle.
9. **Tool / function calling** — OpenAI `tools` → `[AVAILABLE_TOOLS]` in `[SYSTEM_PROMPT]`,
   assistant `tool_calls` → `[TOOL_CALLS]name[ARGS]{json}`, `role:"tool"` → `[TOOL_RESULTS]`;
   streaming/non-stream `[TOOL_CALLS]` parser emitting `tool_calls` + `finish_reason: "tool_calls"`.
10. **INT8 DSA KV cache** — `--kv int8` per-token symmetric int8 K/V/indexer-K caches with fp32 scales
    (`nc_kv_cache_append_q8`, `nc_idx_k_cache_append_q8`, polymorphic Q8 indexer/attention kernels);
    halves KV VRAM so 512K context runs `--chunk 8192` + `NC_PIPE_MB=1024` with 100% experts in VRAM.
    `/metrics` `engine.kv` reflects the active mode (`int8`/`bf16`).

See `../docs/IMPLEMENTATION.md` for details and `../docs/BENCHMARKS.md` for numbers.

### Line endings

The patch is LF‑only. The working tree on the test machine had CRLF in some files due to
editing on Windows; the patch normalizes everything to LF, which compiles identically
(verified: applied tree on AC922 builds and passes tests).

### Reverting

```bash
git apply -R patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch
```
