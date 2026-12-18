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
 engine/src/nemochonk/nc_engine.cu         | 500 ++++++++++++++++++++++++--
 engine/src/nemochonk/nc_engine.hpp        |  23 +-
 engine/src/nemochonk/nc_http_server.hpp   | 141 ++++++--
 engine/src/nemochonk/nc_kernels.cu        | 558 +++++++++++++++++++++++++++++-
 engine/src/nemochonk/nc_main.cpp          |  55 ++-
 engine/src/nemochonk/nc_tekken.hpp        |  22 +
 engine/src/nemochonk/nc_unit_test.cpp     | 142 ++++++++
 engine/src/nemochonk/nc_vision_bridge.hpp | 278 +++++++++++++++
 8 files changed, 1646 insertions(+), 73 deletions(-)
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

See `../docs/IMPLEMENTATION.md` for details and `../docs/BENCHMARKS.md` for numbers.

### Line endings

The patch is LF‑only. The working tree on the test machine had CRLF in some files due to
editing on Windows; the patch normalizes everything to LF, which compiles identically
(verified: applied tree on AC922 builds and passes tests).

### Reverting

```bash
git apply -R patches/0001-nemochonk-v100-tensorcore-vision-pipeline.patch
```
