# Benchmarks & measurements

All numbers were measured on the test node unless noted. Everything is `--bench` mode
(single stream, deterministic prompt built by `nc_main.cpp`), model loaded with 100 % of
experts in VRAM (`14848/14848` slots, `promotes=0`, VRAM expert hits 100 %).

## Test bed

| Item | Value |
|---|---|
| Machine | IBM Power System AC922, POWER9 `ppc64le` |
| GPUs | 6× Tesla V100‑SXM2‑16GB (`sm_70`), no NVLink P2P available to the runtime (`P2P=0`, host pinned bridge used) |
| CUDA / driver | CUDA 12.4 (`nvcc` 12.4.99), driver 550.54.14 |
| Engine | `nemochonk` built with `CMAKE_CUDA_ARCHITECTURES=70`, Release |
| Model | `mistralai/NemoChonk-Nano-95B-A7B-Preview` — 40 blocks: 32 GDP recurrence, 8 DSA (sparse attention), 28 MoE, 4 dense; H=3072; 512 routed experts top‑10; 72 layers total incl. MTP; 4 shards / 63.33 GB |
| Vision | `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (3.375 GB), PyTorch BF16 encoder |
| Model load time | ~59 s per process (constant across runs) |

Benchmark shape: `--gpus 6 --ctx <ctx> --mtp 1 --mtp-depth 2 --chunk <c> --bench --pp <n> --tg 16 --repeats 1`
unless stated; each `pp` run is one fresh prefill of `<n>` tokens followed by 16 decode
tokens. `tg` readings are noisy because 16 tokens give only ~12–14 MTP steps (acceptance
rate varies 64–100 %); treat tg differences under ~10 % as noise. `pp` is stable.

---

## 1. MTP depth sweep (before Tensor Core work)

`--bench --pp 2048 --tg 256 --repeats 2 --ctx 4096 --chunk 256`

| depth | tg tok/s (2 runs) | mean | pp tok/s | acceptance | tok/step |
|---:|---:|---:|---:|---:|---:|
| 0 (base) | 64.76 / 64.14 | 64.45 | 668 | — | 1.00 |
| 1 | 86.27 / 84.60 | 85.44 | 618 | 84.2–85.5 % | 1.84–1.86 |
| **2** | **87.31 / 90.99** | **89.15** | 629 | 65.8–70.1 % | 2.32–2.40 |
| 3 | 85.94 / 88.90 | 87.42 | 620 | 57.2–59.1 % | 2.72–2.77 |
| 4 | 80.97 / 71.80 | 76.39 | 630 | 41.0–49.1 % | 2.64–2.97 |
| 5 | 74.89 / 73.86 | 74.38 | 624 | 40.2–41.2 % | 3.01–3.06 |

- **`--mtp-depth 2` is optimal**: +38 % decode over the non‑MTP baseline.
- MTP costs ~5–6 % prefill (extra MTP head KV fill per chunk); worth it for decode.

---

## 2. Length and chunk scaling (baseline SIMT experts, MTP d2)

`--bench --ctx 28672 --tg 128`

| pp length | pp tok/s | tg tok/s |
|---:|---:|---:|
| 1 024 | 612.52 | 95.85 |
| 4 096 | 626.95 | 95.64 |
| 8 192 | 618.10 | 96.57 |
| 16 384 | 607.08 | 86.91 |
| 25 000 | 603.15 | 83.26 |

Chunk size / MTP at pp = 25 000 (chunk default is 256):

| config | pp tok/s | 25K wall time | tg tok/s |
|---|---:|---:|---:|
| chunk 256, MTP d2 | 603.15 | 41.4 s | 83.26 |
| **chunk 1024, MTP d2** | **670.91** | **37.3 s** | 91.56 |
| **chunk 2048, MTP d2** | **681.30** | **36.7 s** | 88.99 |
| chunk 256, MTP off | 636.51 | 39.3 s | 63.34 |

Observation: prefill speed was almost flat from 1K to 25K (612 → 603) — the bottleneck was
not attention but the routed experts (FP32 SIMT).

### Baseline diagnosis

- Routed MXFP4 expert FLOPs/token: 72 layers × 10 experts × (768×4096×2) ≈ **4.53 B**
  multiply-adds ≈ 68 % of the 6.7 B active parameters.
- At ~603 tok/s this is ~8.1 TFLOP/s effective — ~6–9 % of the node's ~94 TFLOP/s FP32
  SIMT peak and a tiny fraction of the ~750 TFLOP/s FP16 Tensor Core peak.
- Dense layers were already on FP16 Tensor Core via cuBLAS (`CUBLAS_GEMM_DEFAULT_TENSOR_OP`
  with an FP16 scratch path for `sm < 80`). Only the routed‑expert prefill and the
  attention/indexer kernels were pure SIMT — hence the two optimization tracks below.

---

## 3. Tensor Core experts (WMMA), 25K / 8K prefill

`--bench --gpus 6 --chunk <c> --pp 25000 --tg 128` (MTP d2)

| config | SIMT baseline | WMMA v1 (8‑tok groups, 64‑row blocks) | **WMMA v2 (16‑tok groups, 128‑row blocks, 256 threads)** |
|---|---:|---:|---:|
| 25K, chunk 1024 | 670.91 | 820.15 | **1,076.37 tok/s (+60 %)** |
| 25K, chunk 2048 | 681.30 | 857.78–860.12 | **1,152.91 tok/s (+69 %)** |
| 8K, chunk 2048, MTP off | baseline ~900 (SIMT) | 903.82 | **1,233.77 tok/s** |
| 2K, chunk 256, MTP d2 | 629–638 | 647.56 | 638.13 (groups average ~5 tokens → no gain) |
| tg @25K, chunk 2048 | 83.26 | 61.59 (bug: MTP verify hit WMMA padding; fixed by `n_groups >= 64`) | **92.23 tok/s** |

`nsys` on 32K‑era profile (pp 8192, chunk 2048, MTP off, wall 6.64 s, kernel sum 5.86 s):

| kernel group | time | % of wall |
|---|---:|---:|
| WMMA w1 | 1.594 s | 27.2 % |
| WMMA w2 | 1.560 s | 26.6 % |
| GDP recurrence | 0.987 s | 16.8 % |
| dense cuBLAS BF16→FP16 TC GEMMs | 0.577 s | 9.8 % |
| MQA attention (SIMT) | 0.482 s | 8.2 % |
| indexer/top‑k + conversions + writes | ~0.66 s | ~10 % |

At this point GPU work was still executed one GPU at a time per chunk (sum of kernel times
≈ wall), which motivated the micro‑batch pipeline.

---

## 4. Tensor Core attention/indexer and the 6‑GPU pipeline (32K)

Correctness first (unit tests + greedy comparison):

```
[PASS/CHECK] TC MQA attn (sparse100, T=16): cos=0.9999986 max_abs=0.00025
[PASS/CHECK] TC DSA indexer scores+topk (T=32): max_score_diff=0.000000 bad=0
ALL UNIT TESTS: PASS
```

1502‑token prompt, `--chunk 2048 --mtp 0 --gen 32 --temp 0`:
`NC_NO_PIPELINE=1` vs `NC_PIPE_MB=512` → generated text **byte‑identical**
(prefill 1.244 s → 1.005 s).

Pipeline sweep, 32K prefill + tg 16, MTP d2, `--ctx 40000`
(`NC_PIPE_MB` in column 3; serial row is with pipeline off):

| config | chunk | NC_PIPE_MB | pp tok/s | tg tok/s |
|---|---:|---:|---:|---:|
| serial (WMMA experts only, 25K ref) | 2048 | — | 1,153 (25K) | 92.23 |
| serial (TC attn + WMMA) | 8192 | — | 1,247.23 | 93.30 |
| pipeline | 2048 | 256 | 2,095.67 | 99.52 |
| pipeline | 2048 | 512 | 1,853.76 | 80.07 |
| pipeline | 4096 | 512 | 2,415.05 | 80.14 |
| pipeline | 4096 | 1024 | 2,659.52 (repeats 3: 2,652.7 / 2,697.1 / 2,697.3) | 93.4–95.6 |
| pipeline | 6144 | 1024 | 3,026.68 | 92.35 |
| pipeline | 8192 | 256 | 2,787.82 | 105.02 |
| pipeline | 8192 | 512 | 2,853.47 | 85.12 |
| **pipeline** | **8192** | **1024** | **3,475.11** | 84.95–93 |
| pipeline | 8192 | 2048 | 2,794.78 | 93.35 |

- Headline: **1,153 → 3,475 tok/s** at 32K (≈ 3.0× over the WMMA‑only baseline;
  +178 % over the serial chunk‑8192 run on the same day).
- `--chunk 8192` + `NC_PIPE_MB=1024` is the sweet spot: M = 8 micro‑batches per chunk,
  filling the 2‑slot ring so that all 6 GPUs stay busy concurrently.
- The `chunk 8192` scratch cost: per‑GPU `kv+scratch` grows from 0.75 GiB (chunk 2048) and
  1.49 GiB (chunk 4096) to **2.98 GiB** (Tmax‑scaled buffers). At `--ctx 40000` the tightest
  GPU sits at ~13.75 GiB of 16 GiB; for 64K+ contexts use chunk 2048/4096 instead.

---

## 5. Long context (64K) and 512K capacity

### 5.1 64K

`--ctx 70000 --bench --pp 65536 --tg 16 --repeats 1`, MTP d2, chunk 2048 (WMMA experts,
before TC attention/pipeline):

- **pp 1,049.62 tok/s, tg 88.24 tok/s**, VRAM hit 100 %, total wall 2 m 03 s (incl. 59 s load).
- For comparison: 8K pp 1,233.77, 25K pp 1,152.91; tg 25K 92.23, 64K 88.24.

### 5.2 512K context load

`--ctx 524288 --mtp 1 --mtp-depth 2 --chunk 2048`:

- Loads in 58.9 s; `/health` reports `max_ctx=524288, vram_experts=14848/14848` (100 % in VRAM).
- Used memory after load (MiB / 16384) per GPU:
  `GPU0 8492, GPU1 13552, GPU2 12984, GPU3 11856, GPU4 12984, GPU5 10262`
  → free: `7892 / 2832 / 3400 / 4528 / 3400 / 6122` MiB.
  GPU1 and GPU3 each host two DSA blocks (blocks 7,12 and 22,27).

KV accounting:

- Per DSA layer per token: K 256 + V 256 + idx_k 128 = 640 values × 2 B = 1,280 B.
- 512K tokens → 640 MiB per DSA layer; 8 DSA blocks ≈ 5.0 GiB; MTP head adds ~625 MiB →
  ~5.6 GiB total KV, spread over the 6 GPUs by their DSA block count.
- Indexer scratch per GPU: `min(chunk, 32) × max_ctx × 4 B` = 64 MiB @512K.

### 5.3 Prefill time scaling

Using 8K (6.64 s), 25K (21.68 s) and 64K (62.44 s) wall times, `T(N) ≈ aN + bN²` with
`a ≈ 7.9e-4 s/tok`, `b ≈ 2.1–2.5e-9 s/tok²`:

- 512K single prefill ≈ **1,000–1,100 s (~17–18 min)**; marginal speed at the end
  ~310–320 tok/s. Length‑dependent terms (indexer scoring/top‑k/attention) dominate at 512K.
- Estimated 512K decode: ~60–80 tok/s.
- These numbers are pre‑pipeline / pre‑TC‑attention; the pipeline and TC attention should
  shorten the length‑dependent part but the 512K path was not re‑benchmarked with them.

### 5.4 Why 4 × 512K concurrency is not supported

1. **Architecture**: the HTTP server is a single‑threaded accept loop that handles each
   request inline (`total_slots: 1`); the engine owns one `cur_pos_`, one set of KV caches
   and GDP recurrence state. The 4 prefix checkpoints are host‑side snapshots (GDP conv/ssm +
   last hidden state) for prefix reuse, not additional KV sets.
2. **VRAM**: a 512K sequence on GPU1 (2 DSA layers) costs 2×640 = 1,280 MiB KV; only
   2,832 MiB free, so at most ~2.2 more sequences fit (~3 total). 4 × 512K needs ~5,120 MiB
   → short by ~1.1 GiB (plus reserve).
3. **Time**: serialized 4 × (prefill + decode) would take well over an hour per batch.

INT8 KV (`--kv int8`, now implemented — see §5.5) halves KV size and is what lets a 512K
context run `--chunk 8192` + `NC_PIPE_MB=1024` with all experts in VRAM; quantization alone
does not lift the old chunk‑2048 baseline much, the prefill win comes from the larger chunk
it unlocks. 4×512K concurrency remains unsupported by the single-slot engine architecture.

---

## 6. Vision (timing / VRAM)

- Prefix cache for a conversation with the same image: reusing a ~300‑token prefix took
  **~86 ms** vs **~646 ms** without reuse.
- Vision encoder runs per request as a subprocess (`python vision_encode.py`); one image
  produces a `py × px` grid of merged patch rows plus `py − 1` `[IMG_BREAK]` rows; all of
  these are spliced as embedding rows at the `[IMG]` marker, followed by one text
  `[IMG_END]` token.
- Measured encoder cost (mmproj loaded BF16, chunked fp32 attention):

  | input | preprocessed | grid | vision rows | encode time | peak VRAM |
  |---|---|---|---:|---:|---:|
  | 1024×1024 | 1036×1036 | 74×74 | 1405 (37×37 + 36 breaks) | 3.0 s | 3.72 GiB |
  | 1540×1024 | 1540×1036 | 110×74 | 2071 (55×37 + 36 breaks) | 5.3 s | 4.01 GiB |

  End‑to‑end with the engine resident (`--ctx 40960 --chunk 8192`, `NC_PIPE_MB=1024`),
  1024×1024 image: `Vision prefill: 1428 tokens (23 text + 1405 vision rows)`,
  pp 1,031 tok/s for the whole 1428‑token prompt, tg 86.6 tok/s. (Before the chunked
  attention change the encoder peaked at 7.46 GiB and OOM‑ed on GPU0, which only had
  ~5.6 GiB free.)

### 5.5 INT8 KV cache at full 512K configuration

Deployment: `--ctx 524288 --chunk 8192 --kv int8`, `NC_PIPE_MB=1024`, MTP depth 2, 6×V100-16GB.

- Load: ~63 s; every GPU reports 512/512 expert slots (14,848/14,848 total = 100% in VRAM).
  `kv+scratch` = 3.04 GiB per GPU; free after load: GPU0 5.6 GiB, GPU1 683 MiB, GPU2 939 MiB,
  GPU3 2.3 GiB, GPU4 939 MiB, GPU5 3.7 GiB.
- Prefill: 7,325-token prompt **3,351.1 tok/s** (`prompt_ms` 2,186) vs 1,762–1,783 tok/s on the
  earlier BF16/chunk-2048 service at the same prompt length; 18,060-token prompt **2,881.7 tok/s**.
- Decode + MTP: greedy 18K context 90.1 tok/s (MTP accept 75.0%); 7.3K prompt `temp 0.7` 67.2 tok/s
  (accept 58.9%); tool-calling request 73.6 tok/s (accept 72.0%); SSE stream 73.7 tok/s.
- Accuracy check: 18,060-token needle-in-haystack with the secret placed at the start returns
  `PLUM-7429-BLUE` exactly (greedy, 35 tokens incl. reasoning); short-answer generation coherent.
- BF16 comparison: `--kv bf16` remains the default and unchanged; at 512K it needs `--chunk 2048`
  + `NC_PIPE_MB=512` because GPU1 falls below the 384 MiB expert-placement reserve at chunk 8192.
