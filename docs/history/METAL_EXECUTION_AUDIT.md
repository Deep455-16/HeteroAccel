# Phase 38 — Metal Execution Transparency Audit

**Project:** HeteroAccel  
**Platform:** Apple M5 Pro (`arm64`), 24.00 GiB Unified Memory (`18,186 MiB` Metal `recommendedMaxWorkingSetSize`), macOS `26.5.1 (25F80)`  
**Audited Target Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB` / `16,458,003,104` B, `qwen3moe`, 48 layers, 128 experts, top-8 routing)  
**Measurement Tooling:** `MTLCommandBuffer` hardware GPU timestamps (`GPUEndTime - GPUStartTime`), `mincore()` mmap page residency, Mach `TASK_VM_INFO`, `vm.swapusage`, and `--trace-ops` / `ExecutionTransparencyReport`.

---

## 1. Execution Path Dichotomy in `HydroXLMetalEngineAdapter`

Auditing `src/orchestration/HydroXLEngineAdapter.cpp` and `src/hydroxl/MetalTensorOps.mm` established that `hydroxl_metal` has **two distinct execution paths** depending on whether `HydroXLModel::isQuantizedMmap()` activates (`file_size >= 128 MiB`, `is_moe`, or `prefer_quantized_mmap=true`):

1. **Path A — Zero-Copy Quantized Mmap Mode (`quantized_mmap = true`, used for Qwen3-30B-A3B and all MoE / large GGUF models):**
   - **100% of transformer operations** (token embedding lookup, RMSNorm, Q/K/V/O projections, per-head QK-norm, RoPE, FP16 KV-cache writes, GQA causal attention, MoE router projection, top-k softmax routing, expert-grouped or parallel fused MoE gate/up/SwiGLU/down, residual reductions, final output norm, `Q6_K` LM-head projection, and deterministic greedy `argmax_f32`) execute natively inside Metal compute encoders (`MTLComputeCommandEncoder`) with **0 CPU fallbacks (`fallbacks = 0`)**.
   - **Host CPU work is explicitly limited to:** (a) prompt BPE tokenization (`tokenize_cpu`), (b) top-k/temperature/repeat-penalty sampling when non-greedy (skipped completely during greedy `temp=0, repeat_penalty=1.0` via GPU `hydroxl_argmax_f32`, transferring only a 4-byte `uint32_t` token ID instead of copying `608 KiB` of logits), and (c) UTF-8 token detokenization (`sample_and_detokenize_cpu`).

2. **Path B — Hybrid F32 Mode (`quantized_mmap = false`, `< 128 MiB` dense F32 test fixtures):**
   - `forwardTokenWithOps()` dispatches `rmsnorm`, `matvecHost`, and `elemwise` (`swiglu`, `geglu`, residual add) on Metal (`metal_gpu`), while executing `embed_lookup`, `qk_norm_rope_kv_write`, `causal_attention`, `post_attn_norm`, `post_ffn_norm`, and `final_logit_softcap` on **CPU** host vectors.
   - Prior to Phase 38, this CPU attention/RoPE split and host-sync overhead were not exposed. Phase 38's `recordAuditOp()` + `MetalTensorOps` telemetry now flag every Path B CPU operation honestly with `executed_on_gpu = false`, `fallback_occurred = true`, and an explicit remediation reason (`Hybrid F32 path (<128 MiB non-mmap model)`).

---

## 2. Measured Operation-Level Hardware Trace (`Qwen3-30B-A3B-IQ4_XS`)

Measured with:
```bash
./build/adaptive-gpu infer \
  --model models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf \
  --backend hydroxl_metal --chat --no-think --n-ctx 2048 --max-tokens 16 --temp 0 \
  --prompt "Explain in clear engineering terms why unified memory on Apple Silicon eliminates PCIe host-to-device transfers during LLM inference." \
  --trace-ops --telemetry-json docs/benchmarks/phase38_qwen30b_mac.json
```

Summary metrics from that per-op trace (`35` prompt tokens in `batch=32 + batch=3`, `16` output tokens -> `15` decode forward passes):
- **Pipeline mode:** `batched_prefill+single_cb_decode` (`op_timing_mode = per_op_command_buffer_hw_timestamps`)
- **Command buffers / kernel dispatches:** `11,585` GPU command buffers/dispatches (`gpu_op_calls = 11,585`), `cpu_op_calls = 2`, **`fallback_count = 0`**
- **Hardware GPU time:** `562.753 ms` total (`274.780 ms` prefill + `287.973 ms` decode)
- **Host encode & sync overhead (per-op trace mode):** `1,635.106 ms` across `11,585` serialized command buffers; in normal batched single-CB production mode (`69` CBs across 64 generated tokens), total host sync drops to **`39.51 ± 14.22 ms`** (`2.8%` of GPU execution time).
- **CPU stages:** `tokenize_cpu = 0.304 ms`, `cpu_logits_transfer_ms = 0.000 ms` (GPU argmax fast path), `sample_and_detokenize_cpu = 0.071 ms`.

### 2.1 Prefill Phase Operations (`35` tokens = chunk `[32]` + tail `[3]`)

| Operation | Backend | Quant / Dtype | Batch `[32]` Calls | Batch `[32]` GPU HW (ms) | Chunk `[3]` GPU HW (ms) | Notes |
|---|---|---|---:|---:|---:|---|
| `tokenize_cpu` | `cpu` | `I32` | 1 | `0.304` (CPU) | — | BPE prompt encoding |
| `embed_lookup_quant_batch` | `metal_gpu` | `IQ4_XS` | 1 | `0.022` | `0.004` | Zero-copy mmap table lookup |
| `attn_rmsnorm_batch` | `metal_gpu` | `F32` | 48 | `0.482` | `0.574` | SIMD-group reduction |
| `attn_q_matmul_batch` | `metal_gpu` | `IQ4_XS` | 48 | `26.310` | `3.220` | Dedicated `TILE_T=8` IQ4_XS kernel |
| `attn_k_matmul_batch` | `metal_gpu` | `Q8_0` | 48 | `32.745` | `3.061` | Generic SIMD `qmatmul` kernel |
| `attn_v_matmul_batch` | `metal_gpu` | `Q5_K` | 48 | `4.123` | `0.917` | Dedicated `TILE_T=8` Q5_K kernel |
| `qk_norm_rope_kv_write_batch` | `metal_gpu` | `F16` | 48 | `0.534` | `0.248` | Fused per-head QK-norm + NEOX RoPE + F16 KV write |
| `gqa_attention_f16kv_batch` | `metal_gpu` | `F16` | 48 | `2.398` | `0.973` | Causal 32:4 GQA attention |
| `attn_out_matmul_batch` | `metal_gpu` | `Q5_K` | 48 | `27.123` | `3.890` | Dedicated `TILE_T=8` Q5_K kernel |
| `residual_add_attn_batch` | `metal_gpu` | `F32` | 48 | `0.255` | `0.113` | In-place residual add |
| `ffn_rmsnorm_batch` | `metal_gpu` | `F32` | 48 | `0.522` | `0.466` | FFN pre-norm |
| `moe_router_matmul_batch` | `metal_gpu` | `F32` | 48 | `4.944` | `2.096` | `[B,2048] -> [B,128]` F32 router logits |
| `moe_topk_route_batch` | `metal_gpu` | `F32` | 48 | `2.202` | `2.176` | Softmax + top-8 weight normalization |
| `moe_build_expert_groups` | `metal_gpu` | `U32` | 48 | `2.508` | `0.675` | Builds compact CSR-like active expert list |
| `moe_grouped_gate_up_swiglu` | `metal_gpu` | `IQ4_XS` | 48 | `79.058` | `9.895` | Expert-grouped fused gate+up+SwiGLU (skips inactive experts) |
| `moe_grouped_down` | `metal_gpu` | `IQ4_XS` | 48 | `52.624` | `8.039` | Expert-grouped down projection |
| `moe_batch_reduce_residual` | `metal_gpu` | `F32` | 48 | `0.525` | `0.333` | Weighted scatter-reduce + residual |
| `output_rmsnorm` | `metal_gpu` | `F32` | 1 | — | `0.010` | Final hidden state `[2048]` norm (token `B-1` only) |
| `lm_head` | `metal_gpu` | `Q6_K` | 1 | — | `1.607` | 8-row/TG 256-thread `Q6_K` (`[2048]->[151936]`) |
| `argmax_f32` | `metal_gpu` | `F32` | 1 | — | `0.111` | Deterministic GPU argmax (`4` B readback) |

### 2.2 Decode Phase Operations (`15` steps, `720` layer calls = `15 * 48`)

| Operation | Backend | Quant / Dtype | Calls (`15` steps) | Total GPU HW (ms) | Per-Token GPU HW (ms/tok) |
|---|---|---|---:|---:|---:|
| `embed_lookup_quant` | `metal_gpu` | `IQ4_XS` | 15 | `0.055` | `0.004` |
| `attn_rmsnorm` | `metal_gpu` | `F32` | 720 | `7.828` | `0.522` |
| `attn_q_proj` | `metal_gpu` | `IQ4_XS` | 720 | `21.305` | `1.420` |
| `attn_k_proj` | `metal_gpu` | `Q8_0` | 720 | `13.254` | `0.884` |
| `attn_v_proj` | `metal_gpu` | `Q5_K` | 720 | `7.581` | `0.505` |
| `qk_norm_rope_kv_write` | `metal_gpu` | `F16` | 720 | `3.331` | `0.222` |
| `gqa_attention_f16kv` | `metal_gpu` | `F16` | 720 | `~16.4` | `~1.09` |
| `attn_out_proj` | `metal_gpu` | `Q5_K` | 720 | `30.489` | `2.033` |
| `residual_add_attn` | `metal_gpu` | `F32` | 720 | `2.616` | `0.174` |
| `ffn_rmsnorm` | `metal_gpu` | `F32` | 720 | `8.586` | `0.572` |
| `moe_router_proj` | `metal_gpu` | `F32` | 720 | `15.108` | `1.007` |
| `moe_topk_route` | `metal_gpu` | `F32` | 720 | `31.918` | `2.128` |
| `moe_decode_gate_up_swiglu` | `metal_gpu` | `IQ4_XS` | 720 | `50.311` | `3.354` |
| `moe_decode_down` | `metal_gpu` | `IQ4_XS` | 720 | `54.345` | `3.623` |
| `moe_decode_reduce_residual` | `metal_gpu` | `F32` | 720 | `3.248` | `0.217` |
| `output_rmsnorm` | `metal_gpu` | `F32` | 15 | `0.150` | `0.010` |
| `lm_head` | `metal_gpu` | `Q6_K` | 15 | `19.629` | `1.309` |
| `argmax_f32` | `metal_gpu` | `F32` | 15 | `1.706` | `0.114` |
| `sample_and_detokenize_cpu` | `cpu` | `U32` | 1 | `0.071` (CPU) | `0.005` |

---

## 3. Memory Accounting, Sliding Zero-Copy Buffers & `mincore()` Residency

### 3.1 Root Causes Resolved in Phase 38

1. **Multi-Buffer Sliding `newBufferWithBytesNoCopy` for Models Exceeding `[MTLDevice maxBufferLength]`:**
   - Apple Metal enforces `[MTLDevice maxBufferLength]` per `id<MTLBuffer>` (smaller than the `15.33 GiB` model file). Wrapping a single region `> maxBufferLength` failed with `nil` under `MAP_SHARED`.
   - Phase 38 (`src/hydroxl/MetalTensorOps.mm::registerMappedRegion`) creates sliding overlapping page-aligned `newBufferWithBytesNoCopy` views capped at `384 MiB` overlap (exceeding the largest single tensor `~297 MiB` while saving `~1.7 GiB` of duplicate VM mappings compared to a `2 GiB` overlap).
   - MoE fused kernels (`hydroxl_moe_decode_gate_up_swiglu`, `hydroxl_moe_grouped_gate_up_swiglu`) bind `W_gate [[buffer(0)]]` and `W_up [[buffer(5/7)]]` independently so adjacent tensors spanning sub-buffer boundaries remain safe.
2. **True Unified Memory Visibility vs Naive Metrics:**
   - `MemoryTelemetry::inspectMappedRegion()` uses POSIX `mincore()` to measure actual in-core pages (`15,695.57 MiB` mapped virtual vs `15,695.57 MiB` resident in-core after warm load), alongside `[MTLDevice currentAllocatedSize]` (`16,334.53 MiB` for `n_ctx=2048`), OS `max_rss` (`15.48 GiB`), and anonymous Mach `phys_footprint` (`400.34 MiB`).
3. **`llama_synchronize(ctx_)` Timing Fix in `LlamaCppEngine`:**
   - Added explicit `llama_synchronize(ctx_)` before stopping `prompt_eval_ms` and `generation_ms` clocks in `src/llm/LlamaCppEngine.cpp`, eliminating async Metal tail drift from orchestrated `metal` benchmarks.
4. **Remaining Engineering Bottlenecks Identified by Audit Telemetry:**
   - In decode (`54.83 tok/s` vs `84.45 tok/s` in `llama.cpp`), `moe_decode_gate_up_swiglu` + `moe_decode_down` account for `6.98 ms/tok` and single-thread `moe_topk_route` takes `2.13 ms/tok`. Moving `moe_topk_route` from single-thread selection to parallel warp bitonic sort and adding a dedicated tiled `Q8_0` `qmatmul` kernel (`attn_k_matmul_batch` took `32.75 ms` for `batch=32`) are the next highest-ROI optimization targets for Phase 39.
