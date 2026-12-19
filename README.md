# Project Synapse

**A CPU-first, 100% offline, zero-dependency LLM inference engine in C++20.**

Project Synapse is a systems-focused inference engine designed to load local GGUF model files and generate text entirely on the CPU—linking strictly against the C++20 Standard Library and native OS APIs (Win32 / POSIX) with zero third-party runtime dependencies and zero network access.

> **Current Status:** **Milestone M1 Complete (`M1.1`–`M1.5`) — Tier 1 Parity PASSED on Both Models** (`Qwen2.5-0.5B-Instruct FP16`: `max_layer_L2 = 2.81e-5`, `top1 = 7/7`, `max_KL = 3.06e-8`; `SmolLM2-135M-Instruct FP16`: `max_layer_L2 = 5.33e-6`, `top1 = 7/7`, `max_KL = 5.10e-8`). Ready to begin **Milestone M2** (Unicode tables, byte-level BPE tokenizer, sampler & working offline chatbot).

---

## Table of Contents

1. [Goals & Non-Goals](#1-goals--non-goals)
2. [Design Principles](#2-design-principles)
3. [Current Stage & Accomplished Work](#3-current-stage--accomplished-work)
4. [Repository Structure (Current vs. Target)](#4-repository-structure-current-vs-target)
5. [Core Architecture & Memory Design](#5-core-architecture--memory-design)
6. [Build & Test (Current Stage)](#6-build--test-current-stage)
7. [Implementation Roadmap & Step-by-Step Tracker (M0–M6)](#7-implementation-roadmap--step-by-step-tracker-m0m6)
8. [Verification Gates & Benchmarks](#8-verification-gates--benchmarks)
9. [Timeline, Risks & Definition of Done](#9-timeline-risks--definition-of-done)

---

## 1. Goals & Non-Goals

| Goal | Target Definition |
| :--- | :--- |
| **Generic** | Runs any model whose architecture is registered in the engine. One Llama-style graph covers Llama 2/3, Mistral, Qwen2/2.5, SmolLM, and TinyLlama; additional families (Gemma-2, Mixtral, DeepSeek, Mamba) plug into the same architecture registry. |
| **Accurate** | Matches PyTorch FP32 and `llama.cpp` within strict numeric tolerances. Quantized accuracy loss belongs to the model file, not the engine (`BF16`/`Q8_0` for fidelity; `Q4_K`/`Q4_0` for speed). |
| **Fast** | Decode throughput $\ge 75\%$ of `llama.cpp` on matched GGUF files, thread counts, and settings, tracked via effective DRAM bandwidth utilization. |
| **Memory-Efficient** | Weights are memory-mapped read-only and never copied, working memory is preallocated in a 64-byte-aligned arena, the generation loop performs zero heap allocations, and a physical RAM fit check runs at load time. |
| **100% Offline** | Zero internet access, zero third-party C++ runtime libraries, and zero GPU runtime dependency. Python scripts (`PyTorch`, `transformers`, `tokenizers`) are offline development/parity tools only. |

**Explicit Non-Goals:** GPU backends, model training, multi-user serving, vision or audio models.

---

## 2. Design Principles

1. **Correct first, fast second.** Build a simple, verified scalar forward pass before introducing SIMD or threading optimizations.
2. **Debug on tiny models.** Verify early on `SmolLM2-135M` and `Qwen2.5-0.5B` before scaling to `1.5B`–`8B`.
3. **Layered reference testing.** Scalar C++ is verified against PyTorch FP32; SIMD kernels are verified against scalar C++; speculative decoding is verified against plain decode.
4. **Zero heap allocation and zero I/O inside the generation loop.**
5. **Fail loudly.** Unsupported dtypes, architectures, or pre-tokenizer types throw a clear error—never a silent fallback.
6. **Measure before building.** Performance decisions (like layer-skip speculation) are gated by real measurements on the target CPU.
7. **One tensor API, one model path.** No legacy code is maintained alongside the new core once replaced in M1.

---

## 3. Current Stage & Accomplished Work

The project has completed **Milestone M0** and **Milestone M1 (`M1.1`–`M1.5`)** and is ready to begin **Milestone M2**:

- **Completed — Step M0.1 (Build System & Target Split):**
  - Restructured `CMakeLists.txt` to enforce **C++20** (`CMAKE_CXX_STANDARD 20`, extensions off), explicit source lists (no globbing), and `Release` as the default build type on single-config generators.
  - Split the build into three targets: `synapse_core` (static library), `synapse` (CLI executable), and `synapse_tests` (registered with CTest via `enable_testing()` / `add_test()`).
  - Configured strict baseline compiler flags (`-O3 -Wall -Wextra -Wpedantic` on GCC/Clang; `/O2 /W4` on MSVC) with **no `-march=native`** and **no global `/arch:AVX2`**, plus `psapi` linkage on Windows.
  - Isolated per-translation-unit SIMD flags on `src/compute/kernels_avx2.cpp` (`-mavx2 -mfma -mf16c` / `/arch:AVX2`) and `src/compute/kernels_avx512.cpp` (`-mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma` / `/arch:AVX512`), backed by `extern "C"` raw-pointer interfaces in `include/compute/kernels.hpp`.
  - Added a zero-dependency C++ test runner (`tests/test_main.cpp`) verified passing via `ctest`.
- **Completed — Step M0.2 (SIMD Symbol Isolation Check):**
  - Added `tools/check_symbols.py` supporting `nm` (MinGW/GCC/Clang) and `dumpbin` (MSVC) to inspect compiled SIMD object files (`synapse_simd_objs`) in a `POST_BUILD` step on `synapse_core`.
  - Fails the build if any SIMD object exports weak/COMDAT symbols, C++-mangled symbols (`_Z`, `__Z`, `?`, `$_Z`), or non-`synapse_` external symbols, ensuring AVX2/AVX-512 COMDAT code cannot leak across baseline translation units.
- **Completed — Step M0.3 (Logging Gate & 64-Byte Aligned Allocator):**
  - Added `--verbose`-gated `SYNAPSE_LOG(...)` (`include/core/logger.hpp`, `src/core/logger.cpp`) wired through `src/main.cpp` and gated all `src/core/*` diagnostics so zero formatting or console I/O occurs when disabled.
  - Added portable 64-byte aligned allocation helpers (`include/core/aligned_mem.hpp`: `_aligned_malloc`/`_aligned_free` on Windows; 64B-rounded `std::aligned_alloc`/`std::free` on POSIX) with unit tests in `tests/test_main.cpp`.
- **Completed — Step M0.4 (STREAM Bandwidth, `llama.cpp` Baselines & M0 Gate):**
  - Implemented the multi-threaded STREAM micro-benchmark (`Copy`, `Scale`, `Add`, `Triad` on 256 MiB 64B-aligned arrays) and OS process/physical memory reporters in `include/bench/harness.hpp` and `src/bench/harness.cpp`, exposed via `--stream`.
  - Measured host baseline on `Intel Core i5-13420H` (`16,013 MiB` RAM): **STREAM peak = `36.00 GB/s`**.
  - Measured `llama.cpp` (`b13171`, `-t 6 -d 512`): `Qwen2.5-0.5B Q4_K_M` (`tg128 = 41.60 t/s`, `v(4) = 1.49`, `v(5) ≈ 1.71`); `Qwen2.5-1.5B Q4_K_M` (`tg128 = 14.80 t/s`, `v(4) = 1.23`, `v(5) ≈ 1.38`; prompt test `17.3 t/s` plain vs `18.7 t/s` `ngram-simple`, `1.08x`). Recorded full baseline & speculation gate decision in `docs/M0_BASELINE.md` (n-gram default in M5; experimental layer-skip retained for `1.5B+`).
- **Completed — Step M1.1 (`DType`, Block Structs, Zero-Alloc `Tensor` View & `MemoryArena`):**
  - Added `include/core/dtype.hpp` (`FP32`, `BF16`, `FP16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `INT32`) with `static_assert`-checked block structs (`18`, `34`, `144`, `176`, `210`, `292` B) and overflow-/alignment-checked `dtype_row_bytes`.
  - Added `include/core/arena.hpp` & `src/core/arena.cpp` implementing a single 64B-aligned two-region bump arena (persistent + per-step scratch with `checkpoint()`, `restore()`, `reset_step()`, high-water tracking, and move-only RAII).
  - Replaced `include/core/tensor.hpp` & `src/core/tensor.cpp` with a value-type, fixed-rank, non-owning `synapse::Tensor` view (`view`, `slice`, `row`, `byte_offset`, `is_contiguous`, unit inner stride, `[out_features, in_features]` convention) and added `tests/test_arena_tensor.cpp`.
  - Removed the legacy MLP prototype sources/headers (clean break: one `Tensor` API, one model path).
- **Completed — Step M1.2 (Native GGUF v2/v3 Parser & 64-Bit File Mapping):**
  - Added `include/core/gguf.hpp` & `src/core/gguf.cpp` with 64-bit `MappedFile` (Win32 `CreateFileW`/`GetFileSizeEx`/`MapViewOfFile` & POSIX `mmap`, plus `--no-mmap` chunked `aligned_alloc_64` reads and `prefetch()` hint).
  - Implemented bounds-checked GGUF v2/v3 parsing (`std::memcpy` unaligned reads, full KV types, `general.alignment`), reversed `ne[]` → C-order `[out_features, in_features]` tensor binding, strict GGML→`DType` mapping, index-based tied `output.weight` alias, zero-alloc transparent string-view lookup, and `ModelConfig` extraction.
  - Added `tests/test_gguf_loader.cpp` covering valid `mmap`/`--no-mmap` v2/v3 loads, move safety, and malformed/overflow error cases.
- **Completed — Step M1.3 (`ExecParams`, `StateCache`, `ArchRegistry` & Load Fit Check):**
  - Added `include/core/exec_params.hpp` (`std::array<uint64_t, 2> layer_mask`, `KVWritePolicy`, `DraftHeadMode`, `compute_all_logits`).
  - Added `include/core/state_cache.hpp` & `src/core/state_cache.cpp` (flat 64B-aligned `K`/`V` cache in `FP16`/`FP32` with `snapshot()`, `commit()`, `rollback()`, and overflow-safe `estimate_bytes()`).
  - Added `include/core/model.hpp`, `include/core/arch_registry.hpp`/`src/core/arch_registry.cpp` (`llama`, `qwen2`, `mistral`, `smollm`, `tinyllama` builder with strict shape/GQA checks), `include/core/model_manager.hpp`/`src/core/model_manager.cpp` (RAM fit check + suggested context length), and `tests/test_model_state.cpp`.
- **Completed — Step M1.4 (Scalar Ops & Tiled Online-Softmax Attention):**
  - Added `include/core/ops.hpp` & `src/core/ops_scalar.cpp`: `std::bit_cast` IEEE-754 FP16/BF16 conversions, row dequantizers, `embedding`, `matmul` (`FP32`/`FP16`/`BF16`), `rmsnorm`, `layernorm`, `rope` (interleaved, half-split, Llama-3 scaling), `softmax`, `silu`, `gelu`, `add`/`add_bias`, `mul`, `scale`, `transpose_2d`, `concat_last_dim`, `causal_mask`, head-by-head tiled online-softmax GQA attention (`B_c = 64`), and chunked-prefill `forward()`.
- **Completed — Step M1.5 (Tier 1 PyTorch FP32 Parity Gate — PASSED on Both Models):**
  - Added `tools/dump_pytorch_ref.py` (`--from-gguf` exact weight loader + pre-`output_norm` forward hooks + Llama Q/K RoPE permutation), `tools/compare_gguf_hf.py` (GGUF-vs-HF diagnostic), and `tests/test_ops_parity.cpp` (`synapse_tests --parity <model.gguf> <ref.synref>`).
  - **`Qwen2.5-0.5B-Instruct` (`FP16`, `qwen2`, 24 layers, `d_model=896`, GQA `14/2`, `vocab=151,936`, NeoX half-split RoPE, QKV bias, untied head):** `L0 pos0_L2 = 1.60e-6`, `L0 pos1_L2 = 3.41e-6`, **`max_layer_L2 = 2.81e-5`**, **`top1 = 7/7`**, **`max_KL = 3.06e-8`** — **[PASS]**.
  - **`SmolLM2-135M-Instruct` (`FP16`, `llama`, 30 layers, `d_model=576`, GQA `9/3`, `vocab=49,152`, interleaved RoPE, no bias, tied embeddings):** `L0 pos0_L2 = 9.83e-7`, `L0 pos1_L2 = 1.16e-6`, **`max_layer_L2 = 5.33e-6`**, **`top1 = 7/7`**, **`max_KL = 5.10e-8`** — **[PASS]**.
  - *(Also fixed GGUF spec bug caught by the real model load: `attention.head_count` / `attention.head_count_kv` in `src/core/gguf.cpp`.)*

---

## 4. Repository Structure (Current vs. Target)

### Current Layout (As of Milestone M1 Complete)

```text
CMakeLists.txt                  # C++20, 3-target build, per-TU SIMD flags, Win32 psapi, symbol check
docs/
  M0_BASELINE.md                # Host STREAM GB/s, llama.cpp batch/decode/ngram baselines & gate
include/
  bench/
    harness.hpp                 # STREAM bandwidth, process & physical memory stats
  compute/
    kernels.hpp                 # extern "C" raw-pointer kernel declarations
  core/
    aligned_mem.hpp             # Portable aligned_alloc_64 / aligned_free_64
    arch_registry.hpp           # general.architecture -> graph builder registry
    arena.hpp                   # Two-region 64B-aligned MemoryArena
    dtype.hpp                   # DType enum, GGML block structs, static_asserts
    exec_params.hpp             # ExecParams, KVWritePolicy, DraftHeadMode, 128-layer mask
    gguf.hpp                    # GGUF v2/v3 parser + 64-bit MappedFile wrapper
    logger.hpp                  # --verbose-gated SYNAPSE_LOG macro
    model.hpp                   # Shape-parameterized Transformer graph descriptor
    model_manager.hpp           # Lifecycle + load-time physical RAM fit check
    ops.hpp                     # Stateless FP32/FP16/BF16 ops, tiled attention, forward()
    state_cache.hpp             # Flat preallocated KV cache (FP16 / FP32)
    tensor.hpp                  # Fixed-rank zero-alloc non-owning Tensor view
src/
  main.cpp                      # Parses --verbose, --stream, --stream-mb, --threads
  bench/
    harness.cpp                 # STREAM benchmark + Win32/POSIX memory queries
  compute/
    kernels_scalar.cpp          # Baseline scalar stub
    kernels_avx2.cpp            # Per-TU AVX2/FMA/F16C stub
    kernels_avx512.cpp          # Per-TU AVX-512 stub (x86_64)
    kernels_neon.cpp            # ARM64 NEON stub
  core/
    arch_registry.cpp           # Llama-style builder (Llama, Qwen2, Mistral, SmolLM, TinyLlama)
    arena.cpp                   # MemoryArena implementation
    gguf.cpp                    # GGUF parser + Win32/POSIX mapping implementation
    logger.cpp                  # Thread-safe verbose log sink
    model_manager.cpp           # Load/unload + fit check with suggested context length
    ops_scalar.cpp              # Scalar ops + tiled online-softmax attention + forward()
    state_cache.cpp             # StateCache implementation
    tensor.cpp                  # Tensor view implementation
tests/
  test_main.cpp                 # Zero-dependency test runner (+ --parity <gguf> <synref>)
  test_arena_tensor.cpp         # DType, MemoryArena & Tensor view unit tests
  test_gguf_loader.cpp          # GGUF v2/v3 & malformed-input unit tests
  test_model_state.cpp          # ExecParams, StateCache, ArchRegistry & fit-check tests
  test_ops_parity.cpp           # Scalar ops, tiled attention & synthetic/fixture parity tests
tools/
  check_symbols.py              # Post-build SIMD object symbol isolation check
  compare_gguf_hf.py            # Offline GGUF-vs-HF weight & metadata diagnostic
  dump_pytorch_ref.py           # Offline PyTorch FP32 .synref dump exporter (--from-gguf)
```

### Target Layout (Full Engine M0–M6)

```text
CMakeLists.txt
include/
  core/
    aligned_mem.hpp             # aligned_alloc_64 / aligned_free_64
    arena.hpp                   # Two-region 64B-aligned MemoryArena
    dtype.hpp                   # DType enum, block structs, static_asserts
    tensor.hpp                  # Fixed-rank non-owning Tensor view
    gguf.hpp                    # GGUF v2/v3 parser + 64-bit mmap wrapper
    exec_params.hpp             # Per-call execution parameters & layer_mask
    state_cache.hpp             # Flat preallocated KV cache
    ops.hpp                     # Stateless ops + row dequantizers
    arch_registry.hpp           # Architecture name -> graph builder
    model.hpp                   # Shape-parameterized Transformer graph
    model_manager.hpp           # Lifecycle + load-time physical RAM fit check
    unicode_tables.hpp          # Offline Unicode category lookup tables
    tokenizer.hpp               # Byte-level BPE, per-pre splitters, chat templates
    sampler.hpp                 # Greedy argmax, nth_element top-k/top-p, penalties
    inference_engine.hpp        # Chunked prefill, decode & speculative loop
    speculation.hpp             # N-gram drafter, layer-skip drafter, cost model
    logger.hpp                  # --verbose-gated logging (zero hot-loop I/O)
  compute/
    cpu_detect.hpp              # CPUID + _xgetbv / getauxval / sysctlbyname
    thread_pool.hpp             # Persistent C++20 spin-then-park P-core pool
    kernels.hpp                 # Dispatch table of extern "C" raw-pointer kernels
  bench/
    harness.hpp                 # STREAM bandwidth, TTFT, tok/s, RSS metrics
  app/
    CLIApp.hpp                  # Interactive + flag-driven CLI
    output_generator.hpp        # Streaming UTF-8 output
src/
  core/  compute/  bench/  app/  main.cpp
tests/
  test_main.cpp  test_arena_tensor.cpp  test_gguf_loader.cpp  test_ops_parity.cpp
  test_tokenizer.cpp  test_sampler.cpp  test_quant_kernels.cpp
  test_kernel_parity.cpp  test_kv_mock.cpp  test_speculation.cpp
tools/                          # Offline dev scripts only (not shipped/linked)
  gen_unicode_tables.py         # UnicodeData.txt -> unicode_tables.hpp
  dump_pytorch_ref.py           # Per-layer FP32 parity dumps
  check_bpe_parity.py           # Hugging Face tokenizer parity vectors
  check_symbols.py              # Fails build if SIMD objs export C++ or weak symbols
  spike_trace_capture.py        # Optional layer-skip acceptance traces
```

---

## 5. Core Architecture & Memory Design

```text
  GGUF File on Disk (>4 GB safe, 64-bit CreateFileW/MapViewOfFile or mmap)
         │  (zero-copy read-only view; respects general.alignment)
         ▼
  ┌──────────────┐     ┌─────────────────────────────────────────────────┐
  │ ModelManager │────▶│ ArchRegistry -> Shape-Parameterized Model Graph │
  │ + Fit Check  │     │ (Weights: [out_features, in_features], non-own) │
  └──────────────┘     └────────────────────────┬────────────────────────┘
                                                │ ExecParams
                                                ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ InferenceEngine (Chunked Prefill <= 512 | Decode | Speculation)      │
  │  ├─ MemoryArena (64B-aligned: Persistent Region + Scratch Bump)      │
  │  ├─ StateCache  (Flat K/V[layer][max_seq][kv_dim], FP16 / FP32)      │
  │  └─ Compute     (C++20 ThreadPool -> Runtime-Dispatched extern "C")  │
  └──────────────────────────────────────────────────────────────────────┘
```

- **Weights:** Memory-mapped read-only and never copied. Windows uses `CreateFileW`, `GetFileSizeEx`, `CreateFileMappingW`, and `MapViewOfFile` with 64-bit sizes/offsets; POSIX uses `open`, `fstat`, and `mmap` (plus `--no-mmap` aligned buffer mode).
- **Tensors:** Value-type views (`shape[4]`, `strides[4]`, `rank`, `DType`, non-owning `void*`) with zero allocations and unit inner stride enforcement.
- **Arena:** Single 64-byte-aligned block split into a persistent region (sampler buffers, speculation state, per-thread accumulators) and a per-step bump scratch region (`checkpoint()`, `restore()`, `reset_step()`).
- **KV Cache (`StateCache`):** Preallocated flat buffers `2 x layers x kv_dim x context x sizeof(elem)` (`FP16` production, `FP32` parity mode). `snapshot()`, `commit()`, and `rollback()` move only the length marker.
- **Fit Check at Load:** Estimates `weights + KV cache + scratch + arena` against available physical RAM and reports a clear error with a suggested context length if the model does not fit.
- **Chunked Prefill & Streaming Logits:** Prefill runs in chunks of $\le 512$ tokens with head-by-head tiled online-softmax attention (scratch stays $O(1)$ in `kv_len`). The LM head executes only on the final token during normal prefill, and in small row groups during `--perplexity`.
- **SIMD Isolation Rule:** `kernels_avx2.cpp`, `kernels_avx512.cpp`, and `kernels_neon.cpp` expose only `extern "C"` raw-pointer functions with `static`/anonymous-namespace internals so AVX2/AVX-512 COMDAT code never leaks into baseline code.

---

## 6. Build & Test (Current Stage)

**Target Toolchain:** CMake $\ge 3.16$, C++20 compiler (tested on Windows with MSYS2 `g++ 16.2.0` + `Ninja` and `CMake 4.4.3`; MSVC and POSIX GCC/Clang supported by design).

```powershell
# Configure (Release by default for single-config generators)
cmake -B build -G Ninja

# Build synapse_core, synapse, and synapse_tests
cmake --build build

# Run unit tests
ctest --test-dir build --output-on-failure

# Run STREAM memory bandwidth benchmark (256 MiB/array default)
.\build\synapse.exe --stream
```

---

## 7. Implementation Roadmap & Step-by-Step Tracker (M0–M6)

### Milestone M0: Foundation, Measurement & Decisions (~1 week)
*Goal: A building C++20 project, baseline numbers from `llama.cpp`, and data-driven speculation decisions.*

- [x] **Step M0.1 — CMake Build System & 3-Target Split:** Explicit source lists, C++20, Release default, `synapse_core`/`synapse`/`synapse_tests`, Win32 `psapi`, baseline flags without `-march=native`, per-TU SIMD flags, `extern "C"` stubs, and CTest runner.
- [x] **Step M0.2 — SIMD Symbol Isolation Check (`tools/check_symbols.py`):** Run `nm` (MinGW/GCC) or `dumpbin` (MSVC) on SIMD object files and fail the build if any weak, COMDAT, or C++-mangled symbol is exported.
- [x] **Step M0.3 — Logging Gate (`logger.hpp`) & Aligned Allocator (`aligned_mem.hpp`):** `--verbose`-gated `SYNAPSE_LOG()` (zero hot-loop I/O) and portable `aligned_alloc_64` / `aligned_free_64` (`_aligned_malloc` on Windows; 64B-rounded `std::aligned_alloc` on POSIX).
- [x] **Step M0.4 — STREAM Bandwidth & `llama.cpp` Baseline Measurements:** Measure peak DRAM GB/s ($\ge 256\text{ MB}$ Copy/Scale/Add/Triad arrays), build/run local `llama.cpp` for batch sizes $M \in \{1, 2, 4, 8\}$ (`v = time(K+1) / time(1)`), plain decode & n-gram tok/s, and record the speculation gate decision (`v > 2.0` drop layer-skip; `v <= 1.6` keep for M5; `1.6 < v <= 2.0` large models only after n-gram).

### Milestone M1: Correct Forward Pass, Slow Is Fine (~4–6 weeks)
*Goal: Load a local GGUF model and reproduce PyTorch FP32 activations and logits.*

- [x] **Step M1.1 — `DType`, Block Structs, Zero-Alloc `Tensor` View & `MemoryArena`:** Implement `DType` (`FP32`, `BF16`, `FP16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `INT32` with `static_assert(sizeof(...))`), `Tensor` views (`view`, `slice`, `row`, `is_contiguous`), two-region `MemoryArena`, and `test_arena_tensor.cpp`.
- [x] **Step M1.2 — Native GGUF v2/v3 Parser & 64-Bit Mapping (`gguf.hpp`):** Parse metadata/hyperparameters, reverse `ne[]` shapes, alias tied `output.weight`, handle mixed dtypes loudly, respect `general.alignment`, 64-bit `CreateFileW`/`MapViewOfFile` & `mmap` + `--no-mmap`, and `test_gguf_loader.cpp`.
- [x] **Step M1.3 — `ExecParams`, `StateCache`, Architecture Registry & Fit Check:** Lock `ExecParams` (`pos`, `seq_len`, `kv_len`, `std::array<uint64_t, 2> layer_mask`, `kv_write_policy`, `draft_head_mode`, `compute_all_logits`), flat `StateCache`, Llama-style graph builder (covering Llama 2/3, Qwen2/2.5, Mistral, SmolLM, TinyLlama), physical RAM fit check, and removal of the legacy MLP prototype.
- [x] **Step M1.4 — Single-Thread Scalar Ops & Tiled Online-Softmax Attention:** `Embedding` (with `std::bit_cast` FP16/BF16 row dequantizers), `MatMul`, `RMSNorm`, `LayerNorm`, `RoPE` (interleaved, half-split, Llama-3 scaling), `Softmax`, `SiLU`, `GELU`, `Add`, `Mul`, `Scale`, `Transpose`, `Concat`, `CausalMask`, and head-by-head tiled online-softmax GQA attention ($\le 512$ chunked prefill).
- [x] **Step M1.5 — Tier 1 PyTorch FP32 Parity Gate (`dump_pytorch_ref.py` & `test_ops_parity.cpp`):** **PASSED** on `Qwen2.5-0.5B` (`FP16`, `max_layer_L2 = 2.81e-5`, `top1 = 7/7`, `max_KL = 3.06e-8`) and `SmolLM2-135M` (`FP16`, `max_layer_L2 = 5.33e-6`, `top1 = 7/7`, `max_KL = 5.10e-8`).

### Milestone M2: Tokenizer, Sampler & Working Chatbot — v1 Complete (~3–4 weeks)
*Goal: Type text, get text back, fully offline.*

- [ ] **Step M2.1 — Unicode Category Tables (`gen_unicode_tables.py` -> `unicode_tables.hpp`):** Parse current `UnicodeData.txt` into compact offline range tables with Unicode version recorded in the header.
- [ ] **Step M2.2 — Byte-Level BPE, Per-`pre` Splitters & Chat Templates:** Load vocab/merges/`token_type`/special IDs/`tokenizer.ggml.pre` from GGUF, match special tokens first, hand-written splitters per `pre` value (fail loudly on unknown), streaming UTF-8 decode, chat templates (Llama-3, Qwen2.5, SmolLM + raw), and $\ge 1{,}000$ HF parity tests per splitter.
- [ ] **Step M2.3 — Fast Sampler (`sampler.hpp` & `test_sampler.cpp`):** Zero-alloc greedy `argmax`, temperature, `std::nth_element` top-$k$, top-$p$, repetition/frequency/presence penalties, `std::mt19937_64` (`--seed`), and EOS/EOT stopping.
- [ ] **Step M2.4 — Engine Loop, CLI Flags & WikiText-2 Perplexity Gate:** Wire chunked prefill + decode, full CLI flags (`--model`, `--prompt`, `--max-tokens`, `--ctx`, `--temp`, `--top-k`, `--top-p`, `--repeat-penalty`, `--seed`, `--threads`, `--no-mmap`, `--verbose`, `--bench`, `--perplexity`) + interactive chat, and row-grouped `--perplexity` within ~1% of `llama.cpp` on FP16.

### Milestone M3: Quantized Formats (~3–4 weeks)
*Goal: Run compressed GGUF models accurately.*

- [ ] **Step M3.1 — Scalar Row Dequantizers:** Exact reference layouts for `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `FP16`, and `BF16` verified block-for-block against `llama.cpp`.
- [ ] **Step M3.2 — Activation Quantizers & Quantized Dot Kernels:** `quantize_row_q8_0`, `quantize_row_q8_K`, scalar dots (`q4_0 x q8_0`, `q8_0 x q8_0`, `q4_K x q8_K`, `q5_K x q8_K`, `q6_K x q8_K` with explicit 16-element sub-scales), activation reuse across Q/K/V and gate/up, quant-aware fit check, and ~1% WikiText-2 perplexity vs `llama.cpp` on `Q8_0`, `Q4_K_M`, and `Q4_0`.

### Milestone M4: Speed (~4–6 weeks)
*Goal: Sustain $\ge 75\%$ of `llama.cpp` single-token decode throughput.*

- [ ] **Step M4.1 — Persistent C++20 Thread Pool (`thread_pool.hpp`):** Spin-then-park workers using `std::atomic::wait`/`notify_all`, dynamic atomic chunking, and Windows `GetLogicalProcessorInformationEx` P-core pinning (`--threads`, `--no-pin`).
- [ ] **Step M4.2 — CPU Detection (`cpu_detect.hpp`) & Dispatch Table (`kernels.hpp`):** Runtime `CPUID`+`_xgetbv` / `getauxval`/`sysctlbyname` selection.
- [ ] **Step M4.3 — Isolated SIMD Kernels (`kernels_avx2.cpp`, optional AVX-512/NEON) & Tier 2 Parity:** `M=1` GEMV, `M=2..8` skinny batch, `M=9..31` strips of 8, `M>=32` cache-blocked GEMM, vectorized quant/dequant/elementwise/attention loops; Tier 2 parity across $M \in \{1, 2, 4, 8, 16, 64\}$ and `check_symbols.py` check.
- [ ] **Step M4.4 — Full Benchmark Harness (`--bench`) & M4 Exit Gate:** Cold/warm TTFT (with optional `PrefetchVirtualMemory`/`madvise`), separate decode/prefill tok/s, effective DRAM bandwidth utilization, private/shared RSS (`GetProcessMemoryInfo`/`QueryWorkingSetEx`), and $\ge 75\%$ of `llama.cpp` decode tok/s on matched `1B`–`3B` and `7B`–`8B` `Q4` GGUFs.

### Milestone M5: Speculative Decoding (Optional, ~3–5 weeks)
- [ ] **Step M5.1 — Cost Model, Exact Cycle Indexing & Mock KV Test (`test_kv_mock.cpp`):** EMA cost model in single-token decode units, snapshot at `p`, draft `APPEND`, verify `K+1` tokens `[bonus, d_0..d_{K-1}]` with `OVERWRITE_RANGE` `[p, p+K]`, greedy fast-path & stochastic rejection sampling (`rollback(p+i+1)` on mismatch, `commit(p+K+1)` on pass), and exact mock KV slot verification.
- [ ] **Step M5.2 — N-Gram / Prompt-Lookup Drafter (Default):** Longest recent n-gram match from prompt + generated tokens; zero probability buffers in greedy mode; automatic fallback when acceptance drops.
- [ ] **Step M5.3 — Layer-Skip Self-Drafter (Experimental, Gated by M0) & Tier 3 Verification:** Prefill residual ratios `||delta_h_l|| / ||h_l||`, 6–8 arm bandit ($\le 5\%$ exploration, including no-speculation arm), adaptive $K$, optional ~4096-token shortlist draft head + sparse `max(0, p-q)` test, $\ge 99\%$ near-tie greedy match, temp=1.0 $N \ge 5{,}000$ statistical test, and $\ge 1.25\times$ real-GGUF speedup gate (removed if it loses to n-gram).

### Milestone M6: More Architectures (Open-Ended)
- [ ] **Step M6.1:** SentencePiece tokenizer (Unigram/BPE via `tokenizer.ggml.scores` for Llama-2, Mistral, TinyLlama).
- [ ] **Step M6.2:** Gemma-2 (GeGLU, logit softcapping, alternating local/global sliding-window attention, modified RMSNorm).
- [ ] **Step M6.3:** Mixture-of-Experts (Mixtral top-$k$ expert routing).
- [ ] **Step M6.4:** DeepSeek (MLA + MoE) and Mamba (optional; speculation remains Transformer-only unless snapshot-backed).

---

## 8. Verification Gates & Benchmarks

| Milestone | Verification Gate |
| :--- | :--- |
| **M0** | All 3 targets build in Release (`C++20`); `ctest` passes; `check_symbols.py` passes; `v`, `llama.cpp` baselines, STREAM GB/s, and speculation decision documented. |
| **M1 (Tier 1)** | Per-layer normalized L2 error $\le 10^{-4}$; 100% top-1 token match; $\text{KL} < 10^{-5}$ vs. PyTorch FP32 on `Qwen2.5-0.5B` and `SmolLM2-135M`. |
| **M2 (v1)** | 100% token-ID match per pre-tokenizer on $\ge 1{,}000$ HF strings; WikiText-2 perplexity within ~1% of `llama.cpp` (FP16); coherent generation on 3 model families. |
| **M3** | Block-for-block dequantization match vs. `llama.cpp`; `Q8_0`, `Q4_K_M`, and `Q4_0` perplexity within ~1%. |
| **M4 (Tier 2)** | SIMD matches scalar (`abs(a - b) <= 1e-5 + 1e-4 * abs(b)`) for $M \in \{1, 2, 4, 8, 16, 64\}$; symbol check passes; decode $\ge 75\%$ of `llama.cpp` on `1B`–`3B` & `7B`–`8B` `Q4` GGUFs. |
| **M5 (Tier 3)** | Exact `test_kv_mock`; greedy match $\ge 99\%$ (near-ties only); statistical equivalence at temp = 1.0 ($N \ge 5{,}000$); measured end-to-end speedup inside Synapse. |
| **M6** | Each new architecture passes its own PyTorch & tokenizer parity tests. |

---

## 9. Timeline, Risks & Definition of Done

**Estimated Timeline (part-time guide; gates are never skipped):**  
M0 (~1 wk) → M1 (~4–6 wks) → M2 (~3–4 wks, **v1 complete**) → M3 (~3–4 wks) → M4 (~4–6 wks) → M5 (~3–5 wks) → M6 (~2–4 wks per family).

**Key Risks & Mitigations:**
- *CPU speculation cost:* M0 measures real verify cost `v` first; n-gram is default; layer-skip must prove $\ge 1.25\times$ inside Synapse.
- *Floating-point reduction drift:* Tests use combined tolerances and near-tie checks, reserving exact equality for pure bookkeeping (`test_kv_mock`).
- *Quantization & tokenizer edge cases:* Every block format (`Q4_K`, `Q5_K`, `Q6_K`) and pre-tokenizer splitter is tested directly against `llama.cpp` and Hugging Face outputs.
- *Memory pressure:* Zero-copy `mmap`, preallocated KV cache, and load-time fit checks prevent silent OOM or swap thrashing.

**Definition of Done:** Synapse loads any supported-architecture GGUF (`BF16`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`); matches PyTorch and `llama.cpp` within stated tolerances; sustains $\ge 75\%$ of `llama.cpp` decode throughput with zero hot-loop allocations or logging; reports private/shared memory footprint honestly; and fails loudly on unsupported inputs.
