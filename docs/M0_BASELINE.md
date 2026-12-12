# Project Synapse — Milestone M0 Baseline & Speculation Gate Note

**Date:** 2026-12-12  
**`llama.cpp` Reference Build:** `88405c1af (13171)` (`ggml-cpu-alderlake.dll`)

---

## 1. Host Hardware & STREAM DRAM Bandwidth

- **CPU:** 13th Gen Intel Core i5-13420H (8 physical cores / 12 logical processors, hybrid Alder/Raptor Lake)
- **Physical RAM:** 16,013 MiB total (`2,679 MiB` available at STREAM run time)
- **STREAM Benchmark (`.\build\synapse.exe --stream`, 256.00 MiB/array, 768.00 MiB total, 12 threads, 5 iterations):**
  - **Copy:** `36.00 GB/s`
  - **Scale:** `35.63 GB/s`
  - **Add:** `20.24 GB/s`
  - **Triad:** `15.78 GB/s`
  - **Peak Host DRAM Bandwidth:** **`36.00 GB/s`**

---

## 2. `llama.cpp` Baseline Measurements (`-t 6`, `-d 512`)

### A. Verify Cost $v = \text{time}(K+1\text{ tokens}) / \text{time}(1\text{ token})$ & Plain Decode

| Model | Size / Params | `pp1 @ d512` | `pp2 @ d512` ($v$) | `pp4 @ d512` ($v$) | `pp8 @ d512` ($v$) | Interp. $v(5)$ | Plain `tg128 @ d512` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B-Instruct` (`Q4_K_M`) | 462.96 MiB / 630.17 M | 41.89 t/s (23.87 ms) | 77.07 t/s (`1.09`) | 112.49 t/s (`1.49`) | 140.81 t/s (`2.38`) | **~1.71** | **41.60 ± 0.68 t/s** |
| `Qwen2.5-1.5B-Instruct` (`Q4_K_M`) | 1.04 GiB / 1.78 B | 14.94 t/s (66.93 ms) | 26.83 t/s (`1.11`) | 48.57 t/s (`1.23`) | 64.86 t/s (`1.84`) | **~1.38** | **14.80 ± 1.69 t/s** |

*Note:* $v(5)$ is linearly interpolated between `pp4` and `pp8` batch latencies:
- `0.5B`: $35.56 + (56.81 - 35.56) / 4 = 40.87\text{ ms} \Rightarrow v(5) \approx 40.87 / 23.87 = 1.71$.
- `1.5B`: $82.36 + (123.34 - 82.36) / 4 = 92.61\text{ ms} \Rightarrow v(5) \approx 92.61 / 66.93 = 1.38$.

### B. Plain vs. N-Gram Speculation Baseline (`llama-cli.exe`, `-t 6 -n 128 -s 42 --temp 0`)

| Model | Prompt Type | `--spec-type none` | `--spec-type ngram-simple` | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen2.5-1.5B-Instruct` (`Q4_K_M`) | C++ zero-alloc code refactor | `17.3 t/s` (prompt `142.1 t/s`) | `18.7 t/s` (prompt `122.6 t/s`) | **`1.08x`** |

---

## 3. M0 Speculation Gate Decision

Using the M0 decision rule (`v <= 1.6` keep layer-skip in M5; `1.6 < v <= 2.0` large models only after n-gram; `v > 2.0` drop layer-skip):

- On `Qwen2.5-1.5B-Instruct` (`Q4_K_M`), verifying 4 tokens costs only `v(4) = 1.23` and 5 tokens costs `v(5) ≈ 1.38` ($\le 1.6$), because decode is strongly DRAM-bandwidth bound at `36.00 GB/s`.
- On `Qwen2.5-0.5B-Instruct` (`Q4_K_M`), `v(4) = 1.49` and `v(5) ≈ 1.71` (`1.6 < v <= 2.0`).
- **Decision:** Keep **n-gram / prompt-lookup** as the **default** M5 drafter (Step 5.3), and retain **layer-skip self-speculation** as an **experimental M5.4 option** for `1.5B+` models (only kept if it beats n-gram and achieves $\ge 1.25\times$ real-GGUF speedup on $\ge 2$ tasks).

---

## 4. Build & Test Gate Verification

- `cmake -B build -G Ninja && cmake --build build`: builds `synapse_core`, `synapse`, and `synapse_tests` cleanly in Release (`C++20`) with `check_symbols.py` passing on SIMD objects.
- `ctest --test-dir build --output-on-failure`: passes `synapse_unit_tests`.
