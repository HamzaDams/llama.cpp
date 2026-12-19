# RTX 2080 Ti (Turing `sm_75`) Build & Optimization Guide

Target hardware:
- **GPU**: NVIDIA GeForce RTX 2080 Ti — Turing `sm_75`, 68 SMs, 11 GB GDDR6 (616 GB/s), 64 KB shared memory/SM, 1024 max threads/SM, FP16/INT8 Tensor Cores.
- **CPU**: Intel Core i9-9900K (AVX2 / FMA / F16C), 16 GB DDR4.
- **OS**: Windows x64.

## What upstream `llama.cpp` already does well on `sm_75`
1. **`MMVQ_PARAMETERS_TURING` (`mmvq.cu`)**: dedicated warp-count table for Turing single-token decode (2 warps/block for `Q2_K`..`Q6_K`, 4 warps/block for `Q4_0`/`IQ*`, 4 warps for `ncols_dst=2..4`).
2. **Turing Tensor Core MMQ (`mmq.cu`)**: `turing_mma_available(cc)` automatically selects quantized MMA kernels over cuBLAS for `Q4_K`, `IQ2_XXS`, `IQ4_XS`, etc.
3. **Few-row MMQ (`mmq-few.cu`)**: accelerated small-batch verification (ideal for speculative decoding).
4. **Gated Delta Net (`gated_delta_net.cu`)**: 4 columns per warp (`gdn_cols_per_warp`) with dynamic CTA shrinking based on SM count (68 SMs) for Qwen 3.5 (24/32 GDN layers) and Qwen 4 (30/40 GDN layers).
5. **FlashAttention (`fattn-mma-f16.cuh`, `fattn-vec.cuh`)**: Turing MMA tile caps (`ncols1*ncols2 <= 32`), `KV_max` causal trimming, and quantized KV cache (`q8_0`, `q4_0`).

## What the `rtx2080ti-sm75` branch adds
- **`GGML_CUDA_SM75_OPT=ON`** (`ggml/CMakeLists.txt`, `ggml/src/ggml-cuda/CMakeLists.txt`): adds `-O3 --extra-device-vectorization -Xptxas=-O3` to NVCC alongside `-use_fast_math`.
- **Single-arch native SASS (`-DCMAKE_CUDA_ARCHITECTURES=75`)**: compiles strictly for `sm_75` (faster builds, smaller binary, exact Turing scheduling).
- **Single-GPU & host tuning**: `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_FORCE_MMQ=ON`, `GGML_CUDA_NO_PEER_COPY=ON`, `GGML_CUDA_NCCL=OFF`, `GGML_NATIVE=ON` (AVX2/FMA for i9-9900K & Qwen 4 N-gram CPU/SSD offload), `GGML_LTO=ON`.
- **Focused FlashAttention quants**: `q4_0-q4_0;q8_0-q8_0;f16-f16;q8_0-q4_0` (covers symmetric and asymmetric `q8_0/q4_0` KV caches without compiling unused `bf16`/`fp8` Turing-unsupported instances).
- **Ready-to-run build tooling**: `CMakeUserPresets.json` (`rtx2080ti-sm75` preset) and `build-rtx2080ti.ps1`.

## Quick Build (Windows PowerShell)
```powershell
git clone -b rtx2080ti-sm75 https://github.com/HamzaDams/llama.cpp.git
cd llama.cpp
.\build-rtx2080ti.ps1
```
Or manually with CMake + Ninja (from an x64 Native Tools Command Prompt for VS):
```powershell
cmake --preset rtx2080ti-sm75
cmake --build --preset rtx2080ti-sm75 -j
```
