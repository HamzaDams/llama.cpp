#Requires -Version 5.1
<#
.SYNOPSIS
    Build llama.cpp optimized for NVIDIA RTX 2080 Ti (Turing sm_75) on Windows x64.
.DESCRIPTION
    Locates Visual Studio Build Tools, verifies CMake/CUDA/Ninja, configures with
    single-arch sm_75 + Turing NVCC tuning + FlashAttention (q8_0/q4_0/f16) + CUDA Graphs,
    and builds llama-server.exe, llama-bench.exe, and llama-cli.exe.
#>
param(
    [string]$BuildDir = "build-rtx2080ti",
    [int]$Jobs = [Environment]::ProcessorCount
)

$ErrorActionPreference = "Stop"

# 1. Import Visual Studio x64 environment if cl.exe is not already in PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "Visual Studio Build Tools not found (vswhere.exe missing). Install VS 2022 Build Tools with C++ workload."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "No Visual Studio installation with C++ x64 build tools found."
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    Write-Host "Loading MSVC x64 environment from $vcvars ..." -ForegroundColor Cyan
    $envDump = cmd /c "`"$vcvars`" >nul && set"
    foreach ($line in $envDump) {
        if ($line -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

# 2. Verify toolchain
foreach ($tool in @("cmake", "nvcc")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' not found in PATH."
    }
}
$hasNinja = [bool](Get-Command ninja -ErrorAction SilentlyContinue)

Write-Host "CUDA compiler:" -ForegroundColor Green
& nvcc --version | Select-String "release"

# 3. Configure
$cmakeArgs = @(
    "-S", ".",
    "-B", $BuildDir,
    "-DGGML_CUDA=ON",
    "-DCMAKE_CUDA_ARCHITECTURES=75",
    "-DGGML_CUDA_SM75_OPT=ON",
    "-DGGML_CUDA_GRAPHS=ON",
    "-DGGML_CUDA_FORCE_MMQ=ON",
    "-DGGML_CUDA_FA=ON",
    "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;q8_0-q4_0",
    "-DGGML_CUDA_NO_PEER_COPY=ON",
    "-DGGML_CUDA_NCCL=OFF",
    "-DGGML_NATIVE=ON",
    "-DGGML_LTO=ON",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF"
)

if ($hasNinja) {
    $cmakeArgs = @("-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release") + $cmakeArgs
} else {
    Write-Host "Ninja not found; falling back to Visual Studio generator." -ForegroundColor Yellow
}

Write-Host "Configuring CMake for RTX 2080 Ti (sm_75)..." -ForegroundColor Cyan
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }

# 4. Build
Write-Host "Building llama-server, llama-bench, llama-cli with $Jobs parallel jobs..." -ForegroundColor Cyan
$buildArgs = @("--build", $BuildDir, "--config", "Release", "--target", "llama-server", "llama-bench", "llama-cli", "-j", "$Jobs")
& cmake @buildArgs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed." }

Write-Host ""
Write-Host "Build succeeded! Binaries are in $BuildDir\bin (or $BuildDir\bin\Release)." -ForegroundColor Green
Write-Host "Quick benchmark example:" -ForegroundColor Cyan
Write-Host "  .\$BuildDir\bin\llama-bench.exe -m <model.gguf> -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128"
