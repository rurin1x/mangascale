param(
    [string]$Cache = '.omp/dl',
    [string]$Out = '.omp/runtime',
    [switch]$Offline
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
function RepoPath([string]$path) {
    if ([System.IO.Path]::IsPathRooted($path)) { return $path }
    return Join-Path $Repo $path
}
$CacheDir = RepoPath $Cache
$OutDir = RepoPath $Out
New-Item -ItemType Directory -Path $CacheDir -Force | Out-Null

$Packages = @(
    'nvidia-cublas-cu12==12.9.2.10',
    'nvidia-cuda-runtime-cu12==12.9.79',
    'nvidia-cudnn-cu12==9.28.1.4',
    'nvidia-cufft-cu12==11.4.1.4',
    'onnxruntime-gpu==1.23.2'
)
function Find-CachedWheel([string]$pattern) {
    return Get-ChildItem $CacheDir -Recurse -Filter $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
}
function Find-Wheels {
    return @{
        'nvidia_cublas_cu12' = Find-CachedWheel 'nvidia_cublas_cu12-12.9.2.10-*.whl'
        'nvidia_cuda_runtime_cu12' = Find-CachedWheel 'nvidia_cuda_runtime_cu12-12.9.79-*.whl'
        'nvidia_cudnn_cu12' = Find-CachedWheel 'nvidia_cudnn_cu12-9.28.1.4-*.whl'
        'nvidia_cufft_cu12' = Find-CachedWheel 'nvidia_cufft_cu12-11.4.1.4-*.whl'
        'onnxruntime_gpu' = Find-CachedWheel 'onnxruntime_gpu-1.23.2-*.whl'
    }
}
$Wheels = Find-Wheels
$Missing = @($Wheels.Keys | Where-Object { $null -eq $Wheels[$_] })
if ($Missing.Count -gt 0 -and $Offline) {
    throw "missing cached wheels: $($Missing -join ', ')"
}
if ($Missing.Count -gt 0) {
    Write-Output ("downloading into {0}" -f $CacheDir)
    python -m pip download --only-binary=:all: --platform win_amd64 --python-version 3.12 --implementation cp --no-deps --dest $CacheDir @Packages
    if ($LASTEXITCODE -ne 0) { throw 'pip download failed' }
    $Wheels = Find-Wheels
    $Missing = @($Wheels.Keys | Where-Object { $null -eq $Wheels[$_] })
    if ($Missing.Count -gt 0) {
        throw "wheels not found after download: $($Missing -join ', ')"
    }
}

$Stage = Join-Path $Repo '.omp/runtime-fetch-stage'
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Path $Stage -Force | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$CudaDir = Join-Path $Stage 'cuda'
$CudnnDir = Join-Path $Stage 'cudnn'
New-Item -ItemType Directory -Path $CudaDir -Force | Out-Null
New-Item -ItemType Directory -Path $CudnnDir -Force | Out-Null

function Extract-Wheel([string]$wheel, [scriptblock]$select) {
    $zip = [System.IO.Compression.ZipFile]::OpenRead($wheel)
    try {
        foreach ($entry in $zip.Entries) {
            $destination = & $select $entry
            if ($null -eq $destination) { continue }
            $directory = Split-Path -Parent $destination
            New-Item -ItemType Directory -Path $directory -Force | Out-Null
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destination, $true)
        }
    } finally {
        $zip.Dispose()
    }
}

$ort = $Wheels['onnxruntime_gpu'].FullName
Extract-Wheel $ort {
    param($entry)
    switch ($entry.FullName) {
        'onnxruntime/capi/onnxruntime.dll' { return (Join-Path $Stage 'onnxruntime.dll') }
        'onnxruntime/capi/onnxruntime_providers_shared.dll' { return (Join-Path $Stage 'onnxruntime_providers_shared.dll') }
        'onnxruntime/capi/onnxruntime_providers_cuda.dll' { return (Join-Path $Stage 'onnxruntime_providers_cuda.dll') }
        default { return $null }
    }
}
# The packaged set is explicit: wheel bin directories also carry optional
# helper DLLs (cufftw, nvblas) that the runtime probe did not need.
$Cublas = @('cublas64_12.dll', 'cublasLt64_12.dll')
$Cudart = @('cudart64_12.dll')
$Cufft = @('cufft64_11.dll')
$Cudnn = @(
    'cudnn64_9.dll',
    'cudnn_adv64_9.dll',
    'cudnn_cnn64_9.dll',
    'cudnn_engines_precompiled64_9.dll',
    'cudnn_engines_runtime_compiled64_9.dll',
    'cudnn_engines_tensor_ir64_9.dll',
    'cudnn_ext64_9.dll',
    'cudnn_graph64_9.dll',
    'cudnn_heuristic64_9.dll',
    'cudnn_ops64_9.dll'
)
Extract-Wheel $Wheels['nvidia_cublas_cu12'].FullName { param($entry) $name = Split-Path -Leaf $entry.FullName; if ($entry.FullName -like 'nvidia/cublas/bin/*.dll' -and $Cublas -contains $name) { return (Join-Path $CudaDir $name) } }
Extract-Wheel $Wheels['nvidia_cuda_runtime_cu12'].FullName { param($entry) $name = Split-Path -Leaf $entry.FullName; if ($entry.FullName -like 'nvidia/cuda_runtime/bin/*.dll' -and $Cudart -contains $name) { return (Join-Path $CudaDir $name) } }
Extract-Wheel $Wheels['nvidia_cufft_cu12'].FullName { param($entry) $name = Split-Path -Leaf $entry.FullName; if ($entry.FullName -like 'nvidia/cufft/bin/*.dll' -and $Cufft -contains $name) { return (Join-Path $CudaDir $name) } }
Extract-Wheel $Wheels['nvidia_cudnn_cu12'].FullName { param($entry) $name = Split-Path -Leaf $entry.FullName; if ($entry.FullName -like 'nvidia/cudnn/bin/*.dll' -and $Cudnn -contains $name) { return (Join-Path $CudnnDir $name) } }

$Required = @(
    'onnxruntime.dll',
    'onnxruntime_providers_shared.dll',
    'onnxruntime_providers_cuda.dll',
    'cuda/cublas64_12.dll',
    'cuda/cudart64_12.dll',
    'cuda/cufft64_11.dll',
    'cudnn/cudnn64_9.dll'
)
foreach ($relative in $Required) {
    $file = Join-Path $Stage $relative
    if (-not (Test-Path $file)) { throw "runtime extraction missing $relative" }
}
if (Get-ChildItem (Join-Path $Stage 'cudnn') -Filter 'cudnn_engines_precompiled64_9.dll' -ErrorAction SilentlyContinue | Measure-Object | Select-Object -ExpandProperty Count) {
    Write-Output 'cudnn engines included'
}
# Swap by rename, not delete. A process may hold a runtime DLL mapped; a
# recursive delete would then leave a half-removed runtime, while a rename
# either succeeds or leaves the old directory untouched.
$Previous = $OutDir.TrimEnd('\', '/') + '.previous'
if (Test-Path $Previous) { Remove-Item -Recurse -Force $Previous }
if (Test-Path $OutDir) { Move-Item $OutDir $Previous }
try {
    Move-Item $Stage $OutDir
} catch {
    if ((Test-Path $Previous) -and -not (Test-Path $OutDir)) {
        Move-Item $Previous $OutDir
    }
    throw
}
if (Test-Path $Previous) {
    Remove-Item -Recurse -Force $Previous -ErrorAction SilentlyContinue
}
Write-Output ("runtime={0}" -f $OutDir)
Get-ChildItem $OutDir -Recurse -File | Sort-Object FullName | ForEach-Object {
    $relative = $_.FullName.Substring($OutDir.Length + 1)
    $hash = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Output ("  {0} {1} {2}" -f $_.Length, $hash, $relative)
}
