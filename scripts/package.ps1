param(
    [ValidateSet('base', 'cpu', 'nvidia')][string]$Runtime = 'base',
    [string]$Exe = 'target/release/mangascale.exe',
    [string]$OutDir = '.omp/dist',
    [switch]$NoZip
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$ExePath = if ([System.IO.Path]::IsPathRooted($Exe)) { $Exe } else { Join-Path $Repo $Exe }
if (-not (Test-Path $ExePath)) { throw "release executable not found: $ExePath" }
$Stage = Join-Path $Repo (Join-Path $OutDir "MangaScale-$Runtime")
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Path $Stage -Force | Out-Null
Copy-Item $ExePath (Join-Path $Stage 'MangaScale.exe')
Copy-Item (Join-Path $Repo 'LICENSE') $Stage
Copy-Item (Join-Path $Repo 'THIRD-PARTY-NOTICES.md') $Stage
$Compat = Join-Path $Stage 'compat-host'
New-Item -ItemType Directory -Path $Compat -Force | Out-Null
Copy-Item (Join-Path $Repo 'compat-host/gfisr-reference.py') $Compat

# The normal package contains no Python, PyTorch, ONNX Runtime or model
# weights. Those are downloaded or imported separately from Downloads.
# `cpu` and `nvidia` remain explicit Beta ONNX compatibility packages.
if ($Runtime -ne 'base') {
    $RuntimeDir = Join-Path $Stage 'runtime'
    New-Item -ItemType Directory -Path $RuntimeDir -Force | Out-Null
    $SourceRuntime = Join-Path $Repo '.omp/runtime'
    Copy-Item (Join-Path $SourceRuntime 'onnxruntime.dll') $RuntimeDir
    Copy-Item (Join-Path $SourceRuntime 'onnxruntime_providers_shared.dll') $RuntimeDir
    if ($Runtime -eq 'nvidia') {
        Copy-Item (Join-Path $SourceRuntime 'onnxruntime_providers_cuda.dll') $RuntimeDir
        foreach ($folder in 'cuda', 'cudnn') {
            $dest = Join-Path $RuntimeDir $folder
            New-Item -ItemType Directory -Path $dest -Force | Out-Null
            Copy-Item (Join-Path $SourceRuntime "$folder/*.dll") $dest
        }
    }
}

$Files = Get-ChildItem $Stage -Recurse -File
$Installed = ($Files | Measure-Object -Property Length -Sum).Sum
Write-Output ("stage={0}" -f $Stage)
Write-Output ("files={0} installed_bytes={1}" -f $Files.Count, $Installed)
$Files | ForEach-Object {
    $relative = $_.FullName.Substring($Stage.Length + 1)
    Write-Output ("  {0} {1}" -f $_.Length, $relative)
}
if (-not $NoZip) {
    $zip = Join-Path $Repo (Join-Path $OutDir "MangaScale-$Runtime.zip")
    if (Test-Path $zip) { Remove-Item -Force $zip }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $Stage, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $false)
    $zipSize = (Get-Item $zip).Length
    Write-Output ("zip={0} zip_bytes={1}" -f $zip, $zipSize)
}
