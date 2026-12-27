[CmdletBinding(SupportsShouldProcess = $true)]
param(
  [ValidateRange(1, 3650)]
  [int] $OlderThanDays = 10
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repositoryRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$comfyRoot = Join-Path $repositoryRoot 'ComfyUI'
$cutoff = (Get-Date).AddDays(-$OlderThanDays)
$modelCutoff = (Get-Date).AddDays(-30)
$script:removedCount = 0
$script:previewCount = 0
$script:removedModelCount = 0
$script:previewModelCount = 0

function Remove-ProjectPath {
  [CmdletBinding(SupportsShouldProcess = $true)]
  param(
    [Parameter(Mandatory = $true)] [string] $Path,
    [ValidateSet('generated', 'model')]
    [string] $Category = 'generated',
    [switch] $PreviewOnly
  )

  $fullPath = [IO.Path]::GetFullPath($Path)
  $rootPrefix = $repositoryRoot.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
  if (-not $fullPath.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to remove a path outside the project: $fullPath"
  }

  if (Test-Path -LiteralPath $fullPath) {
    $attributes = [IO.File]::GetAttributes($fullPath)
    $isReparsePoint = ($attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0
    $isDirectory = ($attributes -band [IO.FileAttributes]::Directory) -ne 0
    if ($isReparsePoint -and $isDirectory) { return }
    if ($PreviewOnly) {
      $script:previewCount++
      if ($Category -eq 'model') { $script:previewModelCount++ }
      return
    }
    if ($PSCmdlet.ShouldProcess($fullPath, 'Remove generated project data')) {
      if ($isReparsePoint) {
        Remove-Item -LiteralPath $fullPath -Force
      }
      else {
        Remove-Item -LiteralPath $fullPath -Recurse -Force
      }
      $script:removedCount++
      if ($Category -eq 'model') { $script:removedModelCount++ }
    }
  }
}

# Clear standard Python/tool caches throughout the checkout. Model and download
# caches are collected separately and use the 30-day file retention rule below.
$cacheNames = @('__pycache__', '.pytest_cache', '.ruff_cache', '.mypy_cache')
$excludedDirectoryNames = @('.git', '.archive')
$cacheDirectories = [Collections.Generic.List[string]]::new()
$modelDirectories = [Collections.Generic.List[string]]::new()
$comfyModelsRoot = [IO.Path]::GetFullPath((Join-Path $comfyRoot 'models'))
$hfCacheRoot = [IO.Path]::GetFullPath((Join-Path $repositoryRoot 'hf_cache'))
foreach ($knownModelRoot in @($comfyModelsRoot, $hfCacheRoot)) {
  if (Test-Path -LiteralPath $knownModelRoot -PathType Container) { $modelDirectories.Add($knownModelRoot) }
}
$directoriesToScan = [Collections.Generic.Stack[string]]::new()
$directoriesToScan.Push($repositoryRoot)
while ($directoriesToScan.Count -gt 0) {
  $scanPath = $directoriesToScan.Pop()
  try { $childDirectories = [IO.Directory]::EnumerateDirectories($scanPath) }
  catch { continue }
  foreach ($childPath in $childDirectories) {
    try {
      if (([IO.File]::GetAttributes($childPath) -band [IO.FileAttributes]::ReparsePoint) -ne 0) { continue }
    }
    catch { continue }
    $childName = [IO.Path]::GetFileName($childPath)
    if ($excludedDirectoryNames -contains $childName) { continue }
    if ($childName -eq '.cache') {
      $modelDirectories.Add($childPath)
      continue
    }
    if ($childPath.Equals($hfCacheRoot, [StringComparison]::OrdinalIgnoreCase)) { continue }
    if ($childName -eq 'models' -and $childPath.Equals($comfyModelsRoot, [StringComparison]::OrdinalIgnoreCase)) { continue }
    if ($cacheNames -contains $childName) {
      $cacheDirectories.Add($childPath)
      continue
    }
    # npm's installed packages are preserved; its generated cache is known.
    if ($childName -eq 'node_modules') {
      $npmCache = Join-Path $childPath '.cache'
      if (Test-Path -LiteralPath $npmCache -PathType Container) { $cacheDirectories.Add($npmCache) }
      continue
    }
    $directoriesToScan.Push($childPath)
  }
}
foreach ($cacheDirectory in $cacheDirectories) {
  Remove-ProjectPath -Path $cacheDirectory -PreviewOnly:$WhatIfPreference
}

# Keep model and download-cache files touched in the last 30 days. Model roots
# include ComfyUI model folders, the project Hugging Face cache, and local
# custom-node caches. Only files are removed; folder structure is retained.
# Weights that custom nodes need on disk are kept: the workers run offline and
# cannot download them again.
$keptModelFiles = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$nodeAssets = Get-Content -Raw -LiteralPath (Join-Path $repositoryRoot 'config\node-assets.json') | ConvertFrom-Json
foreach ($asset in $nodeAssets.assets) {
  [void] $keptModelFiles.Add([IO.Path]::GetFullPath((Join-Path $comfyModelsRoot $asset.path)))
}
foreach ($modelDirectory in $modelDirectories) {
  $modelScan = [Collections.Generic.Stack[string]]::new()
  $modelScan.Push($modelDirectory)
  while ($modelScan.Count -gt 0) {
    $scanPath = $modelScan.Pop()
    try { $filesInDirectory = [IO.Directory]::EnumerateFiles($scanPath) }
    catch { continue }
    foreach ($filePath in $filesInDirectory) {
      try { $isOldModelFile = [IO.File]::GetLastWriteTime($filePath) -lt $modelCutoff }
      catch { continue }
      if ($isOldModelFile -and -not $keptModelFiles.Contains($filePath)) {
        Remove-ProjectPath -Path $filePath -Category model -PreviewOnly:$WhatIfPreference
      }
    }
    try { $childDirectories = [IO.Directory]::EnumerateDirectories($scanPath) }
    catch { continue }
    foreach ($childPath in $childDirectories) {
      try {
        if (([IO.File]::GetAttributes($childPath) -band [IO.FileAttributes]::ReparsePoint) -eq 0) {
          $modelScan.Push($childPath)
        }
      }
      catch { continue }
    }
  }
}

# Clear known transient working directories, while retaining their folders.
$temporaryDirectories = @(
  (Join-Path $repositoryRoot '.test-tmp'),
  (Join-Path $comfyRoot 'temp')
)
foreach ($temporaryDirectory in $temporaryDirectories) {
  if (Test-Path -LiteralPath $temporaryDirectory -PathType Container) {
    Get-ChildItem -LiteralPath $temporaryDirectory -Force | ForEach-Object {
      Remove-ProjectPath -Path $_.FullName -PreviewOnly:$WhatIfPreference
    }
  }
}

# Inputs and generated outputs may be valuable. Remove only files untouched for
# the selected age threshold; recent files and the directories themselves stay.
foreach ($dataDirectoryName in @('input', 'output')) {
  $dataDirectory = Join-Path $comfyRoot $dataDirectoryName
  if (Test-Path -LiteralPath $dataDirectory -PathType Container) {
    Get-ChildItem -LiteralPath $dataDirectory -File -Force -Recurse -ErrorAction SilentlyContinue |
      Where-Object LastWriteTime -lt $cutoff |
      ForEach-Object { Remove-ProjectPath -Path $_.FullName -PreviewOnly:$WhatIfPreference }
  }
}

$npmExecutable = if ([Runtime.InteropServices.RuntimeInformation]::IsOSPlatform(
  [Runtime.InteropServices.OSPlatform]::Windows
)) { 'npm.cmd' } else { 'npm' }
if ($PSCmdlet.ShouldProcess((Join-Path $repositoryRoot 'node_modules'), 'Prune npm packages not declared by package.json')) {
  & $npmExecutable prune --ignore-scripts --no-audit --no-fund
  if ($LASTEXITCODE -ne 0) {
    throw "npm prune failed with exit code $LASTEXITCODE."
  }
}

if ($WhatIfPreference) {
  Write-Output "Cleanup preview complete: $script:previewCount generated paths would be removed, including $script:previewModelCount model files older than 30 days, plus undeclared npm packages. Input/output files must be older than $OlderThanDays days."
}
else {
  Write-Output "Cleanup complete: removed $script:removedCount generated paths, including $script:removedModelCount model files older than 30 days, and pruned undeclared npm packages. Input/output files must be older than $OlderThanDays days."
}
