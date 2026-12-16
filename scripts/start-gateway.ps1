# npm run wstart: start the MultiAIUI gateway (port 8188, AMD and NVIDIA workers) when it is installed.
# Without it, start one ComfyUI with the auto-detected device, as before.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$gateway = $env:MULTIAIUI_HOME
if (-not $gateway) { $gateway = Join-Path (Split-Path -Parent $projectRoot) 'MultiComfyUI' }
$launcher = Join-Path $gateway 'wstart.cmd'
if (Test-Path -LiteralPath $launcher) {
    Write-Output "Starting the MultiAIUI gateway from $gateway"
    Set-Location -LiteralPath $gateway
    & $launcher @args
    exit $LASTEXITCODE
}
Write-Output 'MultiAIUI is not installed next to this project (set MULTIAIUI_HOME to its folder). Starting one ComfyUI instead.'
Set-Location -LiteralPath $projectRoot
& (Join-Path $projectRoot 'ComfyUI\.venv\Scripts\python.exe') wan2_cli.py start --path . @args
exit $LASTEXITCODE
