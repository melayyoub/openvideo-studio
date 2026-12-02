$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
try {
    $running=Invoke-WebRequest 'http://127.0.0.1:8188/' -TimeoutSec 2
    if ($running.Headers['Content-Security-Policy']) {
        Write-Output 'ComfyUI is already running with its offline policy. Reusing it.'
        exit 0
    }
    throw 'ComfyUI is already running without offline mode on port 8188 (http://127.0.0.1:8188). Close that instance and run npm run wstart:cuda again.'
} catch {
    if ($_.Exception.Message -like 'ComfyUI is already running*') { throw }
}
$extra = $env:OVS_COMFYUI_ARGS
if (-not $extra) { $extra = $env:CUSTOM_WAN_COMFYUI_ARGS }
if ($extra -notmatch '(^|\s)--offline(\s|$)') { $extra = ($extra + ' --offline').Trim() }
$env:OVS_COMFYUI_ARGS = $extra
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PIP_NO_INDEX = '1'
$env:UV_OFFLINE = '1'
$env:HTTP_PROXY = 'http://127.0.0.1:9'
$env:HTTPS_PROXY = $env:HTTP_PROXY
$env:ALL_PROXY = $env:HTTP_PROXY
$env:NO_PROXY = 'localhost,127.0.0.1,::1'
& (Join-Path $projectRoot 'ComfyUI/.venv/Scripts/python.exe') wan2_cli.py start --path . --device gpu --port 8188
exit $LASTEXITCODE
