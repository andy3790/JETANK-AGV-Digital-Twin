param([ValidateSet('cpu','cuda','sim')][string]$Profile = 'cpu')
$ErrorActionPreference = 'Stop'
$teamRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $teamRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11/3.12 is required.' }
}
if ($Profile -eq 'cuda') {
    & .venv/Scripts/python.exe -m pip install -r requirements-train-cu128.lock.txt
} elseif ($Profile -eq 'sim') {
    & .venv/Scripts/python.exe -m pip install -r virtual_track/requirements-sim.txt
} else {
    & .venv/Scripts/python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'CPU Torch installation failed.' }
    & .venv/Scripts/python.exe -m pip install -r mobilenetv2_tools/requirements-pc.txt
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& .venv/Scripts/python.exe -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency conflict.' }
& .venv/Scripts/python.exe team_tools/launch_notebook.py --setup-only
if ($LASTEXITCODE -ne 0) { throw 'Jupyter setup failed.' }
Write-Host 'Ready. Run team_tools/Start Here.cmd. Blender is installed separately.'
