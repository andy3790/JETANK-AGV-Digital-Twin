# Offline unless an explicit Raspberry Pi IP is supplied. The viewer binds loopback.
param(
    [string]$Recordings = $env:JETANK_HANDOFF,
    [string]$Pi,
    [switch]$Offline,
    [ValidateRange(1,65535)][int]$Port = 8095,
    [string]$Three,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
if ($Offline -and $Pi) { throw 'Select either -Offline or -Pi, not both.' }
if (-not $Recordings) { throw 'Pass -Recordings or set JETANK_HANDOFF to the recording directory.' }
$folder = (Resolve-Path -LiteralPath $Recordings).Path
if (-not (Test-Path -LiteralPath (Join-Path $folder 'index.json') -PathType Leaf)) {
    throw 'Missing index.json in the recording directory.'
}
$options = @('--root', $folder, '--port', "$Port")
if ($Pi) { $options += @('--pi', $Pi) }
if ($Three) { $options += @('--three', (Resolve-Path -LiteralPath $Three).Path) }
Push-Location -LiteralPath (Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
try {
    & $Python -B -X utf8 -m agv_system.phase12.pc @options
    if ($LASTEXITCODE -ne 0) { throw "Twin exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
