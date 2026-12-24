param(
    [Nullable[int]]$Count = $null,
    [Nullable[int]]$Seed = $null,
    [string]$Plan = 'mobilenetv2_tools/workflows/collect_pilot.json',
    [string]$Output = '',
    [switch]$NoOpen
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$collectorPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $collectorPython)) {
    throw 'Project Python is missing. Run Setup Training.ps1 first.'
}
$collectorArgs = @('-B', '-u', 'mobilenetv2_tools/workflow.py', 'collect', '--plan', [IO.Path]::GetFullPath($Plan))
if ($null -ne $Count) { $collectorArgs += @('--count', $Count.ToString()) }
if ($null -ne $Seed) { $collectorArgs += @('--seed', $Seed.ToString()) }
if ($Output) { $collectorArgs += @('--output', [IO.Path]::GetFullPath($Output)) }
Write-Host 'Collecting RGB, automatic labels and train/validation/test splits. Blender runs in the background.'
& $collectorPython @collectorArgs
if ($LASTEXITCODE -ne 0) { throw 'Collection failed. Existing data were preserved; inspect the printed error and run log.' }
$collectorPointer = Get-Content -LiteralPath 'mobilenetv2_tools/data/latest_collection.json' -Raw | ConvertFrom-Json
$collectorGallery = [IO.Path]::GetFullPath((Join-Path (Join-Path $PSScriptRoot 'mobilenetv2_tools') $collectorPointer.gallery))
Write-Host ('Automatic label report: ' + $collectorGallery)
if (-not $collectorPointer.training_allowed) { Write-Host 'Labels were generated. Full training is blocked by the dataset readiness checks; see the report.' -ForegroundColor Yellow }
if (-not $NoOpen) { Invoke-Item -LiteralPath $collectorGallery }
