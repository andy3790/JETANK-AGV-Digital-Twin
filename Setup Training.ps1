$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project Python environment.' }
}
& ./.venv/Scripts/python.exe -m pip install --disable-pip-version-check -r requirements/train-cu128.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& ./.venv/Scripts/python.exe -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
@'
import torch, torchvision
print("Torch", torch.__version__, "TorchVision", torchvision.__version__)
print("CUDA", torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
'@ | & ./.venv/Scripts/python.exe -
if ($LASTEXITCODE -ne 0) { throw 'Torch environment verification failed.' }
