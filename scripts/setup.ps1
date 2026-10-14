# SatQuery AI - one-time setup (Windows PowerShell)
# Usage: .\scripts\setup.ps1            (lite: core deps only; models are downloaded separately)
#        .\scripts\setup.ps1 -WithML    (also installs torch/transformers/ultralytics)
param([switch]$WithML)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment (.venv) ..."
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { python -m venv .venv }
}
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
Push-Location backend
if ($WithML) {
    Write-Host "Installing CPU PyTorch + ML stack (large download) ..."
    & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    & $py -m pip install -e ".[dev,ml]"
} else {
    & $py -m pip install -e ".[dev]"
}
Pop-Location

if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env" }

Push-Location frontend
npm install
Pop-Location

Write-Host ""
Write-Host "Setup done. Next steps:"
Write-Host "  1. Install Ollama from https://ollama.com/download and run:  ollama pull qwen2.5:3b"
Write-Host "  2. Download pretrained models (needs internet once):  .\scripts\download_models.ps1"
Write-Host "  3. Start everything:  .\scripts\dev.ps1"
