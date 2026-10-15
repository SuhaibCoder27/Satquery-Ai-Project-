# Prepare demo sample images (see scripts/prepare_demo.py --help).
# Examples:
#   .\scripts\prepare_demo.ps1 --status
#   .\scripts\prepare_demo.ps1 --sources data\samples\sources.json
#   .\scripts\prepare_demo.ps1 --synthetic
$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $root ".venv\Scripts\python.exe") (Join-Path $root "scripts\prepare_demo.py") @args
