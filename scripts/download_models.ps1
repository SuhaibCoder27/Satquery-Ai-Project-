# Download pretrained weights once (internet needed). After this the app runs fully offline.
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
Push-Location (Join-Path $root "backend")
& $py -m app.scripts.download_models @args
Pop-Location
