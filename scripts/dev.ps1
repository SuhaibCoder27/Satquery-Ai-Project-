# Start backend (port 8000) and frontend (port 5173) together. Ctrl+C stops both.
param([switch]$Demo)
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if ($Demo) { $env:SATQUERY_DEMO_MODE = "true" }

$backend = Start-Process -FilePath $py -WorkingDirectory (Join-Path $root "backend") `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000" `
    -PassThru -NoNewWindow
try {
    Push-Location (Join-Path $root "frontend")
    npm run dev
} finally {
    Pop-Location
    if ($backend -and -not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
}
