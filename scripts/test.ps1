# Run backend tests + frontend type-check/tests.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
Push-Location (Join-Path $root "backend")
& $py -m pytest
$rc = $LASTEXITCODE
Pop-Location
if ($rc -ne 0) { exit $rc }
Push-Location (Join-Path $root "frontend")
npm run typecheck
$rc = $LASTEXITCODE
Pop-Location
exit $rc
