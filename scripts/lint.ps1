# ruff + mypy (backend), eslint + tsc (frontend)
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$fail = 0
Push-Location (Join-Path $root "backend")
& $py -m ruff check . ; if ($LASTEXITCODE -ne 0) { $fail = 1 }
& $py -m ruff format --check . ; if ($LASTEXITCODE -ne 0) { $fail = 1 }
& $py -m mypy app ; if ($LASTEXITCODE -ne 0) { $fail = 1 }
Pop-Location
Push-Location (Join-Path $root "frontend")
npm run lint ; if ($LASTEXITCODE -ne 0) { $fail = 1 }
npm run typecheck ; if ($LASTEXITCODE -ne 0) { $fail = 1 }
Pop-Location
exit $fail
