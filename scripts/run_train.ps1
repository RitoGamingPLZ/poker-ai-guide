$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

# Same location as scripts/poker_paths.py. Not %TEMP%, which differs between sessions.
$dataRoot = if ($env:POKER_HOME) { $env:POKER_HOME } else { Join-Path $env:LOCALAPPDATA 'poker-ai-guide' }
$py = Join-Path $dataRoot 'poker-rocm-venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "No training environment at $py. See 'Module 3' in README.md." }

foreach ($step in 'prepare_dataset', 'train_local', 'pack_model', 'benchmark_model') {
  Write-Host "== $step"
  & $py "scripts\$step.py"
  if ($LASTEXITCODE -ne 0) { throw "$step.py failed" }
}
