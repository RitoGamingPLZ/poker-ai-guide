$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

# Same location as scripts/poker_paths.py. Not %TEMP%, which differs between sessions.
$dataRoot = if ($env:POKER_HOME) { $env:POKER_HOME } else { Join-Path $env:LOCALAPPDATA 'poker-ai-guide' }
$py = Join-Path $dataRoot 'poker-rocm-venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "No training environment at $py. See docs/training.md." }

# Fine-tune on the large multi-deck set; patience stops the run before it over-fits
$defaults = @{
  POKER_DATA = Join-Path $dataRoot 'poker-training\yolo_large\dataset.yaml'
  POKER_RUN = 'large_cards'; POKER_EPOCHS = '40'; POKER_PATIENCE = '8'; POKER_DEGREES = '45'
  POKER_LR0 = '0.001'; POKER_CACHE = 'False'; POKER_WORKERS = '8'
}
# Continue from the previous model when its checkpoint is there; otherwise train_local.py uses the base weights
$previous = Join-Path $dataRoot 'poker-training\runs\local_cards\weights\best.pt'
if (Test-Path $previous) { $defaults.POKER_WEIGHTS = $previous }
foreach ($name in $defaults.Keys) {
  if (-not [Environment]::GetEnvironmentVariable($name)) { Set-Item "env:$name" $defaults[$name] }
}

foreach ($step in 'prepare_dataset', 'prepare_large', 'train_local', 'pack_model', 'benchmark_model') {
  Write-Host "== $step"
  & $py "scripts\$step.py"
  if ($LASTEXITCODE -ne 0) { throw "$step.py failed" }
}
