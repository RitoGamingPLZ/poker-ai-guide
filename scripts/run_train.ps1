$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

$py = Join-Path $env:TEMP 'poker-rocm-venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
  $py = Join-Path $env:TEMP 'poker-export-venv\Scripts\python.exe'
}
if (-not (Test-Path $py)) {
  $py = Join-Path $env:USERPROFILE '.local\bin\python3.12.exe'
}

Write-Host "Using Python: $py"
Write-Host "1/3 Preparing dataset in %TEMP%\poker-training ..."
& $py scripts\prepare_dataset.py
if ($LASTEXITCODE -ne 0) { throw "prepare_dataset.py failed" }

Write-Host "2/3 Training YOLO11n locally ..."
& $py scripts\train_local.py
if ($LASTEXITCODE -ne 0) { throw "train_local.py failed" }

Write-Host "3/3 Packing ONNX model and updating metrics ..."
& $py scripts\pack_model.py
if ($LASTEXITCODE -ne 0) { throw "pack_model.py failed" }
