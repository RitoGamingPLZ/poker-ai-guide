$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "Building custom minimal ONNX Runtime Web v1.21.0 WASM into vendor/ort/min-v1/..."
docker run --rm -v ort-wasm-v121-work:/work -v "${root}:/repo" ubuntu:24.04 bash -c "sed -i 's/\r$//' /repo/scripts/build_minimal_ort.sh && bash /repo/scripts/build_minimal_ort.sh"
if ($LASTEXITCODE -ne 0) { throw "build_minimal_ort failed (exit $LASTEXITCODE)" }
