param(
  [int]$Port = 4173
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (Get-Command node -ErrorAction SilentlyContinue) {
  Write-Host "Starting server with node..."
  node "$root\server.mjs" $Port
} elseif ($env:T3_ACP_MCP_NODE -and (Test-Path $env:T3_ACP_MCP_NODE)) {
  Write-Host "Starting server with T3 bundled Node runtime..."
  $env:ELECTRON_RUN_AS_NODE = '1'
  & $env:T3_ACP_MCP_NODE "$root\server.mjs" $Port
} elseif (Test-Path "$env:USERPROFILE\.local\bin\python3.12.exe") {
  Write-Host "Starting fallback server with python3.12..."
  & "$env:USERPROFILE\.local\bin\python3.12.exe" -m http.server $Port --bind 0.0.0.0
} else {
  throw "No Node.js or Python runtime found to serve the app."
}
