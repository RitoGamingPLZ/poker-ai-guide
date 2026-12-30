$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
. "$PSScriptRoot\node.ps1"

Write-Host "Building $root\dist"
Invoke-Node 'scripts/build_dist.mjs'

# Deploy this checkout, wherever it is, not a fixed folder
$wslRoot = (wsl -d Ubuntu-26.04 -- wslpath -a ($root -replace '\\', '/')).Trim()
wsl -d Ubuntu-26.04 --cd $wslRoot -- env PATH=/home/alany/.local/node/bin:/usr/local/bin:/usr/bin:/bin npx --yes wrangler@4 deploy
if ($LASTEXITCODE -ne 0) { throw "wrangler deploy failed (exit $LASTEXITCODE)" }
