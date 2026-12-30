param([int]$Port = 4173)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
. "$PSScriptRoot\scripts\node.ps1"
Invoke-Node 'server.mjs' $Port
