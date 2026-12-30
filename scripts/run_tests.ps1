$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
. "$PSScriptRoot\node.ps1"
Invoke-Node 'tests/verify_logic.mjs'
