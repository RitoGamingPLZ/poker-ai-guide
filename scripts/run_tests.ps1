$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

if (Get-Command node -ErrorAction SilentlyContinue) {
  node tests\verify_logic.mjs
} elseif ($env:T3_ACP_MCP_NODE -and (Test-Path $env:T3_ACP_MCP_NODE)) {
  $env:ELECTRON_RUN_AS_NODE = '1'
  $log = Join-Path $env:TEMP 'poker_verify.log'
  $err = Join-Path $env:TEMP 'poker_verify.err'
  $p = Start-Process -FilePath $env:T3_ACP_MCP_NODE -ArgumentList 'tests\verify_logic.mjs' -Wait -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError $err
  if (Test-Path $log) { Get-Content $log }
  if (Test-Path $err) { Get-Content $err }
  Remove-Item $log, $err -ErrorAction SilentlyContinue
  if ($p.ExitCode -ne 0) { exit $p.ExitCode }
} else {
  throw "No Node.js runtime found to execute verify_logic.mjs."
}
