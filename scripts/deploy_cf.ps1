$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

Write-Host "1/2 Building production bundle in ./dist ..."
if (Get-Command node -ErrorAction SilentlyContinue) {
  node scripts\build_dist.mjs
} elseif ($env:T3_ACP_MCP_NODE -and (Test-Path $env:T3_ACP_MCP_NODE)) {
  $env:ELECTRON_RUN_AS_NODE = '1'
  $log = Join-Path $env:TEMP 'poker_build.log'
  $err = Join-Path $env:TEMP 'poker_build.err'
  $p = Start-Process -FilePath $env:T3_ACP_MCP_NODE -ArgumentList 'scripts\build_dist.mjs' -Wait -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError $err
  if (Test-Path $log) { Get-Content $log }
  if (Test-Path $err) { Get-Content $err }
  Remove-Item $log, $err -ErrorAction SilentlyContinue
  if ($p.ExitCode -ne 0) { exit $p.ExitCode }
} else {
  throw "No Node.js runtime found to run build_dist.mjs."
}

Write-Host "2/2 Deploying to Cloudflare Workers Static Assets (poker.alanchiu.net) ..."
$wslPath = "/mnt/c/Users/alany/workspace/poker-ai-guide"
wsl -d Ubuntu-26.04 -- env PATH=/home/alany/.local/node/bin:/usr/local/bin:/usr/bin:/bin bash -c "cd '$wslPath' && npx --yes wrangler@4 deploy"
