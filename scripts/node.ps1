# Dot-source this, then: Invoke-Node script.mjs arg1 ...
# Uses Node from PATH, or the runtime inside T3 Code when Node is not installed.
function Invoke-Node {
  $node = (Get-Command node -ErrorAction SilentlyContinue).Source
  if ($node) {
    & $node @args
    if ($LASTEXITCODE -ne 0) { throw "$($args[0]) failed (exit $LASTEXITCODE)" }
    return
  }
  $t3 = @($env:T3_ACP_MCP_NODE) + @(Get-ChildItem "$env:LOCALAPPDATA\Programs\t3code\T3 Code*.exe" -ErrorAction SilentlyContinue | ForEach-Object FullName) |
    Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
  if (-not $t3) { throw 'Node.js was not found. Install it from https://nodejs.org and open a new terminal.' }
  $env:ELECTRON_RUN_AS_NODE = '1'
  try {
    $quoted = $args | ForEach-Object { '"' + $_ + '"' }
    $p = Start-Process -FilePath $t3 -ArgumentList $quoted -Wait -PassThru -NoNewWindow
    if ($p.ExitCode -ne 0) { throw "$($args[0]) failed (exit $($p.ExitCode))" }
  } finally { Remove-Item Env:ELECTRON_RUN_AS_NODE }
}
