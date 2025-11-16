param(
  [switch]$SkipInstall
)

# Paths
$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
$codeDir = Join-Path $root 'code'

Write-Host "Project root: $root"
Write-Host "Code folder: $codeDir"

if (-not $SkipInstall) {
  Write-Host "\n==> Installing dependencies in $codeDir (uses --legacy-peer-deps)"
  Push-Location $codeDir
  npm install --legacy-peer-deps
  if ($LASTEXITCODE -ne 0) {
    Write-Host "npm install failed with exit code $LASTEXITCODE" -ForegroundColor Red
    Pop-Location
    exit $LASTEXITCODE
  }
  Pop-Location
}

# Start WebSocket server in a new PowerShell window
$wsCommand = "`$Env:WS_PORT=8080; cd '$codeDir'; node server/websocket-server.js"
Write-Host "\n==> Starting WebSocket server (port 8080) in a new window..."
Start-Process -FilePath pwsh -ArgumentList '-NoExit','-Command',$wsCommand -WindowStyle Normal

# Start Next.js dev server in a new PowerShell window
$nextCommand = "cd '$codeDir'; npx next dev -p 3000"
Write-Host "==> Starting Next.js dev server (port 3000) in a new window..."
Start-Process -FilePath pwsh -ArgumentList '-NoExit','-Command',$nextCommand -WindowStyle Normal

Write-Host "\nBoth processes were started in separate PowerShell windows."
Write-Host "Open http://localhost:3000 for the UI and ws://localhost:8080 for the WebSocket endpoint (info page)."
