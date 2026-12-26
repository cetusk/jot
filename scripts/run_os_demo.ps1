# scripts/run_os_demo.ps1 -- One-command launcher for jot OS + Zero-API-Key Subscription AI Bridge (Windows)
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_os_demo.ps1 [-Port 8780] [-BridgePort 11435] [-NoBridge]
#
# Security: jotos.exe remains strictly --net-loopback-only with ZERO proc capability.
# Process spawning for local subscription CLIs (claude / codex / gemini) is isolated in opt-in jotbridge.exe.
param(
    [int]$Port = 8780,
    [int]$BridgePort = 11435,
    [switch]$NoBridge
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$PureDir = Join-Path $Root 'bin\pure'
$WebDir = Join-Path $Root 'bin\web'
$Jotos = Join-Path $PureDir 'jotos.exe'
$Bridge = Join-Path $PureDir 'jotbridge.exe'

if (-not (Test-Path -LiteralPath $Jotos)) {
    throw "Missing $Jotos. Run: powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1"
}
if (-not (Test-Path -LiteralPath (Join-Path $WebDir 'jot_os_desk.wasm'))) {
    Write-Host "[jot-os] Building web bundle -> $WebDir"
    powershell -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\build_os_web.ps1') -ToolsDir $PureDir -OutDir $WebDir
} else {
    Copy-Item -Force (Join-Path $Root 'web\*') $WebDir
}
$JotBuild = Join-Path $PureDir 'jotbuild.exe'
$JotosSrc = Join-Path $Root 'tools\jotos.jots'
if ((Test-Path -LiteralPath $JotBuild) -and (Get-Item -LiteralPath $JotosSrc).LastWriteTimeUtc -gt (Get-Item -LiteralPath $Jotos).LastWriteTimeUtc) {
    Write-Host "[jot-os] Rebuilding jotos.exe from pure .jots sources..."
    & $JotBuild 'tools/jotos.jots' --format pe-exe -o $Jotos --net-loopback-only | Out-Null
}
$BridgeSrc1 = Join-Path $Root 'tools\jotbridge.jots'
$BridgeSrc2 = Join-Path $Root 'tools\bridge\jb_util.jots'
if (-not $NoBridge -and (Test-Path -LiteralPath $JotBuild) -and (
    -not (Test-Path -LiteralPath $Bridge) -or
    (Get-Item -LiteralPath $BridgeSrc1).LastWriteTimeUtc -gt (Get-Item -LiteralPath $Bridge).LastWriteTimeUtc -or
    (Get-Item -LiteralPath $BridgeSrc2).LastWriteTimeUtc -gt (Get-Item -LiteralPath $Bridge).LastWriteTimeUtc)) {
    Write-Host "[jot-os] Rebuilding jotbridge.exe from pure .jots sources..."
    & $JotBuild 'tools/jotbridge.jots' --format pe-exe -o $Bridge | Out-Null
}

$bridgeProc = $null
try {
    if (-not $NoBridge -and (Test-Path -LiteralPath $Bridge)) {
        Write-Host "[jot-os] Starting Subscription AI CLI bridge on http://127.0.0.1:$BridgePort (0 API key)"
        $bridgeProc = Start-Process -FilePath $Bridge -ArgumentList @('--serve', '--port', "$BridgePort") -PassThru -NoNewWindow
        Start-Sleep -Milliseconds 400
    }
    Write-Host "[jot-os] Open http://127.0.0.1:$Port/#desk (jot OS Desktop) | http://127.0.0.1:$Port/ (Creative Brain) | http://127.0.0.1:$Port/#opt (Self-Optimizer)"
    $args = @('--demo', '--port', "$Port", '--web-dir', $WebDir)
    if (-not $NoBridge -and $bridgeProc) { $args += @('--ollama-port', "$BridgePort") }
    & $Jotos @args
} finally {
    if ($bridgeProc -and -not $bridgeProc.HasExited) {
        try { Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$BridgePort/api/shutdown" -TimeoutSec 2 | Out-Null } catch {}
        Start-Sleep -Milliseconds 200
        if (-not $bridgeProc.HasExited) { Stop-Process -Id $bridgeProc.Id -Force -ErrorAction SilentlyContinue }
    }
}
