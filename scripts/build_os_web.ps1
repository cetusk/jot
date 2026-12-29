# scripts/build_os_web.ps1 -- the jot OS web shell as static files (Windows x86-64, Phase 4.12)
#
#   powershell -ExecutionPolicy Bypass -File scripts\build_os_web.ps1 [-ToolsDir <dir>] [-OutDir <dir>]
#
#   1. jotc_wasm.exe of -ToolsDir (default bin\pure) compiles tools/jotc_wasm.jots, tools/jotverify.jots and
#      os/jot_os_browser.jots to WebAssembly. Without it, jotc.exe of the same directory builds one in the scratch directory
#   2. jotc_wasm --verify-wasm checks the three modules again as raw bytes, each against the capabilities it may have
#   3. six modules of lib\ are copied byte for byte to lib\ of the output, with their sizes and SHA-256 in lib\manifest.json
#      (jot.stdlib.vfs/1): web\worker.js checks both and hands the files to the tools, so that @import "lib/..." works in the browser
#   4. the modules, lib\ and web\* go to -OutDir (default bin\web, not tracked by git); nothing is written there if a step fails
#
# No C++ program takes part. The modules and the manifest are the same bytes on Windows and on Linux.
# Look at it: jotos --demo [--web-dir <OutDir>], jot os --demo, or any static HTTP server.
param(
    [string]$ToolsDir = '',
    [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Path = $ExecutionContext.SessionState.Path
if (-not $ToolsDir) { $ToolsDir = Join-Path $Root 'bin\pure' }
if (-not $OutDir)   { $OutDir   = Join-Path $Root 'bin\web' }
$ToolsDir = $Path.GetUnresolvedProviderPathFromPSPath($ToolsDir)
$OutDir   = $Path.GetUnresolvedProviderPathFromPSPath($OutDir)
$Tmp = Join-Path $env:TEMP ('jot_web_' + [guid]::NewGuid().ToString('N'))

function Get-Sha([string]$Path) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $fs = [System.IO.File]::OpenRead($Path)
        try { [System.BitConverter]::ToString($sha.ComputeHash($fs)).Replace('-', '').ToLowerInvariant() }
        finally { $fs.Dispose() }
    } finally {
        $sha.Dispose()
    }
}

function Invoke-Tool([string]$Exe, [string[]]$Arguments, [string]$Expect) {
    $out = (& $Exe @Arguments | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $out.StartsWith($Expect)) {
        throw "[web] $(Split-Path -Leaf $Exe) $($Arguments -join ' '): $out (exit $LASTEXITCODE)"
    }
}

Push-Location $Root
try {
    New-Item -ItemType Directory -Force $Tmp | Out-Null
    $Jotc = Join-Path $ToolsDir 'jotc_wasm.exe'
    if (-not (Test-Path -LiteralPath $Jotc)) {
        $stage1 = Join-Path $ToolsDir 'jotc.exe'
        if (-not (Test-Path -LiteralPath $stage1)) {
            throw "[web] neither jotc_wasm.exe nor jotc.exe in ${ToolsDir}: run scripts\bootstrap_pure.ps1 -OutDir $ToolsDir"
        }
        $Jotc = Join-Path $Tmp 'jotc_wasm.exe'
        Write-Host "[web] tools/jotc_wasm.jots -> jotc_wasm.exe (by $stage1)"
        Invoke-Tool $stage1 @('tools/jotc_wasm.jots', $Jotc, 'pe-exe') 'BUILT '
    }
    # Capabilities: 23 is stdio, fs_read, fs_write and args; 87 adds env (JOT_LIB_PATH); 16384 is irq, the 60 Hz timer of the kernel; 0 is pure zero-cap.
    foreach ($u in @('tools/jotc_wasm.jots', '23'), @('tools/jotverify.jots', '87'), @('os/jot_os_browser.jots', '16384', '--zero-alloc'), @('os/jot_os_opt.jots', '0', '--zero-alloc'), @('os/jot_os_desk.jots', '16384', '--zero-alloc'), @('os/jot_browser_shield.jots', '0', '--zero-alloc')) {
        $name = [IO.Path]::GetFileNameWithoutExtension($u[0]) + '.wasm'
        $file = Join-Path $Tmp $name
        Invoke-Tool $Jotc @($u[0], '-o', $file) 'BUILT '
        Invoke-Tool $Jotc (@('--verify-wasm', $file, '--caps') + $u[1..9]) 'VERIFIED '
        Write-Host "[web]   $name $((Get-Item -LiteralPath $file).Length) B $(Get-Sha $file) JOT-WASM-CERT/1 VERIFIED"
    }
    $Lib = Join-Path $Tmp 'lib'
    New-Item -ItemType Directory -Force $Lib | Out-Null
    $rows = foreach ($m in 'audio', 'bytes', 'crypto', 'ecs', 'gfx2d', 'math', 'prng', 'sort', 'ui') {  # sorted by path
        $file = Join-Path $Lib "$m.jots"
        [IO.File]::Copy((Join-Path $Root "lib\$m.jots"), $file, $true)
        '{"path":"lib/' + $m + '.jots","bytes":' + (Get-Item -LiteralPath $file).Length + ',"sha256":"' + (Get-Sha $file) + '"}'
    }
    [IO.File]::WriteAllText((Join-Path $Lib 'manifest.json'), '{"schema":"jot.stdlib.vfs/1","files":[' + ($rows -join ',') + "]}`n")  # UTF-8 without BOM
    Write-Host "[web]   lib/manifest.json $($rows.Count) library modules $(Get-Sha (Join-Path $Lib 'manifest.json'))"
    $Apps = Join-Path $Tmp 'apps'
    New-Item -ItemType Directory -Force $Apps | Out-Null
    foreach ($a in 'app_os_breakout', 'app_os_synth', 'app_os_calc', 'app_os_music', 'app_os_starfighter', 'app_os_sheet', 'app_os_imfx') {
        [IO.File]::Copy((Join-Path $Root "examples\$a.jots"), (Join-Path $Apps "$a.jots"), $true)
    }
    New-Item -ItemType Directory -Force (Join-Path $OutDir 'lib') | Out-Null
    New-Item -ItemType Directory -Force (Join-Path $OutDir 'apps') | Out-Null
    Copy-Item -Force (Join-Path $Tmp '*.wasm') $OutDir
    Copy-Item -Force (Join-Path $Lib '*') (Join-Path $OutDir 'lib')
    Copy-Item -Force (Join-Path $Apps '*') (Join-Path $OutDir 'apps')
    Copy-Item -Force (Join-Path $Root 'web\*') $OutDir
    Write-Host "[web] OK: 6 modules and $(@(Get-ChildItem (Join-Path $Root 'web') -File).Count) static files, $($rows.Count) library modules -> $OutDir"
} finally {
    Pop-Location
    if (Test-Path -LiteralPath $Tmp) { Remove-Item -Recurse -Force -LiteralPath $Tmp }
}
