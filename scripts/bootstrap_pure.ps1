# scripts/bootstrap_pure.ps1 -- the pure-.jots toolchain from a minimal C++ genesis seed (Windows x86-64, Phase 4.10D)
#
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap_pure.ps1 [-OutDir <dir>] [-SkipTests]
#
#   1. cl.exe compiles src\jot_genesis_main.cpp (JOT_GENESIS_ONLY, /W4 /WX), the only C++ translation unit      -> jot_genesis
#   2. jot_genesis builds stage1/jotc.jots -> jotc1, jotc1 -> jotc2, jotc2 -> jotc3: SHA-256(jotc2) == SHA-256(jotc3) as
#      pe-exe and as elf-exe, and both are the recorded fixed point
#   3. jot_genesis and jotc1 are deleted: no program a C++ compiler took part in is left; everything below is .jots
#   4. jotc2 builds eight tools, the pure-.jots jotbuild builds jotrun, jotmorph, jot, jotos and jottest; jothybrid verifies
#      the images of jottest and jotos against their sources, and that of jotc2 as far as its interpreter reaches (see below)
#   5. jot test: the eleven suites of tools/jottest.jots (-SkipTests leaves them out)
#
# Nothing in bin\ is used or written. Everything goes to a private %TEMP% directory that is deleted on exit; -OutDir receives
# jotc.exe and the thirteen tools (and nothing if a step fails). Exit status 0: every check passed.
param(
    [string]$OutDir = '',
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Tmp  = Join-Path $env:TEMP ('jot_pure_' + [guid]::NewGuid().ToString('N'))
$FixedPe  = 'a8ebe5230a4cd7e9e76ed4d2d8d029fdeefd818bc507c3a4caad94c5e638c669'
$FixedElf = '071ab648dbbc34fc681c2865dca62e978d08c4efd5198239886e17d1d694a05f'
if ($OutDir) { $OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir) }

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

# Runs a program with exact arguments (none contains a quote) in the repository, with an empty stdin: exit code and stdout.
function Invoke-Exe([string]$Exe, [string[]]$Arguments) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName               = $Exe
    $info.Arguments              = (@($Arguments) | ForEach-Object { if ($_ -match '^[^\s"]+$') { $_ } else { '"' + $_ + '"' } }) -join ' '
    $info.WorkingDirectory       = $Root
    $info.UseShellExecute        = $false
    $info.RedirectStandardInput  = $true
    $info.RedirectStandardOutput = $true
    $info.StandardOutputEncoding = [System.Text.Encoding]::GetEncoding(28591)
    $p = [System.Diagnostics.Process]::Start($info)
    $p.StandardInput.Close()
    $out = $p.StandardOutput.ReadToEnd()
    $p.WaitForExit()
    [pscustomobject]@{ ExitCode = $p.ExitCode; Out = $out }
}

function Invoke-Step([string]$Exe, [string[]]$Arguments, [string]$Expect) {
    $r = Invoke-Exe $Exe $Arguments
    if ($r.ExitCode -ne 0 -or -not $r.Out.Contains($Expect)) {
        throw "[pure] $(Split-Path -Leaf $Exe) $($Arguments -join ' '): $($r.Out.Trim()) (exit $($r.ExitCode))"
    }
    $r.Out.Trim()
}

# MSVC and Windows SDK discovery as in scripts\build.ps1, for this one cl.exe process.
function Build-Genesis([string]$Exe) {
    $sdk = 'C:\Program Files (x86)\Windows Kits\10'
    $msvc = $null
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null |
              Select-Object -First 1
        $ver = if ($vs) { Join-Path $vs 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt' }
        if ($ver -and (Test-Path $ver)) { $msvc = Join-Path $vs ('VC\Tools\MSVC\' + (Get-Content $ver -TotalCount 1).Trim()) }
    }
    if (-not $msvc) { $msvc = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.38.33130' }
    $sdkVer = '10.0.22621.0'
    if (-not (Test-Path "$sdk\Include\$sdkVer\um")) {
        $sdkVer = Get-ChildItem "$sdk\Include" -Directory |
                  Where-Object { $_.Name -match '^10\.' -and (Test-Path "$($_.FullName)\um") -and (Test-Path "$sdk\Lib\$($_.Name)\um\x64") } |
                  Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1 -ExpandProperty Name
    }
    $cl = Join-Path $msvc 'bin\Hostx64\x64\cl.exe'
    if (-not (Test-Path $cl)) { throw "[pure] cl.exe not found: $cl" }

    $saved = $env:PATH, $env:INCLUDE, $env:LIB
    try {
        $env:PATH    = "$msvc\bin\Hostx64\x64;$sdk\bin\$sdkVer\x64;$env:SystemRoot\System32"
        $env:INCLUDE = "$msvc\include;$sdk\Include\$sdkVer\ucrt;$sdk\Include\$sdkVer\um;$sdk\Include\$sdkVer\shared"
        $env:LIB     = "$msvc\lib\x64;$sdk\Lib\$sdkVer\ucrt\x64;$sdk\Lib\$sdkVer\um\x64"
        & $cl /nologo /std:c++latest /O2 /Oi /arch:AVX2 /EHsc /W4 /WX /permissive- /utf-8 /Zc:__cplusplus /bigobj /DJOT_GENESIS_ONLY `
            "/Fo$Tmp\" "/I$Root\src" "$Root\src\jot_genesis_main.cpp" "/Fe$Exe" /link /INCREMENTAL:NO /DEBUG:NONE /NOLOGO
        if ($LASTEXITCODE -ne 0) { throw "[pure] cl.exe failed for src\jot_genesis_main.cpp (exit $LASTEXITCODE)" }
    } finally {
        $env:PATH, $env:INCLUDE, $env:LIB = $saved
    }
}

try {
    $Tmp = (New-Item -ItemType Directory -Force $Tmp).FullName
    $Pure = Join-Path $Tmp 'pure'
    New-Item -ItemType Directory -Force $Pure | Out-Null

    Write-Host '[pure] src/jot_genesis_main.cpp -> jot_genesis.exe (/W4 /WX)'
    $Genesis = Join-Path $Tmp 'jot_genesis.exe'
    Build-Genesis $Genesis
    Get-ChildItem -LiteralPath $Tmp -File | Where-Object { $_.Name -ine 'jot_genesis.exe' } | Remove-Item -Force
    if (-not (Test-Path -LiteralPath $Genesis)) { throw "[pure] jot_genesis.exe missing after Build-Genesis: $Genesis" }

    Write-Host '[pure] jot_genesis -> jotc1 -> jotc2 -> jotc3'
    $Jotc1 = Join-Path $Tmp 'jotc1.exe'
    $Jotc2 = Join-Path $Pure 'jotc2.exe'
    Write-Host "[pure]   $(Invoke-Step $Genesis @('stage1/jotc.jots', $Jotc1, 'pe-exe') 'GENESIS BUILT ')"
    [void](Invoke-Step $Jotc1 @('stage1/jotc.jots', $Jotc2, 'pe-exe') 'BUILT ')
    $j3 = Join-Path $Tmp 'jotc3.exe'; $e2 = Join-Path $Tmp 'jotc2.elf'; $e3 = Join-Path $Tmp 'jotc3.elf'
    [void](Invoke-Step $Jotc2 @('stage1/jotc.jots', $j3, 'pe-exe') 'BUILT ')
    [void](Invoke-Step $Jotc2 @('stage1/jotc.jots', $e2, 'elf-exe') 'BUILT ')
    [void](Invoke-Step $j3 @('stage1/jotc.jots', $e3, 'elf-exe') 'BUILT ')
    foreach ($c in @('pe-exe', $Jotc2, $j3, $FixedPe), @('elf-exe', $e2, $e3, $FixedElf)) {
        $a = Get-Sha $c[1]; $b = Get-Sha $c[2]
        if ($a -ne $b) { throw "[pure] $($c[0]): SHA-256(jotc2) $a != SHA-256(jotc3) $b" }
        if ($a -ne $c[3]) { throw "[pure] $($c[0]): the fixed point $a is not the recorded $($c[3])" }
        Write-Host "[pure]   $($c[0]) SHA-256(jotc2) == SHA-256(jotc3) == $a"
    }

    Remove-Item -Force $Genesis, $Jotc1, $j3, $e2, $e3
    foreach ($f in $Genesis, $Jotc1) { if (Test-Path -LiteralPath $f) { throw "[pure] $f still exists" } }
    Write-Host '[pure] jot_genesis.exe and jotc1.exe deleted: everything from here on is .jots'

    foreach ($t in 'jotfmt', 'jotview', 'jotverify', 'jotbuild', 'jothybrid', 'jotc_ptx', 'jotc_arm64', 'jotc_wasm', 'jotlink', 'jotopt', 'jotc_rv64', 'jotc_spirv', 'jotmigrate', 'jotdesugar') {
        [void](Invoke-Step $Jotc2 @("tools/$t.jots", (Join-Path $Pure "$t.exe"), 'pe-exe') 'BUILT ')
    }
    # A unit with proc takes no --net-loopback-only (aot.exe_policy): jottest itself connects to 127.0.0.1 only.
    $lift = @('--max-io-ops', '0', '--max-io-mb', '0')
    foreach ($t in @('jotrun'), (@('jotmorph') + $lift), @('jot'), @('jotprobe'), (@('jotos', '--net-loopback-only') + $lift), (@('jotbridge') + $lift), (@('jottest') + $lift)) {
        $opts = @($t | Select-Object -Skip 1)
        foreach ($f in 'pe-exe', 'elf-exe') {
            $out = if ($f -eq 'pe-exe') { Join-Path $Pure "$($t[0]).exe" } else { Join-Path $Tmp "$($t[0]).elf" }
            [void](Invoke-Step (Join-Path $Pure 'jotbuild.exe') (@("tools/$($t[0]).jots", '-o', $out, '--format', $f, '--diag') + $opts) 'BUILT ')
            Write-Host "[pure]   $($t[0]) $f $((Get-Item -LiteralPath $out).Length) B $(Get-Sha $out)"
        }
    }

    Write-Host '[pure] jothybrid: jotprobe.exe, jottest.exe, jotos.exe, jotbridge.exe and jotc2.exe against their sources'
    foreach ($t in 'jotprobe', 'jottest', 'jotos', 'jotbridge') {
        $hyArgs = @("tools/$t.jots", '--binary', (Join-Path $Pure "$t.exe"), '--no-cache')
        if ($t -eq 'jotbridge') { $hyArgs += '--allow-deferred' }
        $said = Invoke-Step (Join-Path $Pure 'jothybrid.exe') $hyArgs 'VERIFIED '
        Write-Host "[pure]   $(($said -split "`n")[0])"
    }
    # jotc is past the function limit of the tier 1 IR interpreter of jothybrid, so its verdict is REJECTED for exactly that
    # one reason (tier1.unsupported). Every obligation the verifier can state must hold; any other finding stops the bootstrap.
    $said = Invoke-Step $Jotc2 @('stage1/jotc.jots', '--verify') 'VERIFIED '
    Write-Host "[pure]   JOT-S1-CERT/1 $said"
    $r = Invoke-Exe (Join-Path $Pure 'jothybrid.exe') @('stage1/jotc.jots', '--binary', $Jotc2, '--no-cache', '--json')
    $j = $r.Out | ConvertFrom-Json
    $codes = @($j.diagnostics | ForEach-Object { $_.code }) -join ','
    $static = $r.ExitCode -eq 1 -and $codes -ceq 'tier1.unsupported' -and $j.tier2.pass -and $j.tier3.pass
    if (-not ($static -or ($r.ExitCode -eq 0 -and $j.verdict -ceq 'VERIFIED'))) { throw "[pure] jothybrid stage1/jotc.jots: $($r.Out.Trim()) (exit $($r.ExitCode))" }
    $note = if ($static) { 'no other finding; differential runs unsupported for a unit of this size' } else { 'all three tiers' }
    Write-Host "[pure]   jotc2.exe: $($j.verdict) $codes ($note): tier1 $($j.tier1.obligations), tier2 $($j.tier2.obligations), tier2 unsat $($j.tier2.unsat_proofs), tier3 $($j.tier3.blocks) blocks"

    $verdict = 'suites skipped (-SkipTests)'
    if (-not $SkipTests) {
        Write-Host '[pure] jot test (fourteen suites, no C++ program involved)'
        Push-Location $Root
        try {
            & (Join-Path $Pure 'jot.exe') test --tools-dir $Pure --jotc $Jotc2 | ForEach-Object { Write-Host $_ }
            if ($LASTEXITCODE -ne 0) { throw "[pure] jot test failed (exit $LASTEXITCODE)" }
        } finally {
            Pop-Location
        }
        $verdict = 'fourteen suites passed'
    }

    if ($OutDir) {
        New-Item -ItemType Directory -Force $OutDir | Out-Null
        foreach ($f in Get-ChildItem $Pure -Filter *.exe) {
            $name = if ($f.Name -eq 'jotc2.exe') { 'jotc.exe' } else { $f.Name }
            Copy-Item -Force $f.FullName (Join-Path $OutDir $name)
        }
        Write-Host "[pure] jotc and twenty-one tools -> $OutDir"
    }
    Write-Host "[pure] OK: fixed point reached from jot_genesis, twenty-two pure-.jots programs, $verdict"
} finally {
    if (Test-Path $Tmp) { Remove-Item -Recurse -Force $Tmp }
}
