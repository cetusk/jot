# scripts/build.ps1 -- zero-bloat Stage 0 build (no vcvars64.bat, no intermediates in the repo)
#
#   powershell -ExecutionPolicy Bypass -File scripts\build.ps1
#
# Produces bin\jot.exe (and bin\jot_tests.exe when tests\jot_adversarial_tests.cpp exists).
# Object files go to a private %TEMP% directory that is deleted afterwards.
$ErrorActionPreference = 'Stop'

$Root   = Split-Path -Parent $PSScriptRoot
$Msvc   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.38.33130'
$SdkVer = '10.0.22621.0'
$Sdk    = 'C:\Program Files (x86)\Windows Kits\10'
$Cl     = Join-Path $Msvc 'bin\Hostx64\x64\cl.exe'

foreach ($p in @($Cl, (Join-Path $Sdk "Include\$SdkVer\um"), (Join-Path $Sdk "Lib\$SdkVer\um\x64"))) {
    if (-not (Test-Path $p)) { throw "toolchain component not found: $p" }
}

$env:PATH    = "$(Join-Path $Msvc 'bin\Hostx64\x64');$(Join-Path $Sdk "bin\$SdkVer\x64");$env:SystemRoot\System32"
$env:INCLUDE = @(
    (Join-Path $Msvc 'include'),
    (Join-Path $Sdk "Include\$SdkVer\ucrt"),
    (Join-Path $Sdk "Include\$SdkVer\um"),
    (Join-Path $Sdk "Include\$SdkVer\shared")
) -join ';'
$env:LIB = @(
    (Join-Path $Msvc 'lib\x64'),
    (Join-Path $Sdk "Lib\$SdkVer\ucrt\x64"),
    (Join-Path $Sdk "Lib\$SdkVer\um\x64")
) -join ';'

$Bin = Join-Path $Root 'bin'
New-Item -ItemType Directory -Force $Bin | Out-Null
$Obj = Join-Path $env:TEMP ("jot_build_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $Obj | Out-Null

$CommonFlags = @('/nologo', '/std:c++latest', '/O2', '/Oi', '/arch:AVX2', '/EHsc', '/W4', '/WX',
                 '/permissive-', '/utf-8', '/Zc:__cplusplus', '/bigobj', "/Fo$Obj\", "/I$(Join-Path $Root 'src')")
$LinkFlags   = @('/link', '/INCREMENTAL:NO', '/DEBUG:NONE', '/NOLOGO')

function Invoke-Build([string]$Source, [string]$Exe) {
    Write-Host "[build] $Source -> $Exe"
    & $Cl @CommonFlags $Source "/Fe$Exe" @LinkFlags
    if ($LASTEXITCODE -ne 0) { throw "cl.exe failed for $Source (exit $LASTEXITCODE)" }
}

try {
    Push-Location $Root
    Invoke-Build (Join-Path $Root 'src\jot_main.cpp') (Join-Path $Bin 'jot.exe')
    $Tests = Join-Path $Root 'tests\jot_adversarial_tests.cpp'
    if (Test-Path $Tests) {
        Invoke-Build $Tests (Join-Path $Bin 'jot_tests.exe')
    } else {
        Write-Host '[build] tests\jot_adversarial_tests.cpp not present: skipping bin\jot_tests.exe'
    }
} finally {
    Pop-Location
    Remove-Item -Recurse -Force $Obj -ErrorAction SilentlyContinue
}

# Zero-bloat audit: nothing but bin\*.exe may be produced inside the repository.
$Stray = Get-ChildItem -Path $Root -Recurse -File -Force -Include *.obj, *.pdb, *.ilk, *.exp, *.lib, *.idb, *.iobj, *.ipdb |
         Where-Object { $_.FullName -notmatch '\\\.git\\' }
if ($Stray) {
    $Stray | ForEach-Object { Write-Host "  stray intermediate: $($_.FullName)" }
    throw 'zero-bloat audit failed: intermediate files found in the repository'
}
Write-Host '[build] OK  (zero intermediate files in repository)'
