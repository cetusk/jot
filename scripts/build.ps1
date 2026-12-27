# scripts/build.ps1 -- zero-bloat Stage 0 build (no vcvars64.bat, no intermediates in the repo)
#
#   powershell -ExecutionPolicy Bypass -File scripts\build.ps1
#
# Produces bin\jot.exe (and bin\jot_tests.exe when tests\jot_adversarial_tests.cpp exists).
# Object files go to a private %TEMP% directory that is deleted afterwards.
$ErrorActionPreference = 'Stop'

$Root   = Split-Path -Parent $PSScriptRoot
$Sdk    = 'C:\Program Files (x86)\Windows Kits\10'

# MSVC discovery: vswhere.exe first (any VS 2019+/Build Tools install with the x64 C++ tools),
# then the historical hard-coded VS 2022 Community 14.38 path.
$Msvc = $null
$Vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $Vswhere) {
    $VsRoot = & $Vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null |
              Select-Object -First 1
    if ($VsRoot) {
        $VerFile = Join-Path $VsRoot 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt'
        if (Test-Path $VerFile) {
            $Cand = Join-Path $VsRoot ("VC\Tools\MSVC\" + (Get-Content $VerFile -TotalCount 1).Trim())
            if (Test-Path (Join-Path $Cand 'bin\Hostx64\x64\cl.exe')) { $Msvc = $Cand }
        }
    }
}
if (-not $Msvc) { $Msvc = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.38.33130' }

# Windows SDK: 10.0.22621.0 when installed, else the newest version with um headers and x64 libs.
$SdkVer = '10.0.22621.0'
$SdkInc = Join-Path $Sdk 'Include'
if ((-not (Test-Path (Join-Path $SdkInc "$SdkVer\um"))) -and (Test-Path $SdkInc)) {
    $Found = Get-ChildItem $SdkInc -Directory -ErrorAction SilentlyContinue |
             Where-Object { $_.Name -match '^10\.' -and
                            (Test-Path (Join-Path $_.FullName 'um')) -and
                            (Test-Path (Join-Path $Sdk ("Lib\" + $_.Name + "\um\x64"))) } |
             Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
    if ($Found) { $SdkVer = $Found.Name }
}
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

# One or more translation units -> one executable (several sources compile in parallel: /MP).
function Invoke-Build([string[]]$Sources, [string]$Exe) {
    Write-Host "[build] $($Sources -join ' + ') -> $Exe"
    $Flags = $CommonFlags
    if ($Sources.Count -gt 1) { $Flags = $CommonFlags + @("/MP$($Sources.Count)") }
    & $Cl @Flags @Sources "/Fe$Exe" @LinkFlags
    if ($LASTEXITCODE -ne 0) { throw "cl.exe failed for $($Sources -join ', ') (exit $LASTEXITCODE)" }
}

try {
    Push-Location $Root
    # Phase 4.7.5B: the CLI is two translation units (jot bench and its C++ baselines in jot_bench.cpp)
    Invoke-Build @((Join-Path $Root 'src\jot_main.cpp'), (Join-Path $Root 'src\jot_bench.cpp')) (Join-Path $Bin 'jot.exe')
    $Tests = Join-Path $Root 'tests\jot_adversarial_tests.cpp'
    if (Test-Path $Tests) {
        $TestSources = @($Tests) + @(Get-ChildItem (Join-Path $Root 'tests') -File -Filter 'jot_tests_*.cpp' | Sort-Object Name | ForEach-Object { $_.FullName })
        Invoke-Build $TestSources (Join-Path $Bin 'jot_tests.exe')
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
