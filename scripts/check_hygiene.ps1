param(
    [switch]$CheckColab = $true,
    # -SkipWsl: skip every WSL-side check (stray processes + Colab sessions), e.g. on a host without WSL.
    [switch]$SkipWsl
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$failed = $false

Write-Host "=== [hygiene 1/3] Git working tree & zero-bloat check ==="
$gitStatus = & git -C $RepoRoot status --short
$badFiles = @($gitStatus | Where-Object { $_ -match '(^.. bin/|\.jot-cache/|\.obj$|\.o$|\.a$|\.lib$|\.exe$|\.dll$|\.so$|\.ptx$|\.pdb$|\.ilk$)' })
if ($badFiles.Count -gt 0) {
    Write-Host "[FAIL] Build artifacts detected in git status:" -ForegroundColor Red
    $badFiles | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    $failed = $true
} else {
    Write-Host "[OK]   No build artifacts or intermediate files in git status."
}

if ($SkipWsl) {
    Write-Host "=== [hygiene 2/3] WSL stray process check ==="
    Write-Host "[SKIP] -SkipWsl given."
    Write-Host "=== [hygiene 3/3] Colab session check (jot-* sessions) ==="
    Write-Host "[SKIP] -SkipWsl given."
} else {
    Write-Host "=== [hygiene 2/3] WSL stray process check ==="
    # Never pass pipes or shell metacharacters across Win32 -> WSL; filter in PowerShell!
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $psOut = & wsl env COLUMNS=120 timeout --signal=TERM --kill-after=3 10 ps -eo pid,etime,args 2>$null
    $psRc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($psRc -ne 0) {
        Write-Host "[FAIL] WSL process query timed out or failed (rc=$psRc)." -ForegroundColor Red
        $failed = $true
    } else {
        $strays = @($psOut | Where-Object { $_ -match '(jot|colab|bench_driver|rt_bench|gpu_bench)' -and $_ -notmatch 'ps -eo' })
        if ($strays.Count -gt 0) {
            Write-Host "[FAIL] Active WSL stray processes detected:" -ForegroundColor Red
            $strays | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
            $failed = $true
        } else {
            Write-Host "[OK]   0 stray jot/colab/bench processes in WSL."
        }
    }

    if ($CheckColab) {
        Write-Host "=== [hygiene 3/3] Colab session check (jot-* sessions) ==="
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        # $env:JOT_COLAB_BIN: the colab CLI inside WSL; otherwise it is looked up on the WSL login PATH.
        $colabBin = $env:JOT_COLAB_BIN
        if (-not $colabBin) {
            $colabBin = (& wsl timeout --signal=TERM --kill-after=3 10 sh -lc 'command -v colab' 2>$null | Select-Object -First 1)
        }
        if (-not $colabBin) {
            $ErrorActionPreference = $prevEap
            Write-Host "[SKIP] colab CLI not found in WSL (set JOT_COLAB_BIN to check Colab sessions)."
        } else {
            $colabOut = & wsl timeout --signal=TERM --kill-after=3 15 $colabBin.Trim() ls 2>&1
            $ErrorActionPreference = $prevEap
            $colabText = ($colabOut | Out-String)
            if ($colabText -match 'jot-(cpu|gpu)') {
                Write-Host "[FAIL] Active jot-* Colab session still running:" -ForegroundColor Red
                Write-Host $colabText -ForegroundColor Red
                $failed = $true
            } else {
                Write-Host "[OK]   0 active jot-* Colab sessions."
            }
        }
    }
}

if ($failed) {
    Write-Host "HYGIENE CHECK: FAILED" -ForegroundColor Red
    exit 1
}
Write-Host "HYGIENE CHECK: PASS" -ForegroundColor Green
exit 0
