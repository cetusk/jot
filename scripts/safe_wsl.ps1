param(
    [string]$ScriptPath = "",
    [string]$Command = "",
    [int]$TimeoutSec = 30
)

$ErrorActionPreference = "Stop"
if ($TimeoutSec -lt 1 -or $TimeoutSec -gt 3600) {
    throw "TimeoutSec must be between 1 and 3600 (got $TimeoutSec)."
}

function Convert-ToWslPath([string]$winPath) {
    if ($winPath -match '^([A-Za-z]):\\(.*)$') {
        $drive = $Matches[1].ToLower()
        $rest = $Matches[2] -replace '\\', '/'
        return "/mnt/$drive/$rest"
    }
    throw "Unsupported path format for WSL conversion: $winPath"
}

if ($ScriptPath -ne "") {
    if (-not (Test-Path -LiteralPath $ScriptPath)) {
        throw "ScriptPath not found: $ScriptPath"
    }
    $full = (Resolve-Path -LiteralPath $ScriptPath).Path
    # Write an LF-normalized temporary copy next to temp dir so ZERO shell metacharacters cross Win32->WSL
    $tmpWin = Join-Path ([System.IO.Path]::GetTempPath()) ("jot_wsl_" + [System.Guid]::NewGuid().ToString("N") + ".sh")
    try {
        $raw = [System.IO.File]::ReadAllText($full)
        $lf = $raw -replace "`r`n", "`n" -replace "`r", "`n"
        [System.IO.File]::WriteAllText($tmpWin, $lf, (New-Object System.Text.UTF8Encoding($false)))
        $wslPath = Convert-ToWslPath $tmpWin
        & wsl timeout --signal=TERM --kill-after=5 $TimeoutSec bash $wslPath
        $rc = $LASTEXITCODE
    } finally {
        if (Test-Path -LiteralPath $tmpWin) { Remove-Item -LiteralPath $tmpWin -Force -ErrorAction SilentlyContinue }
    }
    exit $rc
}

if ($Command -ne "") {
    # Refuse shell metacharacters that Win32->WSL quoting misparses and causes stdin hangs
    if ($Command -match '[|&;`$()<>]') {
        throw "Inline -Command contains shell metacharacters (| & ; ` $ () <>). Write a .sh file and pass -ScriptPath instead."
    }
    $parts = $Command -split '\s+'
    $exe = $parts[0]
    $argsList = @()
    if ($parts.Length -gt 1) { $argsList = $parts[1..($parts.Length - 1)] }
    & wsl timeout --signal=TERM --kill-after=5 $TimeoutSec $exe @argsList
    exit $LASTEXITCODE
}

throw "Specify either -ScriptPath <file.sh> or a simple -Command <cmd>."
