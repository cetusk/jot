# scripts/bootstrap_stage1.ps1 -- 3-stage fixed-point bootstrap of the self-hosted compiler stage1/jotc.jots (Windows x86-64)
#
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap_stage1.ps1       (needs bin\jot.exe: scripts\build.ps1)
#
#   1. bin\jot.exe (Stage 0) verifies and builds stage1/jotc.jots        -> jotc1.exe
#   2. jotc1.exe compiles stage1/jotc.jots -> jotc2.exe, jotc2.exe compiles it -> jotc3.exe;
#      SHA-256(jotc2.exe) == SHA-256(jotc3.exe)
#   3. jotc2.exe and jotc3.exe emit the Linux elf-exe of jotc: the same bytes; with WSL that jotc2 also runs as a Linux
#      process and must reproduce both images byte for byte
#   4. jotc2.exe and jotc3.exe compile the thirteen pure units (scalar, f32 / f64, AVX2) and the fourteen kernels (kernels/) to
#      shared libraries, .dll and .so each: the same bytes, also from the Linux process; the format follows from the output
#      name; a unit with capabilities is refused (error 5)
#   5. jotc2.exe compiles the CLI examples: stdout, written files and exit codes equal those of the executables Stage 0
#      builds from the same sources
#   5b. Phase 4.3 (a tree with lib/): jotc2.exe, jotc3.exe and the Linux process build the lib/math.jots kernels
#      (fft_self_contained_f32, ode_rk4_nbody_f64) as .dll and .so and cli_csv_stats as pe-exe and elf-exe, byte for byte the
#      same; cli_csv_stats behaves like the Stage 0 executable
#   6. Phase 4.4 (a tree with lib/): jotc2.exe, jotc3.exe and the Linux process build the three applications (cli_stream_log_analyzer,
#      cli_http_json_server, cli_parallel_mc) as pe-exe and elf-exe, byte for byte the same; the analyzer and cli_parallel_mc
#      behave like the Stage 0 executables, and cli_parallel_mc gives the same results for 1, 2, 4 and all threads
#   6b. Phase 4.5 (a tree with lib/ and kernels/): jotc2.exe, jotc3.exe and the Linux process build kernels/ecs_physics_step_f32
#      as .dll and .so and examples/app_realtime_physics_sim as pe-exe and elf-exe, byte for byte the same; with 1 and 4 threads
#      the pe-exe (and, with WSL, the elf-exe) gives the digest= of Stage 0's executable and ecs=ok; `--verify --only
#      spatial_cell_id` names that span, a missing name is REJECTED with a non-zero exit
#   6c. Phase 4.7.5 (a tree with lib/): jotc2.exe, jotc3.exe and the Linux process build the showcase applications (app_tetris,
#      app_3d_viewer, app_sci_navier_stokes_2d) as pe-exe and elf-exe, byte for byte the same; the pe-exe images print what
#      Stage 0's print (timings aside) and write the same images
#   6d. every elf-exe jotc2.exe writes (jotc2 itself and the applications) is a static PIE: ELF64 ET_DYN without PT_INTERP;
#      `--diag` turns an error into `ERROR <code> (<category>) <file>:<line>` with the code of the plain run
#   7. self-certification: jotc2.exe, jotc3.exe and the Linux process run `--verify` on stage1/jotc.jots, the thirteen pure
#      units, the fourteen kernels, the CLI examples, the Phase 4.3 / 4.4 sources and examples/spmv_csr_f32: one VERIFIED line, the same cert and ir_root everywhere, the ir_root of
#      `jot verify` (Stage 0), and no file written; the rt_* kernels and ecs_physics_step_f32 also prove wcet and zero_alloc in both stages; a source that does not compile is an error with the same exit code
#
# Everything is written to a private %TEMP% directory that is deleted on exit; Stage 0 runs with --no-cache, so it leaves no
# .jot-cache in the repository. Exit status 0: every check passed.
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Jot  = Join-Path $Root 'bin\jot.exe'
if (-not (Test-Path $Jot)) { throw "[stage1] $Jot not found: run scripts\build.ps1 first" }
$Tmp = Join-Path $env:TEMP ('jot_stage1_' + [guid]::NewGuid().ToString('N'))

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

# Runs a program with exact arguments (none contains a quote) and an empty stdin: exit code and raw stdout.
function Invoke-Exe([string]$Exe, [string[]]$Arguments, [string]$Dir) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName               = $Exe
    $info.Arguments              = (@($Arguments) | Where-Object { $null -ne $_ } | ForEach-Object { if ($_ -match '^[^\s"]+$') { $_ } else { '"' + $_ + '"' } }) -join ' '
    $info.WorkingDirectory       = $Dir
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

function Assert-Same([string]$What, [string]$A, [string]$B) {
    if ((Get-Sha $A) -ne (Get-Sha $B)) { throw "[stage1] $What`: $(Split-Path -Leaf $A) and $(Split-Path -Leaf $B) differ" }
    Write-Host "[stage1]   identical: $What"
}

# <jotc> <input.jots> <output> <format>, run in the repository
function Invoke-Jotc([string]$Compiler, [string]$Source, [string]$Output, [string]$Format) {
    $r = Invoke-Exe $Compiler @($Source, $Output, $Format) $Root
    if ($r.ExitCode -ne 0) { throw "[stage1] $(Split-Path -Leaf $Compiler) $Source ($Format): $($r.Out.Trim()) (exit $($r.ExitCode))" }
    if ($r.Out -cne "BUILT $Output ($((Get-Item -LiteralPath $Output).Length) B)`n") { throw "[stage1] unexpected status line: $($r.Out)" }
}

# The line of <jotc> <input.jots> --verify
function Get-Verdict([string]$Compiler, [string]$Source) {
    $r = Invoke-Exe $Compiler @($Source, '--verify') $Root
    if ($r.ExitCode -ne 0) { throw "[stage1] $(Split-Path -Leaf $Compiler) $Source --verify: $($r.Out.Trim()) (exit $($r.ExitCode))" }
    if ($r.Out -cnotmatch '\AVERIFIED \w+ \(\d+ insts, \d+ fns, depth \d+, stack \d+ B\) cert=[0-9a-f]{64} ir_root=[0-9a-f]{64}( wcet=\d+/\d+ zero_alloc)?\n\z') {
        throw "[stage1] unexpected verdict: $($r.Out)"
    }
    $r.Out
}

# <elf-exe>: a static PIE, ELF64 ET_DYN without PT_INTERP
$script:Pies = 0
function Assert-Pie([string]$Path) {
    $b = [System.IO.File]::ReadAllBytes($Path)
    if ($b.Length -lt 64 -or $b[0] -ne 0x7F -or $b[1] -ne 0x45 -or $b[2] -ne 0x4C -or $b[3] -ne 0x46 -or $b[4] -ne 2 -or [BitConverter]::ToUInt16($b, 16) -ne 3) {
        throw "[stage1] $Path is not an ELF64 ET_DYN image"
    }
    $off = [BitConverter]::ToUInt64($b, 32); $ent = [BitConverter]::ToUInt16($b, 54); $num = [BitConverter]::ToUInt16($b, 56)
    for ($i = 0; $i -lt $num; $i++) {
        if ([BitConverter]::ToUInt32($b, [int]($off + $i * $ent)) -eq 3) { throw "[stage1] $Path has a PT_INTERP" }
    }
    $script:Pies++
}

function Invoke-Stage0([string]$Source, [string]$Output) {
    $r = Invoke-Exe $Jot @('build', '--no-cache', $Source, '--format', 'pe-exe', '-o', $Output) $Root
    if ($r.ExitCode -ne 0) { Write-Host $r.Out; throw "[stage1] jot build $Source failed (exit $($r.ExitCode))" }
}

try {
    New-Item -ItemType Directory -Force $Tmp | Out-Null

    Write-Host '[stage1] jot.exe -> jotc1.exe (verify_ir + JOT-CERT + JOT-HYBRID, then pe-exe)'
    $Jotc = @('', (Join-Path $Tmp 'jotc1.exe'), (Join-Path $Tmp 'jotc2.exe'), (Join-Path $Tmp 'jotc3.exe'))
    Invoke-Stage0 'stage1/jotc.jots' $Jotc[1]
    Write-Host '[stage1] jotc1.exe -> jotc2.exe -> jotc3.exe'
    Invoke-Jotc $Jotc[1] 'stage1/jotc.jots' $Jotc[2] 'pe-exe'
    Invoke-Jotc $Jotc[2] 'stage1/jotc.jots' $Jotc[3] 'pe-exe'
    foreach ($n in 1..3) { Write-Host "[stage1]   SHA-256(jotc$n.exe) = $(Get-Sha $Jotc[$n])  ($((Get-Item $Jotc[$n]).Length) B)" }
    Assert-Same 'SHA-256(jotc2.exe) == SHA-256(jotc3.exe)' $Jotc[2] $Jotc[3]

    Write-Host '[stage1] cross-compilation to elf-exe'
    $Elf2 = Join-Path $Tmp 'jotc2'
    $Elf3 = Join-Path $Tmp 'jotc3'
    Invoke-Jotc $Jotc[2] 'stage1/jotc.jots' $Elf2 'elf-exe'
    Invoke-Jotc $Jotc[3] 'stage1/jotc.jots' $Elf3 'elf-exe'
    Write-Host "[stage1]   SHA-256(jotc2) = $(Get-Sha $Elf2)  ($((Get-Item $Elf2).Length) B)"
    Assert-Same 'elf-exe from jotc2.exe and jotc3.exe' $Elf2 $Elf3
    $linux = 'skipped (WSL is not available)'
    $wsl = Join-Path $env:SystemRoot 'System32\wsl.exe'
    if ((Test-Path $wsl) -and (Invoke-Exe $wsl @('--cd', $Tmp, '--', 'true') $Tmp).ExitCode -eq 0) {
        Copy-Item -Recurse (Join-Path $Root 'stage1') (Join-Path $Tmp 'stage1')
        foreach ($f in 'elf-exe', 'pe-exe') {
            $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', 'stage1/jotc.jots', "linux_$f", $f) $Tmp
            if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
        }
        Assert-Same 'elf-exe from Windows jotc2.exe and Linux jotc2' $Elf2 (Join-Path $Tmp 'linux_elf-exe')
        Assert-Same 'pe-exe from Windows jotc2.exe and Linux jotc2' $Jotc[2] (Join-Path $Tmp 'linux_pe-exe')
        $linux = 'identical'
    }

    Write-Host '[stage1] shared libraries of the pure units and the kernels'
    $units = 'examples/binary_search_u64', 'examples/fnv1a_hash_u8', 'stdlib/vec_push_filter_u64', 'stdlib/ringbuf_u64', 'stdlib/hashmap_u64',
        'stdlib/sort_radix_u64', 'stdlib/sort_shell_u64', 'examples/dot_f64', 'examples/norm_l2_f64', 'examples/axpy_f32', 'examples/dot_f32',
        'examples/clamp_sum_f32', 'stdlib/str_utf8_search'
    $dense = @('kernels/gemm_f32', 'kernels/gemv_f32', 'kernels/triad_nt_f32')
    $sparse = @('kernels/spmv_csr_f32', 'kernels/fft_radix4_f32', 'kernels/stencil_heat2d_f32')
    $ai = @('kernels/q8_gemv_f32', 'kernels/q8_gemm_f32', 'kernels/rmsnorm_f32', 'kernels/softmax_f32', 'kernels/flash_attn_tile_f32')
    $rt = @('kernels/rt_pid_control_f32', 'kernels/rt_rigid_step_f32', 'kernels/rt_audio_biquad_f32')
    if (-not (Test-Path (Join-Path $Root 'kernels'))) { $dense = @(); $sparse = @(); $ai = @(); $rt = @(); Write-Host '[stage1]   kernels skipped: this tree has no kernels directory' }
    $kernels = $dense + $sparse + $ai + $rt
    $libs = $units + $kernels
    foreach ($d in 'lib2', 'lib3', 'linux', 'examples', 'stdlib', 'kernels') { New-Item -ItemType Directory (Join-Path $Tmp $d) | Out-Null }
    foreach ($u in $libs) {
        Copy-Item (Join-Path $Root "$u.jots") (Join-Path $Tmp "$u.jots")
        foreach ($f in 'dll', 'elf-so') {
            $x = "$(Split-Path -Leaf $u).$($f -replace '^elf-', '')"
            $lib = Join-Path $Tmp "lib2\$x"
            Invoke-Jotc $Jotc[2] "$u.jots" $lib $f
            Invoke-Jotc $Jotc[3] "$u.jots" (Join-Path $Tmp "lib3\$x") $f
            if ((Get-Sha $lib) -ne (Get-Sha (Join-Path $Tmp "lib3\$x"))) { throw "[stage1] $x from jotc2.exe and jotc3.exe differ" }
            if ($linux -eq 'identical') {
                $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "$u.jots", "linux/$x", $f) $Tmp
                if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process: $u ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
                if ((Get-Sha $lib) -ne (Get-Sha (Join-Path $Tmp "linux\$x"))) { throw "[stage1] $x from Windows jotc2.exe and Linux jotc2 differ" }
            }
            Write-Host "[stage1]   $(Get-Sha $lib)  $x ($((Get-Item $lib).Length) B)"
        }
    }
    foreach ($x in 'DLL', 'So') {   # the output name chooses the format, in any case
        $named = Join-Path $Tmp "lib3\named.$x"
        $r = Invoke-Exe $Jotc[2] @("$($units[0]).jots", $named) $Root
        if ($r.ExitCode -ne 0) { throw "[stage1] jotc2.exe $($units[0]).jots named.$x`: $($r.Out.Trim()) (exit $($r.ExitCode))" }
        Assert-Same "named.$x without a format" (Join-Path $Tmp "lib2\$(Split-Path -Leaf $units[0]).$($x.ToLowerInvariant())") $named
    }
    foreach ($f in 'dll', 'elf-so') {
        $never = Join-Path $Tmp 'lib3\never'
        $r = Invoke-Exe $Jotc[2] @('examples/cli_hello_jot.jots', $never, $f) $Root
        if ($r.ExitCode -ne 5 -or $r.Out -cne "ERROR 5`n" -or (Test-Path $never)) { throw "[stage1] capability unit as $f`: $($r.Out.Trim()) (exit $($r.ExitCode))" }
    }

    Write-Host '[stage1] CLI examples compiled by jotc2.exe, against the executables of Stage 0'
    $S0 = Join-Path $Tmp 's0'
    $S2 = Join-Path $Tmp 's2'
    $big = [byte[]](New-Object byte[] 100000)
    for ($i = 0; $i -lt $big.Length; ++$i) { $big[$i] = ($i * 31 -shr 3) -band 255 }
    foreach ($d in $S0, $S2) {
        New-Item -ItemType Directory $d | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $d 'in put.txt'), "The quick brown fox {|}~ ``az`` 0123456789`n")
        [System.IO.File]::WriteAllBytes((Join-Path $d 'big.bin'), $big)
        [System.IO.File]::WriteAllText((Join-Path $d 'empty.txt'), '')
    }
    $examples = 'cli_hello_jot', 'cli_file_hash', 'cli_copy_upper', 'cli_multi_greet'
    foreach ($e in $examples) {
        Invoke-Stage0 "examples/$e.jots" (Join-Path $S0 "$e.exe")
        Invoke-Jotc $Jotc[2] "examples/$e.jots" (Join-Path $S2 "$e.exe") 'pe-exe'
    }
    # every written file with its hash
    function Get-Files([string]$Dir) {
        (Get-ChildItem -LiteralPath $Dir -File | Where-Object { $_.Extension -notin '.exe', '.elf' } | Sort-Object Name | ForEach-Object { "$($_.Name)=$(Get-Sha $_.FullName)" }) -join ';'
    }
    $runs = @(
        @('cli_hello_jot'), @('cli_hello_jot', 'ignored'),
        @('cli_file_hash', 'in put.txt'), @('cli_file_hash', 'big.bin'), @('cli_file_hash', 'empty.txt'), @('cli_file_hash'),
        @('cli_file_hash', ''), @('cli_file_hash', 'no such file'),
        @('cli_copy_upper', 'in put.txt', 'out put.txt'), @('cli_copy_upper', 'big.bin', 'out.bin'), @('cli_copy_upper', 'in put.txt'),
        @('cli_copy_upper', 'no such file', 'never.txt'),
        @('cli_multi_greet'), @('cli_multi_greet', 'Ada Lovelace'), @('cli_multi_greet', 'Ada', 'greet.sh'), @('cli_multi_greet', 'Ada', 'no such dir/x.sh')
    )
    foreach ($run in $runs) {
        $exe = $run[0] + '.exe'
        $argv = @($run | Select-Object -Skip 1)
        $a = Invoke-Exe (Join-Path $S0 $exe) $argv $S0
        $b = Invoke-Exe (Join-Path $S2 $exe) $argv $S2
        if ($a.ExitCode -ne $b.ExitCode -or $a.Out -cne $b.Out -or (Get-Files $S0) -cne (Get-Files $S2)) {
            throw "[stage1] $($run -join ' '): behaviour differs from the Stage 0 executable (exit $($a.ExitCode) / $($b.ExitCode))"
        }
        Write-Host "[stage1]   $($run -join ' ') -> exit $($b.ExitCode): $($b.Out.Trim())"
    }

    Write-Host '[stage1] Phase 4.3 (lib/math.jots kernels, cli_csv_stats) by jotc2.exe, against Stage 0'
    $p43k = @('kernels/fft_self_contained_f32', 'kernels/ode_rk4_nbody_f64')
    $p43a = @('cli_csv_stats')
    $p43Runs = @()
    $phase43 = 'skipped (this tree has no lib directory)'
    $hasLib = Test-Path (Join-Path $Root 'lib')
    if (-not $hasLib) { $p43k = @(); $p43a = @(); Write-Host "[stage1]   Phase 4.3 $phase43" }
    else { Copy-Item -Recurse (Join-Path $Root 'lib') (Join-Path $Tmp 'lib') }
    if (-not (Test-Path (Join-Path $Root 'kernels'))) { $p43k = @() }
    foreach ($u in $p43k) {
        Copy-Item (Join-Path $Root "$u.jots") (Join-Path $Tmp "$u.jots")
        foreach ($f in 'dll', 'elf-so') {
            $x = "$(Split-Path -Leaf $u).$($f -replace '^elf-', '')"
            $lib = Join-Path $Tmp "lib2\$x"
            Invoke-Jotc $Jotc[2] "$u.jots" $lib $f
            Invoke-Jotc $Jotc[3] "$u.jots" (Join-Path $Tmp "lib3\$x") $f
            if ((Get-Sha $lib) -ne (Get-Sha (Join-Path $Tmp "lib3\$x"))) { throw "[stage1] $x from jotc2.exe and jotc3.exe differ" }
            if ($linux -eq 'identical') {
                $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "$u.jots", "linux/$x", $f) $Tmp
                if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process: $u ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
                if ((Get-Sha $lib) -ne (Get-Sha (Join-Path $Tmp "linux\$x"))) { throw "[stage1] $x from Windows jotc2.exe and Linux jotc2 differ" }
            }
            Write-Host "[stage1]   $(Get-Sha $lib)  $x ($((Get-Item $lib).Length) B)"
        }
    }
    foreach ($e in $p43a) {
        Copy-Item (Join-Path $Root "examples\$e.jots") (Join-Path $Tmp "examples\$e.jots")
        Invoke-Stage0 "examples/$e.jots" (Join-Path $S0 "$e.exe")
        foreach ($f in 'pe-exe', 'elf-exe') {
            $x = if ($f -eq 'pe-exe') { "$e.exe" } else { "$e.elf" }
            Invoke-Jotc $Jotc[2] "examples/$e.jots" (Join-Path $S2 $x) $f
            Invoke-Jotc $Jotc[3] "examples/$e.jots" (Join-Path $Tmp "lib3\$x") $f
            if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "lib3\$x"))) { throw "[stage1] $x from jotc2.exe and jotc3.exe differ" }
            if ($linux -eq 'identical') {
                $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "examples/$e.jots", "linux/$x", $f) $Tmp
                if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process: $e ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
                if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "linux\$x"))) { throw "[stage1] $x from Windows jotc2.exe and Linux jotc2 differ" }
            }
            Write-Host "[stage1]   $(Get-Sha (Join-Path $S2 $x))  $x ($((Get-Item (Join-Path $S2 $x)).Length) B)"
        }
    }
    if ($p43a.Count -gt 0) {
        foreach ($d in $S0, $S2) {
            [System.IO.File]::WriteAllText((Join-Path $d 'data.csv'), "a,b`n1,2`n4,3`nx,y`n")
            [System.IO.File]::WriteAllText((Join-Path $d 'one.csv'), "v`n7`n")
            [System.IO.File]::WriteAllText((Join-Path $d 'special.csv'), "inf`nnan`n2`n-inf`n0.00001`n")
        }
        $p43Runs = @(
            @('cli_csv_stats', 'data.csv'), @('cli_csv_stats', 'data.csv', '1'), @('cli_csv_stats', 'one.csv'), @('cli_csv_stats', 'special.csv'),
            @('cli_csv_stats', 'data.csv', 'x'), @('cli_csv_stats'), @('cli_csv_stats', 'no such file')
        )
        foreach ($run in $p43Runs) {
            $argv = @($run | Select-Object -Skip 1)
            $a = Invoke-Exe (Join-Path $S0 "$($run[0]).exe") $argv $S0
            $b = Invoke-Exe (Join-Path $S2 "$($run[0]).exe") $argv $S2
            if ($a.ExitCode -ne $b.ExitCode -or $a.Out -cne $b.Out -or (Get-Files $S0) -cne (Get-Files $S2)) {
                throw "[stage1] $($run -join ' '): behaviour differs from the Stage 0 executable (exit $($a.ExitCode) / $($b.ExitCode))"
            }
            Write-Host "[stage1]   $($run -join ' ') -> exit $($b.ExitCode)"
        }
        $phase43 = "$($p43k.Count) kernels as .dll and .so, $($p43a.Count) application as pe-exe and elf-exe, $($p43Runs.Count) runs, certified"
    }

    Write-Host '[stage1] Phase 4.4 applications (verified arenas, net, cap.parallel_for) by jotc2.exe, against Stage 0'
    $apps = @('cli_stream_log_analyzer', 'cli_http_json_server', 'cli_parallel_mc')
    $appRuns = @()
    $phase44 = 'skipped (this tree has no lib directory)'
    if (-not $hasLib) { $apps = @(); Write-Host "[stage1]   Phase 4.4 applications $phase44" }
    foreach ($e in $apps) {
        Copy-Item (Join-Path $Root "examples\$e.jots") (Join-Path $Tmp "examples\$e.jots")
        Invoke-Stage0 "examples/$e.jots" (Join-Path $S0 "$e.exe")
        foreach ($f in 'pe-exe', 'elf-exe') {
            $x = if ($f -eq 'pe-exe') { "$e.exe" } else { "$e.elf" }
            Invoke-Jotc $Jotc[2] "examples/$e.jots" (Join-Path $S2 $x) $f
            Invoke-Jotc $Jotc[3] "examples/$e.jots" (Join-Path $Tmp "lib3\$x") $f
            if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "lib3\$x"))) { throw "[stage1] $x from jotc2.exe and jotc3.exe differ" }
            if ($linux -eq 'identical') {
                $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "examples/$e.jots", "linux/$x", $f) $Tmp
                if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process: $e ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
                if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "linux\$x"))) { throw "[stage1] $x from Windows jotc2.exe and Linux jotc2 differ" }
            }
            Write-Host "[stage1]   $(Get-Sha (Join-Path $S2 $x))  $x ($((Get-Item (Join-Path $S2 $x)).Length) B)"
        }
    }
    if ($apps.Count -gt 0) {
        $log = New-Object System.Text.StringBuilder
        for ($i = 0; $i -lt 3000; ++$i) {
            if ($i % 97 -eq 5) { [void]$log.Append("{`"latency_ms`": oops`n") }
            elseif ($i % 89 -eq 7) { [void]$log.Append("{`"path`":`"/x`",`"status`":200}`n") }
            else { [void]$log.Append("{`"ts`":$i,`"path`":`"/api/$($i % 7)`",`"latency_ms`":$(($i * 7919) % 1500),`"status`":200}`n") }
        }
        foreach ($d in $S0, $S2) { [System.IO.File]::WriteAllText((Join-Path $d 'log.ndjson'), $log.ToString()) }
        $appRuns = @(
            @('cli_stream_log_analyzer', 'log.ndjson', 'summary.txt'), @('cli_stream_log_analyzer'), @('cli_stream_log_analyzer', 'no such file', 'never.txt'),
            @('cli_stream_log_analyzer', '--help', 'x'),
            @('cli_parallel_mc', '0'), @('cli_parallel_mc', 'x', 'y'), @('cli_parallel_mc', '--help'), @('cli_parallel_mc', '-5')
        )
        foreach ($run in $appRuns) {
            $argv = @($run | Select-Object -Skip 1)
            $a = Invoke-Exe (Join-Path $S0 "$($run[0]).exe") $argv $S0
            $b = Invoke-Exe (Join-Path $S2 "$($run[0]).exe") $argv $S2
            $na = $a.Out -creplace 'elapsed_ms=[0-9.]+', 'elapsed_ms='
            $nb = $b.Out -creplace 'elapsed_ms=[0-9.]+', 'elapsed_ms='
            if ($a.ExitCode -ne $b.ExitCode -or $na -cne $nb -or (Get-Files $S0) -cne (Get-Files $S2)) {
                throw "[stage1] $($run -join ' '): behaviour differs from the Stage 0 executable (exit $($a.ExitCode) / $($b.ExitCode))"
            }
            Write-Host "[stage1]   $($run -join ' ') -> exit $($b.ExitCode)"
        }
        $digest = $null
        foreach ($t in '1', '2', '4', '0') {
            foreach ($d in $S0, $S2) {
                $r = Invoke-Exe (Join-Path $d 'cli_parallel_mc.exe') @('300000', $t) $d
                $body = ($r.Out -split "`n" | Where-Object { $_ -cnotmatch '^(threads|elapsed_ms)=' }) -join "`n"
                if ($r.ExitCode -ne 0 -or $r.Out -cnotmatch 'digest=0x[0-9a-f]+') { throw "[stage1] cli_parallel_mc 300000 $t`: exit $($r.ExitCode): $($r.Out.Trim())" }
                if ($null -eq $digest) { $digest = $body } elseif ($body -cne $digest) { throw "[stage1] cli_parallel_mc 300000 $t`: results differ ($(Split-Path -Leaf $d))" }
            }
            Write-Host "[stage1]   cli_parallel_mc 300000 $t -> $(($digest -split "`n" | Where-Object { $_ -cmatch '^digest=' }))"
        }
        $phase44 = "$($apps.Count) applications as pe-exe and elf-exe, $($appRuns.Count) runs, cli_parallel_mc thread-count invariant, certified"
    }

    Write-Host '[stage1] Phase 4.5 (ECS physics kernel, physics application, --verify --only) by jotc2.exe, against Stage 0'
    $p45k = @('kernels/ecs_physics_step_f32')
    $p45a = @('app_realtime_physics_sim')
    $phase45 = 'skipped (this tree has no lib directory)'
    if (-not $hasLib) { $p45k = @(); $p45a = @(); Write-Host "[stage1]   Phase 4.5 $phase45" }
    if (-not (Test-Path (Join-Path $Root 'kernels'))) { $p45k = @() }
    foreach ($u in $p45k) {
        New-Item -ItemType Directory -Force (Split-Path -Parent (Join-Path $Tmp "$u.jots")) | Out-Null
        Copy-Item (Join-Path $Root "$u.jots") (Join-Path $Tmp "$u.jots")
        foreach ($f in 'dll', 'elf-so') {
            $x = "$(Split-Path -Leaf $u).$($f -replace '^elf-', '')"
            $lib = Join-Path $Tmp "lib2\$x"
            Invoke-Jotc $Jotc[2] "$u.jots" $lib $f
            Invoke-Jotc $Jotc[3] "$u.jots" (Join-Path $Tmp "lib3\$x") $f
            if ((Get-Sha $lib) -ne (Get-Sha (Join-Path $Tmp "lib3\$x"))) { throw "[stage1] $x from jotc2.exe and jotc3.exe differ" }
            if ($linux -eq 'identical') {
                $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "$u.jots", "linux/$x", $f) $Tmp
                if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process: $u ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
                if ((Get-Sha $lib) -ne (Get-Sha (Join-Path $Tmp "linux\$x"))) { throw "[stage1] $x from Windows jotc2.exe and Linux jotc2 differ" }
            }
            Write-Host "[stage1]   $(Get-Sha $lib)  $x ($((Get-Item $lib).Length) B)"
        }
    }
    foreach ($e in $p45a) {
        Copy-Item (Join-Path $Root "examples\$e.jots") (Join-Path $Tmp "examples\$e.jots")
        Invoke-Stage0 "examples/$e.jots" (Join-Path $S0 "$e.exe")
        foreach ($f in 'pe-exe', 'elf-exe') {
            $x = if ($f -eq 'pe-exe') { "$e.exe" } else { "$e.elf" }
            Invoke-Jotc $Jotc[2] "examples/$e.jots" (Join-Path $S2 $x) $f
            Invoke-Jotc $Jotc[3] "examples/$e.jots" (Join-Path $Tmp "lib3\$x") $f
            if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "lib3\$x"))) { throw "[stage1] $x from jotc2.exe and jotc3.exe differ" }
            if ($linux -eq 'identical') {
                $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "examples/$e.jots", "linux/$x", $f) $Tmp
                if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process: $e ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
                if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "linux\$x"))) { throw "[stage1] $x from Windows jotc2.exe and Linux jotc2 differ" }
            }
            Write-Host "[stage1]   $(Get-Sha (Join-Path $S2 $x))  $x ($((Get-Item (Join-Path $S2 $x)).Length) B)"
        }
        $digest = $null
        foreach ($t in '1', '4') {
            $outs = @((Invoke-Exe (Join-Path $S0 "$e.exe") @('1024', '60', $t) $S0), (Invoke-Exe (Join-Path $S2 "$e.exe") @('1024', '60', $t) $S2))
            if ($linux -eq 'identical') { $outs += Invoke-Exe $wsl @('--cd', $S2, '--', "./$e.elf", '1024', '60', $t) $S2 }
            foreach ($r in $outs) {
                $body = ($r.Out -split "`n" | Where-Object { $_ -cnotmatch '^(threads|us/frame)=' }) -join "`n"
                if ($r.ExitCode -ne 0 -or $r.Out -cnotmatch 'digest=0x[0-9a-f]+' -or $r.Out -cnotmatch '(?m)^ecs=ok$') { throw "[stage1] $e 1024 60 $t`: exit $($r.ExitCode): $($r.Out.Trim())" }
                if ($null -eq $digest) { $digest = $body } elseif ($body -cne $digest) { throw "[stage1] $e 1024 60 $t`: results differ" }
            }
            Write-Host "[stage1]   $e 1024 60 $t -> $(($digest -split "`n" | Where-Object { $_ -cmatch '^digest=' })) ecs=ok ($($outs.Count) runs)"
        }
    }
    if ($p45a.Count -gt 0) {
        $app = "examples/$($p45a[0]).jots"
        $r = Invoke-Exe $Jotc[2] @($app, '--verify', '--only', 'spatial_cell_id') $Root
        if ($r.ExitCode -ne 0 -or $r.Out -cnotmatch "\AVERIFIED $($p45a[0])::spatial_cell_id \(\d+ insts, stack \d+ B\)\n\z") { throw "[stage1] $app --verify --only spatial_cell_id: $($r.Out.Trim()) (exit $($r.ExitCode))" }
        $only = $r.Out
        if ((Invoke-Exe $Jotc[3] @($app, '--verify', '--only', 'spatial_cell_id') $Root).Out -cne $only) { throw '[stage1] --verify --only: jotc2.exe and jotc3.exe differ' }
        if ($linux -eq 'identical') {
            $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', $app, '--verify', '--only', 'spatial_cell_id') $Tmp
            if ($r.ExitCode -ne 0 -or $r.Out -cne $only) { throw "[stage1] --verify --only: Windows jotc2.exe and Linux jotc2 differ: $($r.Out.Trim())" }
        }
        Write-Host "[stage1]   $($only.Trim())"
        $r = Invoke-Exe $Jotc[2] @($app, '--verify', '--only', 'no_such_fn') $Root
        if ($r.ExitCode -eq 0 -or $r.Out -cne "REJECTED $($p45a[0])::no_such_fn: no such function`n") { throw "[stage1] --verify --only no_such_fn: $($r.Out.Trim()) (exit $($r.ExitCode))" }
        Write-Host "[stage1]   $($r.Out.Trim()) (exit $($r.ExitCode))"
        $phase45 = "$($p45k.Count) kernel as .dll and .so, $($p45a.Count) application as pe-exe and elf-exe (1 and 4 threads: Stage 0's digest, ecs=ok), --verify --only, certified"
    }

    Write-Host '[stage1] Phase 4.7.5 showcase applications by jotc2.exe and jotc3.exe, against Stage 0'
    $p475a = @('app_tetris', 'app_3d_viewer', 'app_sci_navier_stokes_2d')
    $phase475 = 'skipped (this tree has no lib directory)'
    if (-not $hasLib) { $p475a = @(); Write-Host "[stage1]   Phase 4.7.5 $phase475" }
    foreach ($e in $p475a) {
        Copy-Item (Join-Path $Root "examples\$e.jots") (Join-Path $Tmp "examples\$e.jots")
        Invoke-Stage0 "examples/$e.jots" (Join-Path $S0 "$e.exe")
        foreach ($f in 'pe-exe', 'elf-exe') {
            $x = if ($f -eq 'pe-exe') { "$e.exe" } else { "$e.elf" }
            Invoke-Jotc $Jotc[2] "examples/$e.jots" (Join-Path $S2 $x) $f
            Invoke-Jotc $Jotc[3] "examples/$e.jots" (Join-Path $Tmp "lib3\$x") $f
            if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "lib3\$x"))) { throw "[stage1] $x from jotc2.exe and jotc3.exe differ" }
            if ($linux -eq 'identical') {
                $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "examples/$e.jots", "linux/$x", $f) $Tmp
                if ($r.ExitCode -ne 0) { throw "[stage1] jotc2 as a Linux process: $e ($f): $($r.Out.Trim()) (exit $($r.ExitCode))" }
                if ((Get-Sha (Join-Path $S2 $x)) -ne (Get-Sha (Join-Path $Tmp "linux\$x"))) { throw "[stage1] $x from Windows jotc2.exe and Linux jotc2 differ" }
            }
            Write-Host "[stage1]   $(Get-Sha (Join-Path $S2 $x))  $x ($((Get-Item (Join-Path $S2 $x)).Length) B)"
        }
        Assert-Pie (Join-Path $S2 "$e.elf")
    }
    # <example> <output file or -> <args>: the same exit code, output (timings aside) and image as the Stage 0 executable
    $appRuns = 0
    $appCases = @(
        @('app_tetris', '-', @('bot', '42', '120')),
        @('app_3d_viewer', 'view.bmp', @('render', 'view.bmp', 'cube', '35', '22', '100', '2')),
        @('app_sci_navier_stokes_2d', '-', @('taylor', '32', '20', '2')),
        @('app_sci_navier_stokes_2d', 'ns.ppm', @('vortex', 'ns.ppm', '32', '10', '2')))
    if ($p475a.Count -gt 0) {
        foreach ($c in $appCases) {
            $e = $c[0]; $img = $c[1]; $args475 = $c[2]
            $first = $null
            foreach ($d in $S0, $S2) {
                if ($img -ne '-') { Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $d $img) }
                $r = Invoke-Exe (Join-Path $d "$e.exe") $args475 $d
                $out = $r.Out -creplace '(elapsed_ms|fps)=[0-9.]+', ''
                if ($r.ExitCode -ne 0 -or $out -cnotmatch 'digest=0x') { throw "[stage1] $e $($args475 -join ' ') ($(Split-Path -Leaf $d)): exit $($r.ExitCode): $($r.Out.Trim())" }
                if ($null -eq $first) { $first = $out } elseif ($out -cne $first) { throw "[stage1] $e $($args475 -join ' '): output differs from the Stage 0 executable" }
            }
            if ($img -ne '-') {
                if (-not (Test-Path (Join-Path $S0 $img))) { throw "[stage1] $e $($args475 -join ' '): no $img" }
                if ((Get-Sha (Join-Path $S0 $img)) -ne (Get-Sha (Join-Path $S2 $img))) { throw "[stage1] $e $($args475 -join ' '): $img differs from the Stage 0 executable" }
            }
            $dg = [regex]::Match($first, 'digest=0x[0-9a-f]*').Value
            Write-Host "[stage1]   $e $($args475 -join ' ') -> $dg"
            $appRuns++
        }
        $phase475 = "$($p475a.Count) applications as pe-exe and elf-exe, $appRuns runs against Stage 0, certified"
    }

    Write-Host '[stage1] static PIE and --diag'
    Assert-Pie $Elf2
    foreach ($e in $p45a) { Assert-Pie (Join-Path $S2 "$e.elf") }
    Write-Host "[stage1]   $script:Pies elf-exe images: ELF64 ET_DYN, no PT_INTERP"
    $bad = Join-Path $Tmp 'bad.jots'
    [System.IO.File]::WriteAllText($bad, "@module(bad)`n")
    $diag = $null
    foreach ($n in 2, 3) {
        $plain = Invoke-Exe $Jotc[$n] @($bad, '--verify') $Root
        $r = Invoke-Exe $Jotc[$n] @($bad, '--verify', '--diag') $Root
        if ($r.ExitCode -ne $plain.ExitCode -or $r.Out -cnotmatch "\AERROR $($plain.ExitCode) \([a-z:_=0-9x ]+\) .*bad\.jots:\d+\n\z") {
            throw "[stage1] jotc$n.exe bad.jots --verify --diag: $($r.Out.Trim()) (exit $($r.ExitCode), plain exit $($plain.ExitCode))"
        }
        if ($null -ne $diag -and $r.Out -cne $diag) { throw '[stage1] --diag: jotc2.exe and jotc3.exe differ' }
        $diag = $r.Out
    }
    Write-Host "[stage1]   $($diag.Trim()) (exit $($plain.ExitCode))"

    Write-Host '[stage1] certificates (--verify)'
    $stray = Join-Path $Root '--verify'
    if (Test-Path -LiteralPath $stray) { throw "[stage1] $stray exists" }
    $sources = @('stage1/jotc') + $units + @($examples | ForEach-Object { "examples/$_" })
    foreach ($d in 'examples', 'stdlib') { Copy-Item (Join-Path $Root "$d\*.jots") (Join-Path $Tmp $d) -Force }   # with the imported files
    foreach ($u in $sources + @($apps | ForEach-Object { "examples/$_" }) + $kernels + 'examples/spmv_csr_f32' + $p43k + @($p43a | ForEach-Object { "examples/$_" }) + $p45k + @($p45a | ForEach-Object { "examples/$_" }) + @($p475a | ForEach-Object { "examples/$_" })) {
        $line = Get-Verdict $Jotc[2] "$u.jots"
        if ((Get-Verdict $Jotc[3] "$u.jots") -cne $line) { throw "[stage1] $u --verify: jotc2.exe and jotc3.exe differ" }
        if ($linux -eq 'identical') {
            $r = Invoke-Exe $wsl @('--cd', $Tmp, '--', './jotc2', "$u.jots", '--verify') $Tmp
            if ($r.ExitCode -ne 0 -or $r.Out -cne $line) { throw "[stage1] $u --verify: Windows jotc2.exe and Linux jotc2 differ: $($r.Out.Trim()) (exit $($r.ExitCode))" }
        }
        $r = Invoke-Exe $Jot @('verify', '--no-cache', "$u.jots") $Root
        if ($r.ExitCode -ne 0 -or $r.Out -cnotmatch 'sha256_ir +([0-9a-f]{64})' -or -not $line.Contains(" ir_root=$($Matches[1])")) { throw "[stage1] $u --verify: not the IR root of jot verify" }
        $realtime = $line -cmatch ' wcet=\d+/\d+ zero_alloc'
        if ($realtime -ne ($u -like 'kernels/rt_*' -or $u -eq 'kernels/ecs_physics_step_f32')) { throw "[stage1] $u --verify: real-time proofs: $($line.Trim())" }
        if ($realtime -and ($r.Out -cnotmatch 'wcet_upper=\d+ / \d+ cycles \(PASS\)' -or $r.Out -cnotmatch 'zero_alloc=PASS')) { throw "[stage1] $u`: real-time proofs of jot verify" }
        Write-Host "[stage1]   $($line.Trim())"
    }
    $bad = Join-Path $Tmp 'bad.jots'
    [System.IO.File]::WriteAllText($bad, "@module(bad)`n")
    foreach ($n in 2, 3) {
        $r = Invoke-Exe $Jotc[$n] @($bad, '--verify') $Root
        if ($r.ExitCode -lt 2 -or $r.Out -cne "ERROR $($r.ExitCode)`n") { throw "[stage1] jotc$n.exe bad.jots --verify: $($r.Out.Trim()) (exit $($r.ExitCode))" }
    }
    if ((Test-Path -LiteralPath $stray) -or (Test-Path -LiteralPath (Join-Path $Tmp '--verify'))) { throw '[stage1] --verify wrote a file' }

    Write-Host "[stage1] OK: pe-exe fixed point $(Get-Sha $Jotc[2]); elf-exe $(Get-Sha $Elf2); Linux re-run $linux; $($units.Count) units as .dll and .so; 4/4 examples, $($runs.Count) runs; Phase 4.3: $phase43; Phase 4.4: $phase44; Phase 4.5: $phase45; Phase 4.7.5: $phase475; static PIE: $script:Pies elf-exe images; $(@($sources).Count) sources certified; Phase 3.1: $($dense.Count) kernels as .dll and .so, certified; Phase 3.2: $($sparse.Count) kernels as .dll and .so, certified; Phase 3.3: $($ai.Count) kernels as .dll and .so, certified; Phase 4.1: $($rt.Count) kernels as .dll and .so, certified with wcet and zero_alloc; $($kernels.Count) kernels in all"
} finally {
    if (Test-Path $Tmp) { Remove-Item -Recurse -Force $Tmp }
}
